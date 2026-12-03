"""DuckDB OHLCV ingestion, dynamic top-1000 hysteresis universe selection, and cache I/O."""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch

from v27.config import DataConfig, PathConfig
from v27.features.stock_features import compute_34_stock_features


def _scatter_panel_col(
    col_np: np.ndarray, r_idx: np.ndarray, c_idx: np.ndarray, d_all: int, n_all: int
) -> np.ndarray:
    arr = np.full((d_all, n_all), np.nan, dtype=np.float32)
    arr[r_idx, c_idx] = col_np
    return arr


def build_or_load_dataset(
    paths: PathConfig | None = None,
    data_cfg: DataConfig | None = None,
    device: torch.device | None = None,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Load prebuilt 34-feature tensor cache or reconstruct cleanly from DuckDB warehouse."""
    paths = paths or PathConfig()
    data_cfg = data_cfg or DataConfig()
    cfg_tag = f"{data_cfg.start_date}_{data_cfg.test_end}_K{data_cfg.top_k}_TTL{data_cfg.ttl_days}_L{data_cfg.lookback}_F34_v6"
    if not force_rebuild:
        for cand in (paths.cache_file, paths.output_dir / paths.cache_filename):
            if cand.exists():
                t0 = time.time()
                cache = torch.load(cand, map_location="cpu", weights_only=False)
                if cache.get("cfg_tag") == cfg_tag:
                    print(
                        f"[Cache] Loaded {cand} in {time.time() - t0:.1f}s ({len(cache['FEATURES'])} features)"
                    )
                    return cache

    import duckdb

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_threads = os.cpu_count() or 4
    t0 = time.time()
    with duckdb.connect(str(paths.warehouse_path), read_only=True) as con:
        con.execute(f"PRAGMA threads={n_threads};")
        panel = con.sql(
            f"""
            SELECT p.security_id::BIGINT AS security_id, p.date::DATE AS date,
                   p.open::FLOAT AS open, p.high::FLOAT AS high, p.low::FLOAT AS low,
                   p.close::FLOAT AS close, p.volume::FLOAT AS volume,
                   p.adj_close::FLOAT AS adj_close, p.cfacpr::FLOAT AS cfacpr,
                   p.ret_total::FLOAT AS ret_total,
                   CASE WHEN d.delist_date IS NOT NULL THEN 1.0::FLOAT ELSE 0.0::FLOAT END AS is_delist
            FROM silver.v_prices p
            LEFT JOIN silver.delisting d
              ON p.security_id = d.security_id AND p.date = d.delist_date
            WHERE p.date BETWEEN DATE '{data_cfg.start_date}' - INTERVAL 550 DAY AND DATE '{data_cfg.test_end}'
            ORDER BY p.date, p.security_id
            """
        ).pl()

    calendar = np.sort(panel["date"].unique().to_numpy()).astype("datetime64[D]")
    all_ids = np.sort(panel["security_id"].unique().to_numpy()).astype(np.int64)
    d_all, n_all = len(calendar), len(all_ids)
    r_all = np.searchsorted(calendar, panel["date"].to_numpy().astype("datetime64[D]"))
    c_all = np.searchsorted(all_ids, panel["security_id"].to_numpy())
    raw_cols = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "adj_close",
        "cfacpr",
        "ret_total",
        "is_delist",
    ]
    col_arrays = {col: panel[col].fill_null(np.nan).to_numpy() for col in raw_cols}
    del panel

    with ThreadPoolExecutor(max_workers=min(len(raw_cols), n_threads)) as pool:
        fn = partial(
            _scatter_panel_col, r_idx=r_all, c_idx=c_all, d_all=d_all, n_all=n_all
        )
        mats = dict(zip(raw_cols, pool.map(fn, [col_arrays[c] for c in raw_cols])))
    del col_arrays, r_all, c_all

    close_np, vol_np = mats["close"], mats["volume"]
    has_mat = ~np.isnan(close_np)
    dv_mat = np.nan_to_num(close_np * vol_np, nan=0.0).astype(np.float64)
    has_cs = np.vstack(
        [np.zeros((1, n_all), dtype=np.int32), has_mat.astype(np.int32).cumsum(axis=0)]
    )
    dv_cs = np.vstack([np.zeros((1, n_all), dtype=np.float64), dv_mat.cumsum(axis=0)])
    del dv_mat

    first_idx = int(np.searchsorted(calendar, np.datetime64(data_cfg.start_date, "D")))
    last_idx = (
        int(
            np.searchsorted(
                calendar, np.datetime64(data_cfg.test_end, "D"), side="right"
            )
        )
        - 1
    )
    pit_start_idx = max(data_cfg.y_win + 1, first_idx - 300)
    refreshes = list(range(pit_start_idx, first_idx, data_cfg.ttl_days)) + list(
        range(first_idx, last_idx + 1, data_cfg.ttl_days)
    )
    buf_size = int(data_cfg.top_k * data_cfg.buffer_ratio)
    u_rows, prev_set = [], set()
    for j, idx in enumerate(refreshes):
        elig = has_mat[idx - 1] & (
            (has_cs[idx] - has_cs[idx - data_cfg.y_win]) >= data_cfg.x_win
        )
        cand = all_ids[elig]
        score = dv_cs[idx, elig] - dv_cs[idx - data_cfg.x_win, elig]
        order = np.lexsort((cand, -score))
        top = cand[order][: data_cfg.top_k + buf_size]
        kept = [s for s in top if s in prev_set]
        kept_s = set(kept)
        fill = [s for s in top if s not in kept_s][: data_cfg.top_k - len(kept)]
        chosen = kept_s | set(fill)
        selected = [int(s) for s in top if s in chosen]
        r_date = calendar[idx]
        until = (
            calendar[refreshes[j + 1]]
            if j + 1 < len(refreshes)
            else calendar[last_idx] + np.timedelta64(1, "D")
        )
        for slot in range(data_cfg.top_k):
            sid = selected[slot] if slot < len(selected) else -1
            u_rows.append((r_date, until, slot, sid, sid == -1))
        prev_set = set(selected)
    del has_mat, has_cs, dv_cs

    cut = max(0, first_idx - data_cfg.lookback)
    cut_dt64 = calendar[cut]
    # Phase 0 Gate 2 burn-in fix: include PIT members active during burn-in [cut..first_idx)
    # so slots[0:lookback] receive genuine causal PIT universe membership rather than -1 padding.
    active_ids = np.sort(
        np.unique([r[3] for r in u_rows if (not r[4]) and (r[1] > cut_dt64)])
    ).astype(np.int64)
    act_cols = np.searchsorted(all_ids, active_ids)

    # Strictly point-in-time market return over mem_all[t] (no future active_ids union leak)
    mem_all = np.zeros((d_all, n_all), dtype=bool)
    for r_date, until, _, sid, is_pad in u_rows:
        if not is_pad:
            lo_i = int(np.searchsorted(calendar, r_date))
            hi_i = int(np.searchsorted(calendar, until))
            col_i = int(np.searchsorted(all_ids, sid))
            mem_all[lo_i:hi_i, col_i] = True

    with torch.no_grad():
        rt_all_t = torch.from_numpy(mats["ret_total"]).to(dev)
        lr_all_t = torch.log1p(rt_all_t.clamp(min=-0.9999))
        mem_all_t = torch.from_numpy(mem_all).to(dev)
        r_mkt_pit_1d = torch.nanmean(
            torch.where(mem_all_t, lr_all_t, float("nan")), dim=1, keepdim=True
        )
        del rt_all_t, lr_all_t, mem_all_t, mem_all

        delist_dense_full = np.nan_to_num(mats["is_delist"][:, act_cols], nan=0.0) > 0.5
        feat_dict, x_gpu, y_gpu = compute_34_stock_features(
            torch.from_numpy(mats["open"][:, act_cols]).to(dev),
            torch.from_numpy(mats["high"][:, act_cols]).to(dev),
            torch.from_numpy(mats["low"][:, act_cols]).to(dev),
            torch.from_numpy(mats["close"][:, act_cols]).to(dev),
            torch.from_numpy(mats["volume"][:, act_cols]).to(dev),
            torch.from_numpy(mats["adj_close"][:, act_cols]).to(dev),
            torch.from_numpy(mats["ret_total"][:, act_cols]).to(dev),
            r_mkt_1d=r_mkt_pit_1d,
            cfacpr=torch.from_numpy(mats["cfacpr"][:, act_cols]).to(dev),
            split_adjust_gap=True,
            total_return_momentum=True,
        )
        del mats, r_mkt_pit_1d
        x_dense = x_gpu[cut:].cpu().numpy()
        y_dense = y_gpu[cut:].cpu().numpy()
        delist_mask = delist_dense_full[cut:]
        calendar = calendar[cut:]
        features = list(feat_dict.keys())
        del x_gpu, y_gpu

    d_len, n_len, _ = x_dense.shape
    slots = np.full((d_len, data_cfg.top_k), -1, dtype=np.int32)
    for r_date, until, slot, sid, is_pad in u_rows:
        if (not is_pad) and (until > cut_dt64):
            lo_i = max(0, int(np.searchsorted(calendar, r_date)))
            hi_i = int(np.searchsorted(calendar, until))
            if hi_i > lo_i:
                slots[lo_i:hi_i, slot] = np.searchsorted(active_ids, sid)
    bad_day = np.isnan(x_dense).any(axis=2).astype(np.int32)
    bad_cs = np.vstack(
        [np.zeros((1, n_len), dtype=np.int32), np.cumsum(bad_day, axis=0)]
    )
    decision_indices = np.where(
        (slots[:, 0] >= 0) & (np.arange(d_len) >= data_cfg.lookback)
    )[0]

    cache = {
        "cfg_tag": cfg_tag,
        "schema_version": "phase0_remediation_v1",
        "calendar": calendar,
        "active_ids": active_ids,
        "FEATURES": features,
        "X_dense": x_dense,
        "Y_dense": y_dense,
        "delist_mask": delist_mask,
        "slots": slots,
        "bad_cs": bad_cs,
        "decision_indices": decision_indices,
    }
    out_cache = paths.output_dir / paths.cache_filename
    out_cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, out_cache)
    print(
        f"[Build] {len(features)} features built in {time.time() - t0:.0f}s -> {out_cache}"
    )
    return cache


def build_or_load_stage1_phase0_dataset(
    warehouse_path: Path,
    cache_path: Path,
    data_cfg: DataConfig | None = None,
    device: torch.device | None = None,
    apply_pit_quarantine: bool = True,
    force_rebuild: bool = False,
    save_cache: bool = True,
) -> dict[str, Any]:
    """Build or load Phase 0 Stage 1 PIT-quarantined dataset with Open-to-Open targets.

    Strictly enforces every Phase 0 data, feature, universe, and target repair:
    1. Verifies required DuckDB tables/columns and fails loudly on missing schema
       or duplicate ``(security_id, date)`` keys.
    2. Applies Gate 3 provenance quarantine (blocks future-only ``source='C'`` /
       ``2025-2026`` records, unverified ``spepro_*``, unverified ``source='D'``,
       and non-Russell ``SHRCD``s) BEFORE dynamic top-1000 dollar-volume selection.
    3. Computes Gate 2 split-adjusted cross-day gaps (``cfacpr``) and dividend-
       inclusive cumulative total-return momentum separated from price technicals.
    4. Builds verified execution-aligned Open-to-Open targets (``Open[t] -> Open[t+1]``
       and ``Open[t] -> Open[t+5]``) preserving terminal delisting settlement and
       masking invalid security-history boundary crossings.
    5. Populates causal PIT burn-in slots ``[0:lookback]`` and embeds full
       SHA-256 feature, target, and universe schema manifests inside the cache.
    """
    from pathlib import Path as _Path

    import duckdb
    import pandas as pd

    from v27.data.bundle import sic_to_sector12
    from v27.data.universe_pit import (
        RUSSELL_CONSISTENT_SHRCDS,
        audit_warehouse_universe_provenance,
        build_pit_eligibility_mask,
    )
    from v27.targets.target_builder import build_open_to_open_targets
    from v27.training.stage1_phase0 import (
        STAGE1_FEATURE_SCHEMA_VERSION,
        STAGE1_TARGET_SCHEMA_VERSION,
        STAGE1_UNIVERSE_VERSION,
        build_feature_schema_manifest,
        build_target_schema_manifest,
        build_universe_manifest,
    )

    data_cfg = data_cfg or DataConfig()
    wh_path = _Path(warehouse_path)
    c_path = _Path(cache_path)
    if not wh_path.exists():
        raise FileNotFoundError(f"DuckDB warehouse not found: {wh_path}")

    cfg_tag = (
        f"{data_cfg.start_date}_{data_cfg.test_end}_K{data_cfg.top_k}_TTL{data_cfg.ttl_days}"
        f"_L{data_cfg.lookback}_{STAGE1_FEATURE_SCHEMA_VERSION}_{STAGE1_TARGET_SCHEMA_VERSION}"
        f"_Q{int(apply_pit_quarantine)}"
    )
    if not force_rebuild and c_path.exists():
        t0 = time.time()
        cache = torch.load(c_path, map_location="cpu", weights_only=False)
        if cache.get("cfg_tag") == cfg_tag and "Y_o2o_1d" in cache and "Y_o2o_5d" in cache:
            print(
                f"[Cache] Loaded Stage 1 Phase 0 O2O cache {c_path} in {time.time() - t0:.1f}s "
                f"({len(cache['FEATURES'])} features)"
            )
            return cache
        raise ValueError(
            f"Existing cache at {c_path} has cfg_tag={cache.get('cfg_tag')!r} != expected {cfg_tag!r}. "
            "Pass force_rebuild=True or choose a new cache path."
        )

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_threads = os.cpu_count() or 4
    t0 = time.time()

    # 1. Integrity & schema checks (read-only DuckDB)
    with duckdb.connect(str(wh_path), read_only=True) as con:
        con.execute(f"PRAGMA threads={n_threads};")
        req_tables = [
            ("silver", "v_prices"),
            ("silver", "delisting"),
            ("silver", "security_history"),
            ("bronze", "master_list"),
        ]
        avail_tables = {
            (r[0], r[1])
            for r in con.sql(
                "SELECT table_schema, table_name FROM information_schema.tables"
            ).fetchall()
        }
        missing_tbls = [t for t in req_tables if t not in avail_tables]
        if missing_tbls:
            raise RuntimeError(f"Missing required DuckDB tables/views: {missing_tbls}")

        vp_cols = {c[0] for c in con.sql("DESCRIBE silver.v_prices").fetchall()}
        req_vp_cols = {
            "security_id",
            "date",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "adj_close",
            "cfacpr",
            "ret",
            "ret_total",
        }
        if not req_vp_cols.issubset(vp_cols):
            raise RuntimeError(
                f"silver.v_prices missing required columns: {sorted(req_vp_cols - vp_cols)}"
            )

        dup_cnt = int(
            con.sql(
                f"""
                SELECT COUNT(*) FROM (
                    SELECT security_id, date
                    FROM silver.prices_daily
                    WHERE date BETWEEN DATE '{data_cfg.start_date}' - INTERVAL 550 DAY
                                   AND DATE '{data_cfg.test_end}'
                    GROUP BY 1, 2
                    HAVING COUNT(*) > 1
                )
                """
            ).fetchall()[0][0]
        )
        if dup_cnt > 0:
            raise RuntimeError(f"Found {dup_cnt} duplicate (security_id, date) rows in silver.prices_daily")

        # Pull strictly up to test_end (+15 calendar days ONLY if present in CRSP 2000-2024
        # for end-of-window O2O exit, never leaking future 2025 vendor data into <= 2024).
        panel = con.sql(
            f"""
            SELECT p.security_id::BIGINT AS security_id,
                   p.date::DATE AS date,
                   p.open::FLOAT AS open,
                   p.high::FLOAT AS high,
                   p.low::FLOAT AS low,
                   p.close::FLOAT AS close,
                   p.volume::FLOAT AS volume,
                   p.adj_close::FLOAT AS adj_close,
                   p.cfacpr::FLOAT AS cfacpr,
                   p.ret::FLOAT AS ret,
                   p.ret_total::FLOAT AS ret_total,
                   d.dlret::FLOAT AS dlret,
                   CASE WHEN d.delist_date IS NOT NULL THEN 1.0::FLOAT ELSE 0.0::FLOAT END AS is_delist
            FROM silver.v_prices p
            LEFT JOIN silver.delisting d
              ON p.security_id = d.security_id AND p.date = d.delist_date
            WHERE p.date BETWEEN DATE '{data_cfg.start_date}' - INTERVAL 550 DAY
                             AND DATE '{data_cfg.test_end}'
            ORDER BY p.date, p.security_id
            """
        ).pl()

        sh_df = con.sql(
            """
            SELECT security_id::BIGINT AS security_id,
                   valid_from,
                   shrcd,
                   siccd
            FROM silver.security_history
            WHERE valid_from IS NOT NULL
            ORDER BY security_id, valid_from
            """
        ).pl()

    calendar = np.sort(panel["date"].unique().to_numpy()).astype("datetime64[D]")
    all_ids = np.sort(panel["security_id"].unique().to_numpy()).astype(np.int64)
    d_all, n_all = len(calendar), len(all_ids)
    r_all = np.searchsorted(calendar, panel["date"].to_numpy().astype("datetime64[D]"))
    c_all = np.searchsorted(all_ids, panel["security_id"].to_numpy().astype(np.int64))
    raw_cols = [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "adj_close",
        "cfacpr",
        "ret",
        "ret_total",
        "dlret",
        "is_delist",
    ]
    col_arrays = {col: panel[col].fill_null(np.nan).to_numpy() for col in raw_cols}
    del panel

    with ThreadPoolExecutor(max_workers=min(len(raw_cols), n_threads)) as pool:
        fn = partial(
            _scatter_panel_col, r_idx=r_all, c_idx=c_all, d_all=d_all, n_all=n_all
        )
        mats = dict(zip(raw_cols, pool.map(fn, [col_arrays[c] for c in raw_cols])))
    del col_arrays, r_all, c_all

    # 2. Build SCD2 PIT shrcd & sector matrices on (d_all, n_all)
    shrcd_all = np.full((d_all, n_all), -1, dtype=np.int64)
    sec_all = np.full((d_all, n_all), "Other_Services", dtype=object)
    id_to_col = {int(s): i for i, s in enumerate(all_ids)}
    hs_s = sh_df["security_id"].to_numpy().astype(np.int64)
    hs_vf = sh_df["valid_from"].to_numpy().astype("datetime64[D]")
    hs_shr = sh_df["shrcd"].fill_null(-1).to_numpy().astype(np.int64)
    hs_sic = sh_df["siccd"].to_list()
    uh, si = np.unique(hs_s, return_index=True)
    ei = np.append(si[1:], len(hs_s))
    for us, s_i, e_i in zip(uh, si, ei):
        col = id_to_col.get(int(us))
        if col is None:
            continue
        pos = np.searchsorted(hs_vf[s_i:e_i], calendar, side="right") - 1
        ok_p = pos >= 0
        if ok_p.any():
            shrcd_all[ok_p, col] = hs_shr[s_i:e_i][pos[ok_p]]
            sec_vals = np.array([sic_to_sector12(x) for x in hs_sic[s_i:e_i]], dtype=object)
            sec_all[ok_p, col] = sec_vals[pos[ok_p]]

    # 3. Gate 3 PIT Universe Provenance Quarantine BEFORE dynamic top-1000 selection
    univ_audit = audit_warehouse_universe_provenance(
        wh_path, historical_cutoff_year=int(str(data_cfg.test_end)[:4])
    )
    if apply_pit_quarantine:
        pit_elig_all, pit_excl = build_pit_eligibility_mask(
            dates=pd.DatetimeIndex(calendar),
            security_ids=all_ids,
            provenance_df=univ_audit.security_table,
            shrcd_mat=shrcd_all,
            quarantine_future_source_c=True,
            quarantine_unverified_spepro=True,
            quarantine_unverified_spinoff=True,
            allowed_shrcds=RUSSELL_CONSISTENT_SHRCDS,
        )
    else:
        pit_elig_all = np.ones((d_all, n_all), dtype=bool)
        pit_excl = {}

    # 4. Causal Top-1000 hysteresis universe selection strictly from <= idx-1 eligible names
    close_np, vol_np = mats["close"], mats["volume"]
    has_mat = (~np.isnan(close_np)) & pit_elig_all
    dv_mat = np.where(has_mat, np.nan_to_num(close_np * vol_np, nan=0.0), 0.0).astype(
        np.float64
    )
    has_cs = np.vstack(
        [np.zeros((1, n_all), dtype=np.int32), has_mat.astype(np.int32).cumsum(axis=0)]
    )
    dv_cs = np.vstack([np.zeros((1, n_all), dtype=np.float64), dv_mat.cumsum(axis=0)])
    del dv_mat

    first_idx = int(np.searchsorted(calendar, np.datetime64(data_cfg.start_date, "D")))
    last_idx = (
        int(np.searchsorted(calendar, np.datetime64(data_cfg.test_end, "D"), side="right")) - 1
    )
    pit_start_idx = max(data_cfg.y_win + 1, first_idx - 300)
    refreshes = list(range(pit_start_idx, first_idx, data_cfg.ttl_days)) + list(
        range(first_idx, last_idx + 1, data_cfg.ttl_days)
    )
    buf_size = int(data_cfg.top_k * data_cfg.buffer_ratio)
    u_rows, prev_set = [], set()
    for j, idx in enumerate(refreshes):
        elig = (
            has_mat[idx - 1]
            & pit_elig_all[idx - 1]
            & ((has_cs[idx] - has_cs[idx - data_cfg.y_win]) >= data_cfg.x_win)
        )
        cand = all_ids[elig]
        score = dv_cs[idx, elig] - dv_cs[idx - data_cfg.x_win, elig]
        order = np.lexsort((cand, -score))
        top = cand[order][: data_cfg.top_k + buf_size]
        kept = [s for s in top if s in prev_set]
        kept_s = set(kept)
        fill = [s for s in top if s not in kept_s][: data_cfg.top_k - len(kept)]
        chosen = kept_s | set(fill)
        selected = [int(s) for s in top if s in chosen]
        r_date = calendar[idx]
        until = (
            calendar[refreshes[j + 1]]
            if j + 1 < len(refreshes)
            else calendar[last_idx] + np.timedelta64(1, "D")
        )
        for slot in range(data_cfg.top_k):
            sid = selected[slot] if slot < len(selected) else -1
            u_rows.append((r_date, until, slot, sid, sid == -1))
        prev_set = set(selected)
    del has_mat, has_cs, dv_cs

    cut = max(0, first_idx - data_cfg.lookback)
    cut_dt64 = calendar[cut]
    active_ids = np.sort(
        np.unique([r[3] for r in u_rows if (not r[4]) and (r[1] > cut_dt64)])
    ).astype(np.int64)
    act_cols = np.searchsorted(all_ids, active_ids)

    mem_all = np.zeros((d_all, n_all), dtype=bool)
    for r_date, until, _, sid, is_pad in u_rows:
        if not is_pad:
            lo_i = int(np.searchsorted(calendar, r_date))
            hi_i = int(np.searchsorted(calendar, until))
            col_i = int(np.searchsorted(all_ids, sid))
            mem_all[lo_i:hi_i, col_i] = True

    # 5. Repaired Gate 2 features + strictly PIT market return
    with torch.no_grad():
        rt_all_t = torch.from_numpy(mats["ret_total"]).to(dev)
        lr_all_t = torch.log1p(rt_all_t.clamp(min=-0.9999))
        mem_all_t = torch.from_numpy(mem_all).to(dev)
        r_mkt_pit_1d = torch.nanmean(
            torch.where(mem_all_t, lr_all_t, float("nan")), dim=1, keepdim=True
        )
        del rt_all_t, lr_all_t, mem_all_t, mem_all

        feat_dict, x_gpu, _y_c2c_gpu = compute_34_stock_features(
            torch.from_numpy(mats["open"][:, act_cols]).to(dev),
            torch.from_numpy(mats["high"][:, act_cols]).to(dev),
            torch.from_numpy(mats["low"][:, act_cols]).to(dev),
            torch.from_numpy(mats["close"][:, act_cols]).to(dev),
            torch.from_numpy(mats["volume"][:, act_cols]).to(dev),
            torch.from_numpy(mats["adj_close"][:, act_cols]).to(dev),
            torch.from_numpy(mats["ret_total"][:, act_cols]).to(dev),
            r_mkt_1d=r_mkt_pit_1d,
            cfacpr=torch.from_numpy(mats["cfacpr"][:, act_cols]).to(dev),
            split_adjust_gap=True,
            total_return_momentum=True,
        )
        del r_mkt_pit_1d
        x_dense = x_gpu[cut:].cpu().numpy()
        features = list(feat_dict.keys())
        del x_gpu, _y_c2c_gpu

    # 6. Verified Open-to-Open training targets (Open[t] -> Open[t+1] and Open[t] -> Open[t+5])
    op_act = mats["open"][cut:, act_cols]
    cl_act = mats["close"][cut:, act_cols]
    cf_act = mats["cfacpr"][cut:, act_cols]
    ret_act = mats["ret"][cut:, act_cols]
    rt_act = mats["ret_total"][cut:, act_cols]
    dlr_act = mats["dlret"][cut:, act_cols]
    dl_act = np.nan_to_num(mats["is_delist"][cut:, act_cols], nan=0.0) > 0.5
    elig_act = pit_elig_all[cut:, act_cols]
    sec_act = sec_all[cut:, act_cols]
    cal_cut = calendar[cut:]
    del mats, pit_elig_all, shrcd_all, sec_all

    o2o = build_open_to_open_targets(
        full_dates=cal_cut,
        security_ids=active_ids,
        open_mat=op_act,
        close_mat=cl_act,
        ret_mat=ret_act,
        ret_total_mat=rt_act,
        dlret_mat=dlr_act,
        delist_mask=dl_act,
        valid_security_mask=elig_act,
        horizons=(1, 5),
    )

    d_len, n_len, _ = x_dense.shape
    slots = np.full((d_len, data_cfg.top_k), -1, dtype=np.int32)
    for r_date, until, slot, sid, is_pad in u_rows:
        if (not is_pad) and (until > cut_dt64):
            lo_i = max(0, int(np.searchsorted(cal_cut, r_date)))
            hi_i = int(np.searchsorted(cal_cut, until))
            if hi_i > lo_i:
                slots[lo_i:hi_i, slot] = np.searchsorted(active_ids, sid)
    bad_day = np.isnan(x_dense).any(axis=2).astype(np.int32)
    bad_cs = np.vstack([np.zeros((1, n_len), dtype=np.int32), np.cumsum(bad_day, axis=0)])
    decision_indices = np.where((slots[:, 0] >= 0) & (np.arange(d_len) >= data_cfg.lookback))[0]

    schema_manifests = {
        "feature_schema": build_feature_schema_manifest(features, data_cfg, d_len, n_len),
        "target_schema": build_target_schema_manifest(data_cfg, target_audit=o2o["audit"]),
        "universe_schema": build_universe_manifest(
            data_cfg=data_cfg,
            n_active_ids=len(active_ids),
            n_quarantined=len(univ_audit.quarantined_ids),
            allowed_shrcds=RUSSELL_CONSISTENT_SHRCDS,
            quarantine_summary=pit_excl,
        ),
    }

    cache: dict[str, Any] = {
        "cfg_tag": cfg_tag,
        "schema_version": "phase0_remediation_v1",
        "feature_schema_version": STAGE1_FEATURE_SCHEMA_VERSION,
        "target_schema_version": STAGE1_TARGET_SCHEMA_VERSION,
        "universe_version": STAGE1_UNIVERSE_VERSION,
        "calendar": cal_cut,
        "active_ids": active_ids,
        "FEATURES": features,
        "X_dense": x_dense,
        "Y_o2o_1d": o2o["raw_by_h"][1],
        "Y_o2o_5d": o2o["raw_by_h"][5],
        "Y_dense": o2o["raw_by_h"][1],
        "terminal_delist_1d": o2o["terminal_delist_flags"][1],
        "terminal_delist_5d": o2o["terminal_delist_flags"][5],
        "boundary_invalid_1d": o2o["boundary_invalid_flags"][1],
        "boundary_invalid_5d": o2o["boundary_invalid_flags"][5],
        "open_dense": op_act,
        "close_dense": cl_act,
        "cfacpr_dense": cf_act,
        "ret_total_dense": rt_act,
        "dlret_dense": dlr_act,
        "delist_mask": dl_act,
        "valid_security_mask": elig_act,
        "sectors_pit": sec_act,
        "slots": slots,
        "bad_cs": bad_cs,
        "decision_indices": decision_indices,
        "schema_manifests": schema_manifests,
        "integrity_audit": {
            "duplicate_security_date_rows": dup_cnt,
            "date_min": str(cal_cut[0]),
            "date_max": str(cal_cut[-1]),
            "n_decision_days": len(decision_indices),
            "n_empty_burnin_slot_days": int((slots[: data_cfg.lookback, 0] < 0).sum()),
            "ticker_continuity": univ_audit.ticker_continuity,
            "delisting_retention": univ_audit.delisting_retention,
            "target_audit": o2o["audit"],
        },
    }
    if save_cache:
        c_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache, c_path)
        print(
            f"[Build] Stage 1 Phase 0 O2O dataset ({len(features)} features, {d_len} days x {n_len} stocks) "
            f"built in {time.time() - t0:.1f}s -> {c_path}"
        )
    else:
        print(
            f"[Build] Stage 1 Phase 0 O2O dataset ({len(features)} features, {d_len} days x {n_len} stocks) "
            f"built in-memory in {time.time() - t0:.1f}s (save_cache=False)"
        )
    return cache
