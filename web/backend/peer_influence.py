"""Cross-Sectional Attention & Peer Influence analytics (powered by v27_refined Parquet artifacts)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from web.backend.analytics import (
    CRISIS_WINDOWS,
    STRUCTURAL_ERAS,
    _safe,
    _safe_list,
    get_cached_regimes,
)
from web.backend.sources import DatasetSource, SourceRegistry
from web.backend.warehouse import WarehouseReader


REGIME_KEYS: list[str] = [
    "All",
    "Bull", "Bear", "Calm_Bull", "Stress_Bear", "Narrow_Rally",
    "Vol_Low", "Vol_Mid", "Vol_High", "Vol_Extreme_Top10",
    "Breadth_High", "Breadth_Low",
    "Dispersion_High", "Dispersion_Low",
    "Mom_Pos", "Mom_Neg", "Mom_Crash",
    *[e[0] for e in STRUCTURAL_ERAS],
    *[c[0] for c in CRISIS_WINDOWS],
]

_GLOBAL_HUB_CACHE: dict[tuple[str, str, str, str, int], list[int]] = {}


def _get_global_hubs(
    peer_path: Any,
    active_dates: list[Any],
    regime: str,
    hub_top_n: int = 20,
) -> list[int]:
    """Identify the Top-N market-wide attention-sink hub peer_ids in the active window."""
    if not active_dates or hub_top_n <= 0:
        return []
    key = (str(peer_path), active_dates[0].isoformat(), active_dates[-1].isoformat(), regime, int(hub_top_n))
    if key in _GLOBAL_HUB_CACHE:
        return _GLOBAL_HUB_CACHE[key]
    if len(_GLOBAL_HUB_CACHE) >= 64:
        _GLOBAL_HUB_CACHE.clear()

    lf = (
        pl.scan_parquet(peer_path)
        .select(
            pl.col("date").cast(pl.Date),
            pl.col("peer_id").cast(pl.Int64),
            pl.col("attn_rollout").cast(pl.Float64),
        )
        .filter((pl.col("date") >= active_dates[0]) & (pl.col("date") <= active_dates[-1]))
    )
    if regime and regime != "All":
        lf = lf.filter(pl.col("date").is_in(active_dates))
    hubs_df = (
        lf.group_by("peer_id")
        .agg(pl.col("attn_rollout").sum().alias("tot_attn"))
        .sort("tot_attn", descending=True)
        .head(int(hub_top_n))
        .collect()
    )
    hub_ids = [int(x) for x in hubs_df["peer_id"].to_list()]
    _GLOBAL_HUB_CACHE[key] = hub_ids
    return hub_ids


def _spans_from_bool(dates: list[str], flags: np.ndarray) -> list[list[str]]:
    spans: list[list[str]] = []
    in_span = False
    start_d = ""
    for d_str, val in zip(dates, flags):
        if bool(val) and not in_span:
            start_d = d_str
            in_span = True
        elif not bool(val) and in_span:
            spans.append([start_d, d_str])
            in_span = False
    if in_span and dates:
        spans.append([start_d, dates[-1]])
    return spans


def compute_peer_influence(
    source: DatasetSource,
    role: str,
    security_id: int,
    warehouse: WarehouseReader,
    registry: SourceRegistry,
    *,
    start: str | None = None,
    end: str | None = None,
    days: int | None = 252,
    regime: str = "All",
    top_k: int = 12,
    hide_hubs: bool = False,
    hub_top_n: int = 20,
) -> dict[str, Any]:
    """Compute target-centric cross-sectional attention & signed peer influence over a window/regime."""
    peer_path = source.role_peer_influence.get(role)
    meta_path = source.role_peer_meta.get(role)
    peer_sources = [s.id for s in registry._sources.values() if s.role_peer_influence]

    sec_map = warehouse.get_security_map()
    t_meta = sec_map.get(security_id, {})
    target_info = {
        "security_id": int(security_id),
        "ticker": t_meta.get("ticker", str(security_id)),
        "comnam": t_meta.get("comnam", ""),
        "sector": t_meta.get("sector", "Other_Services"),
    }

    if peer_path is None or not peer_path.exists():
        return {
            "available": False,
            "source": source.id,
            "role": role,
            "target": target_info,
            "expected_path": f"outputs/{source.id}/peer_influence_{role}.parquet",
            "notebook_path": "notebooks/QH_v27_refined_colab.ipynb",
            "peer_sources": peer_sources,
            "regime_keys": REGIME_KEYS,
            "reason": f"No peer_influence_{role}.parquet found in '{source.id}'.",
        }

    # Row-group-pruned scan for the single target stock (~10-15ms on sorted Parquet)
    peer_lf = pl.scan_parquet(peer_path).filter(pl.col("target_id") == int(security_id))
    peer_df = peer_lf.select(
        pl.col("date").cast(pl.Date),
        pl.col("peer_id").cast(pl.Int64),
        pl.col("attn_l2").cast(pl.Float64),
        pl.col("attn_rollout").cast(pl.Float64),
        pl.col("signed_infl").cast(pl.Float64),
    ).collect()

    if peer_df.is_empty():
        return {
            "available": True,
            "empty": True,
            "source": source.id,
            "role": role,
            "target": target_info,
            "peer_sources": peer_sources,
            "regime_keys": REGIME_KEYS,
            "reason": f"Target {target_info['ticker']} (#{security_id}) has no active dates in {peer_path.name}.",
        }

    all_dates = sorted(peer_df["date"].unique().to_list())
    date_min_str = all_dates[0].isoformat()
    date_max_str = all_dates[-1].isoformat()

    # Load causal market regimes for regime/era filtering and timeline shading
    regimes_full = get_cached_regimes(source, warehouse)

    # Filter date window
    active_dates = all_dates
    if regime and regime != "All" and regime in regimes_full.columns:
        reg_dates = {
            pd.Timestamp(d).date()
            for d in regimes_full.index[regimes_full[regime].fillna(False).to_numpy(dtype=bool)]
        }
        active_dates = [d for d in active_dates if d in reg_dates]

    if start is not None or end is not None:
        s_d = pd.Timestamp(start).date() if start else (active_dates[0] if active_dates else all_dates[0])
        e_d = pd.Timestamp(end).date() if end else (active_dates[-1] if active_dates else all_dates[-1])
        active_dates = [d for d in active_dates if s_d <= d <= e_d]
    elif days is not None and days > 0 and len(active_dates) > days:
        active_dates = active_dates[-days:]

    if not active_dates:
        return {
            "available": True,
            "empty": True,
            "source": source.id,
            "role": role,
            "target": target_info,
            "date_min": date_min_str,
            "date_max": date_max_str,
            "peer_sources": peer_sources,
            "regime_keys": REGIME_KEYS,
            "reason": f"No active observations for {target_info['ticker']} in regime '{regime}' / chosen dates.",
        }

    active_set = set(active_dates)
    sub = peer_df.filter(pl.col("date").is_in(active_dates))
    n_days = len(active_dates)

    hidden_hub_ids: list[int] = []
    hidden_hub_tickers: list[str] = []
    if hide_hubs:
        hidden_hub_ids = _get_global_hubs(peer_path, active_dates, regime, hub_top_n=hub_top_n)
        hidden_hub_tickers = [sec_map.get(pid, {}).get("ticker", str(pid)) for pid in hidden_hub_ids]
        if hidden_hub_ids:
            sub_filtered = sub.filter(~pl.col("peer_id").is_in(hidden_hub_ids))
            if not sub_filtered.is_empty():
                sub = sub_filtered

    # Target meta (self-attention & entropy)
    meta_map: dict[Any, tuple[float | None, float | None, float | None]] = {}
    if meta_path is not None and meta_path.exists():
        mdf = (
            pl.scan_parquet(meta_path)
            .filter(pl.col("target_id") == int(security_id))
            .with_columns(pl.col("date").cast(pl.Date))
            .filter(pl.col("date").is_in(active_dates))
            .collect()
        )
        for r in mdf.to_dicts():
            meta_map[r["date"]] = (
                _safe(r.get("self_attn")),
                _safe(r.get("attn_entropy")),
                _safe(r.get("peer_infl_sum")),
            )

    # Target predicted rank, percentile, score & 1d return from predictions_{role}.parquet
    pred = source.load_predictions(role)
    p_win = pred.filter(pl.col("date").is_in(active_dates))
    t_pred_map: dict[Any, dict[str, float | None]] = {}
    if not p_win.is_empty():
        ranked = p_win.with_columns(
            pl.col("score").rank(method="average", descending=True).over("date").alias("pred_rank"),
            pl.len().over("date").alias("n_day"),
        ).with_columns(
            (100.0 * (1.0 - (pl.col("pred_rank") - 1.0) / pl.max_horizontal(pl.col("n_day") - 1, pl.lit(1)))).alias("pred_pct")
        ).filter(pl.col("security_id") == int(security_id))
        for r in ranked.to_dicts():
            t_pred_map[r["date"]] = {
                "pred_rank": _safe(r.get("pred_rank")),
                "pred_pct": _safe(r.get("pred_pct")),
                "score": _safe(r.get("score")),
                "ret1d_pct": _safe(r["label"] * 100.0) if r.get("label") is not None else None,
            }

    # Aggregate peer stats over active window (using mean over all n_days so sparse appearances are weighted cleanly)
    agg = (
        sub.group_by("peer_id")
        .agg(
            (pl.col("attn_rollout").sum() / n_days).alias("mean_rollout"),
            (pl.col("attn_l2").sum() / n_days).alias("mean_attn_l2"),
            (pl.col("signed_infl").sum() / n_days).alias("mean_infl"),
            (pl.col("signed_infl").abs().sum() / n_days).alias("mean_abs_infl"),
            pl.len().alias("active_days"),
        )
        .sort("mean_rollout", descending=True)
    )
    agg_rows = agg.to_dicts()

    # Select top_k peers by rollout attention + ensure top positive & negative signed influencers included
    top_attn_ids = [int(r["peer_id"]) for r in agg_rows[:top_k]]
    pos_sorted = sorted(agg_rows, key=lambda r: float(r["mean_infl"] or 0.0), reverse=True)
    neg_sorted = sorted(agg_rows, key=lambda r: float(r["mean_infl"] or 0.0))

    corr_ids = list(
        dict.fromkeys(
            [int(security_id)]
            + top_attn_ids
            + [int(r["peer_id"]) for r in pos_sorted[:6]]
            + [int(r["peer_id"]) for r in neg_sorted[:6]]
        )
    )

    # Realized return correlation between target & candidate peers over active window
    corr_map: dict[int, float | None] = {}
    try:
        panel = warehouse.get_panel_ohlcv_window(
            corr_ids,
            active_dates[0].isoformat(),
            active_dates[-1].isoformat(),
        )
        if not panel.empty:
            piv = panel.pivot(index="date", columns="security_id", values="close").sort_index()
            rets = piv.pct_change().dropna(how="all")
            if int(security_id) in rets.columns:
                t_ser = rets[int(security_id)]
                for pid in corr_ids:
                    if pid == int(security_id) or pid not in rets.columns:
                        continue
                    pair = pd.concat([t_ser, rets[pid]], axis=1).dropna()
                    if len(pair) >= 5 and pair.iloc[:, 0].std() > 1e-12 and pair.iloc[:, 1].std() > 1e-12:
                        corr_map[pid] = _safe(float(pair.iloc[:, 0].corr(pair.iloc[:, 1])))
    except Exception:
        corr_map = {}

    def _pack_peer(r: dict[str, Any]) -> dict[str, Any]:
        pid = int(r["peer_id"])
        pm = sec_map.get(pid, {})
        sec = pm.get("sector", "Other_Services")
        return {
            "peer_id": pid,
            "ticker": pm.get("ticker", str(pid)),
            "comnam": pm.get("comnam", ""),
            "sector": sec,
            "same_sector": sec == target_info["sector"],
            "attn_pct": _safe(float(r["mean_rollout"]) * 100.0),
            "attn_l2_pct": _safe(float(r["mean_attn_l2"]) * 100.0),
            "signed_infl": _safe(float(r["mean_infl"])),
            "abs_infl": _safe(float(r["mean_abs_infl"])),
            "active_days_pct": _safe(float(r["active_days"]) / max(n_days, 1) * 100.0),
            "ret_corr": corr_map.get(pid),
        }

    top_peers = [_pack_peer(r) for r in agg_rows[:top_k]]
    pos_peers = [_pack_peer(r) for r in pos_sorted if float(r["mean_infl"] or 0.0) > 0][:6]
    neg_peers = [_pack_peer(r) for r in neg_sorted if float(r["mean_infl"] or 0.0) < 0][:6]

    # Sector breakdown across all captured peers
    sec_attn: dict[str, float] = {}
    sec_infl: dict[str, float] = {}
    sec_cnt: dict[str, int] = {}
    total_captured_attn = 0.0
    for r in agg_rows:
        pid = int(r["peer_id"])
        sec = sec_map.get(pid, {}).get("sector", "Other_Services")
        a = float(r["mean_rollout"] or 0.0)
        inf = float(r["mean_infl"] or 0.0)
        sec_attn[sec] = sec_attn.get(sec, 0.0) + a
        sec_infl[sec] = sec_infl.get(sec, 0.0) + inf
        sec_cnt[sec] = sec_cnt.get(sec, 0) + 1
        total_captured_attn += a

    sectors_list = sorted(
        [
            {
                "sector": sec,
                "share_pct": _safe((val / total_captured_attn) * 100.0 if total_captured_attn > 1e-12 else 0.0),
                "signed_infl": _safe(sec_infl.get(sec, 0.0)),
                "n_peers": sec_cnt.get(sec, 0),
                "is_target_sector": sec == target_info["sector"],
            }
            for sec, val in sec_attn.items()
        ],
        key=lambda x: x["share_pct"] or 0.0,
        reverse=True,
    )

    same_sec_share = next((s["share_pct"] for s in sectors_list if s["is_target_sector"]), 0.0) or 0.0
    top3_share = (
        sum(float(r["mean_rollout"] or 0.0) for r in agg_rows[:3]) / total_captured_attn * 100.0
        if total_captured_attn > 1e-12
        else 0.0
    )

    # Build synced timeline & heatmap (bucketed automatically for long windows so both grids share exact x-axis)
    if n_days <= 130:
        freq = "D"
    elif n_days <= 650:
        freq = "W-FRI"
    else:
        freq = "ME"

    idx_dt = pd.to_datetime(active_dates)
    tl_df = pd.DataFrame(
        {
            "pred_pct": [t_pred_map.get(d, {}).get("pred_pct") for d in active_dates],
            "pred_rank": [t_pred_map.get(d, {}).get("pred_rank") for d in active_dates],
            "ret1d_pct": [t_pred_map.get(d, {}).get("ret1d_pct") for d in active_dates],
            "self_attn": [
                (meta_map[d][0] * 100.0) if (d in meta_map and meta_map[d][0] is not None) else None
                for d in active_dates
            ],
            "entropy": [meta_map[d][1] if d in meta_map else None for d in active_dates],
            "bear": [
                bool(regimes_full.loc[pd.Timestamp(d), "Bear"]) if pd.Timestamp(d) in regimes_full.index else False
                for d in active_dates
            ],
        },
        index=idx_dt,
    )

    sub_top_pd = sub.filter(pl.col("peer_id").is_in(top_attn_ids)).to_pandas()
    sub_top_pd["date"] = pd.to_datetime(sub_top_pd["date"])
    piv_attn = sub_top_pd.pivot_table(index="date", columns="peer_id", values="attn_rollout", aggfunc="mean").reindex(index=idx_dt, columns=top_attn_ids).fillna(0.0) * 100.0
    piv_infl = sub_top_pd.pivot_table(index="date", columns="peer_id", values="signed_infl", aggfunc="mean").reindex(index=idx_dt, columns=top_attn_ids).fillna(0.0)

    if freq != "D":
        tl_b = pd.DataFrame(
            {
                "pred_pct": tl_df["pred_pct"].resample(freq).mean(),
                "pred_rank": tl_df["pred_rank"].resample(freq).mean(),
                "ret1d_pct": tl_df["ret1d_pct"].resample(freq).sum(),
                "self_attn": tl_df["self_attn"].resample(freq).mean(),
                "entropy": tl_df["entropy"].resample(freq).mean(),
                "bear": tl_df["bear"].astype(float).resample(freq).max().fillna(0.0) > 0.5,
            }
        ).dropna(how="all", subset=["pred_pct", "self_attn"])
        piv_attn = piv_attn.resample(freq).mean().reindex(tl_b.index).fillna(0.0)
        piv_infl = piv_infl.resample(freq).mean().reindex(tl_b.index).fillna(0.0)
        bucket_dates = [d.strftime("%Y-%m" if freq == "ME" else "%Y-%m-%d") for d in tl_b.index]
    else:
        tl_b = tl_df
        bucket_dates = [d.strftime("%Y-%m-%d") for d in tl_b.index]

    # Order heatmap y-axis bottom-to-top so #1 peer sits at top of heatmap
    hm_peer_ids = list(reversed(top_attn_ids))
    hm_peer_labels = [sec_map.get(pid, {}).get("ticker", str(pid)) for pid in hm_peer_ids]
    hm_attn_vals: list[list[Any]] = []
    hm_infl_vals: list[list[Any]] = []
    a_arr = piv_attn[hm_peer_ids].to_numpy(dtype=np.float64)
    i_arr = piv_infl[hm_peer_ids].to_numpy(dtype=np.float64)
    for ti in range(len(bucket_dates)):
        for pi in range(len(hm_peer_ids)):
            av = a_arr[ti, pi]
            iv = i_arr[ti, pi]
            hm_attn_vals.append([ti, pi, round(float(av), 3) if math.isfinite(av) else 0.0])
            hm_infl_vals.append([ti, pi, round(float(iv), 4) if math.isfinite(iv) else 0.0])

    # True dynamic per-bucket top-K peers (captures regime handoffs beyond global top-K)
    b_dates_np = tl_b.index.to_numpy(dtype="datetime64[ns]")
    sub_pd = sub.select(["date", "peer_id", "attn_rollout", "signed_infl"]).to_pandas()
    sub_dt = pd.to_datetime(sub_pd["date"]).to_numpy(dtype="datetime64[ns]")
    bidx_arr = np.clip(np.searchsorted(b_dates_np, sub_dt, side="left"), 0, max(len(b_dates_np) - 1, 0))
    sub_pd["bidx"] = bidx_arr
    b_agg = (
        sub_pd.groupby(["bidx", "peer_id"], sort=False)
        .agg(attn=("attn_rollout", "mean"), infl=("signed_infl", "mean"))
        .reset_index()
        .sort_values(["bidx", "attn"], ascending=[True, False])
    )
    bucket_peers: list[list[list[Any]]] = [[] for _ in range(len(bucket_dates))]
    catalog_ids: set[int] = set(int(pid) for pid in top_attn_ids)
    for bidx_val, grp in b_agg.groupby("bidx", sort=False):
        bi = int(bidx_val)
        top_g = grp.head(top_k)
        rows_b: list[list[Any]] = []
        for r in top_g.itertuples(index=False):
            pid = int(r.peer_id)
            av = float(r.attn) * 100.0
            iv = float(r.infl)
            rows_b.append([pid, round(av, 3) if math.isfinite(av) else 0.0, round(iv, 4) if math.isfinite(iv) else 0.0])
            catalog_ids.add(pid)
        bucket_peers[bi] = rows_b

    peer_catalog: dict[str, dict[str, Any]] = {}
    for pid in catalog_ids:
        pm = sec_map.get(pid, {})
        sec = pm.get("sector", "Other_Services")
        peer_catalog[str(pid)] = {
            "peer_id": pid,
            "ticker": pm.get("ticker", str(pid)),
            "comnam": pm.get("comnam", ""),
            "sector": sec,
            "same_sector": sec == target_info["sector"],
            "ret_corr": corr_map.get(pid),
        }

    mean_self = _safe(float(tl_df["self_attn"].dropna().mean())) if not tl_df["self_attn"].dropna().empty else None
    mean_ent = _safe(float(tl_df["entropy"].dropna().mean())) if not tl_df["entropy"].dropna().empty else None

    return {
        "available": True,
        "empty": False,
        "source": source.id,
        "role": role,
        "regime": regime,
        "hide_hubs": bool(hide_hubs),
        "hidden_hubs": hidden_hub_tickers,
        "n_days": n_days,
        "bucket_freq": freq,
        "date_min": date_min_str,
        "date_max": date_max_str,
        "peer_sources": peer_sources,
        "regime_keys": REGIME_KEYS,
        "target": target_info,
        "kpis": {
            "mean_self_attn_pct": mean_self,
            "mean_entropy": mean_ent,
            "same_sector_share_pct": _safe(same_sec_share),
            "top3_share_pct": _safe(top3_share),
        },
        "timeline": {
            "dates": bucket_dates,
            "pred_pct": _safe_list(tl_b["pred_pct"].to_numpy(dtype=np.float64), 2),
            "pred_rank": _safe_list(tl_b["pred_rank"].to_numpy(dtype=np.float64), 1),
            "ret1d_pct": _safe_list(tl_b["ret1d_pct"].to_numpy(dtype=np.float64), 2),
            "self_attn": _safe_list(tl_b["self_attn"].to_numpy(dtype=np.float64), 2),
            "entropy": _safe_list(tl_b["entropy"].to_numpy(dtype=np.float64), 3),
            "bear_spans": _spans_from_bool(bucket_dates, tl_b["bear"].to_numpy(dtype=bool)),
        },
        "heatmap": {
            "dates": bucket_dates,
            "peer_ids": hm_peer_ids,
            "peers": hm_peer_labels,
            "attn_values": hm_attn_vals,
            "infl_values": hm_infl_vals,
        },
        "bucket_peers": bucket_peers,
        "peer_catalog": peer_catalog,
        "peers": top_peers,
        "pos_peers": pos_peers,
        "neg_peers": neg_peers,
        "sectors": sectors_list,
    }
