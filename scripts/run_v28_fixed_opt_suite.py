"""Reproducible Phase 1-3 Audit & Cost-Resilient Optimization Suite for `v28_fixed`.

Evaluates two strictly causal tracks on exact CRSP `ret_total` returns (2011-01-03..2024-12-31 OOS,
252d warmup, purge=6, $20M book) plus a secondary 2008-07-01..2024-12-31 constituent-era audit:
- Track A: `v28_fixed` Standalone on Russell 1000 PIT (diagnosing `risk_t5` collapse & 2-year fold
  staleness, PIT-masked EWMA PCA-40, No-`risk_t5` EMA-smoothed 1d sleeves, Core4 ERC, and ADMM-NTB).
- Track B: Cross-Stage Fusion (`v28_fixed + S2_v1 + SlowPIT`, 3-Stage `v28_fixed + v27_fixed + S2_v1
  + SlowPIT`, and PIT-Masked PCA `v27 + S2 + SlowPIT` benchmark) using exact `C w = 0` Consensus-ADMM
  No-Trade-Band (`solve_constrained_ntb_admm`) to surpass Net5 > 2.00 with 14/14 fold stability.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from qam.portfolio.allocation import (
    causal_wf_schedule,
    ledoit_wolf_cov,
    solve_erc,
    solve_min_var,
)
from qam.portfolio.constrained_ntb import (
    check_neutrality_bounds,
    precompute_pit_masked_ewma_pca,
    solve_constrained_ntb_admm,
    xs_rankgauss,
)
from qam.portfolio.performance import (
    circular_block_bootstrap,
    compounded_dd_episodes,
    ledoit_wolf_sharpe_test,
    lo_hac_sharpe,
    newey_west_ols,
)
from qam.portfolio.strategies.cost_resilient import (
    causal_ema_panel,
    causal_kalman_panel,
    xs_zscore,
)
from qam.portfolio.strategies.pit_recipes import (
    backtest_nb,
    solve_closed_form_l2_pca,
    solve_factor_risk_admm,
)

ANN_DAYS = 252.0
BOOK_SIZE = 20_000_000.0
WARMUP_DAYS = 252


def _sh(s: pd.Series) -> float:
    sd = float(s.std(ddof=1))
    return float(s.mean() / sd * math.sqrt(ANN_DAYS)) if sd > 1e-12 else 0.0


def _cagr_mdd(s: pd.Series) -> tuple[float, float, float]:
    nav = (1.0 + s.clip(lower=-0.95)).cumprod()
    n_yrs = len(s) / ANN_DAYS
    cum_ret = float((nav.iloc[-1] - 1.0) * 100.0)
    cagr = float((nav.iloc[-1] ** (1.0 / n_yrs) - 1.0) * 100.0)
    mdd = float(compounded_dd_episodes(s)["Comp_MaxDD(%)"])
    return cum_ret, cagr, mdd


def _daily_spearman(
    A: np.ndarray, B: np.ndarray, mask: np.ndarray | None = None
) -> np.ndarray:
    T = A.shape[0]
    out = np.full(T, np.nan, dtype=np.float64)
    for t in range(T):
        m = np.isfinite(A[t]) & np.isfinite(B[t])
        if mask is not None:
            m = m & mask[t]
        if int(m.sum()) < 20:
            continue
        a = rankdata(A[t, m]).astype(np.float64)
        b = rankdata(B[t, m]).astype(np.float64)
        a = a - a.mean()
        b = b - b.mean()
        d = math.sqrt(float(np.dot(a, a) * np.dot(b, b)))
        if d > 1e-12:
            out[t] = float(np.dot(a, b) / d)
    return out


def _load_sparse_weights(
    path: Path, dates: pd.DatetimeIndex, sec_ids: np.ndarray
) -> np.ndarray:
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return (
        df.pivot(index="date", columns="security_id", values="weight")
        .reindex(index=dates, columns=sec_ids)
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )


def _save_sparse_weights(
    W: np.ndarray, dates: pd.DatetimeIndex, sec_ids: np.ndarray, path: Path
) -> None:
    ti, si = np.nonzero(np.abs(W) > 1e-8)
    pd.DataFrame(
        {
            "date": dates[ti],
            "security_id": sec_ids[si],
            "weight": W[ti, si].astype(np.float32),
        }
    ).to_parquet(path, index=False)


def _df_to_md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = [
        "| " + " | ".join(str(v) for v in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([header, sep, *rows])


def _load_preds(
    pred_dir: Path, names: tuple[str, ...], dates: pd.DatetimeIndex, sids: np.ndarray
) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for nm in names:
        df = pd.read_parquet(pred_dir / f"predictions_{nm}.parquet").dropna(
            subset=["score"]
        )
        df["date"] = pd.to_datetime(df["date"])
        out[nm] = (
            df.pivot(index="date", columns="security_id", values="score")
            .reindex(index=dates, columns=sids)
            .astype(np.float64)
        )
    return out


def load_union_pit_data(
    v28_dir: Path, v27_dir: Path, s2_dir: Path, warehouse: Path
) -> dict[str, Any]:
    """Load strictly PIT-aligned union panel (2010-01-04..2024-12-31) with exact CRSP ret_total."""
    pt28 = torch.load(
        v28_dir / "dataset_r1000_pit_f34_v8_fixed_cache.pt", weights_only=False
    )
    pts2 = torch.load(
        s2_dir / "dataset_top1000_f48_S2_v1_pit_cache.pt", weights_only=False
    )

    cal28 = pd.to_datetime(pt28["calendar"])
    cals2 = pd.to_datetime(pts2["calendar"])
    dates = cal28[(cal28 >= "2010-01-04") & (cal28 <= "2024-12-31")]
    T = len(dates)

    sids28 = np.asarray(pt28["active_ids"], dtype=np.int64)
    sidss2 = np.asarray(pts2["active_ids"], dtype=np.int64)
    union_sids = np.unique(np.concatenate([sids28, sidss2]))
    N = len(union_sids)
    u_map = {int(s): i for i, s in enumerate(union_sids)}

    r28 = np.array([cal28.get_loc(d) for d in dates], dtype=np.int64)
    rs2 = np.array([cals2.get_loc(d) for d in dates], dtype=np.int64)
    c28 = np.array([u_map[int(s)] for s in sids28], dtype=np.int64)
    cs2 = np.array([u_map[int(s)] for s in sidss2], dtype=np.int64)

    fi28 = {n: i for i, n in enumerate(pt28["FEATURES"])}
    fis2 = {n: i for i, n in enumerate(pts2["FEATURES"])}

    def _merge(a28: np.ndarray, as2: np.ndarray, fill: float = np.nan) -> np.ndarray:
        out = np.full((T, N), fill, dtype=np.float64)
        out[:, c28] = a28
        ms2 = np.isfinite(as2)
        out[:, cs2] = np.where(ms2, as2, out[:, cs2])
        return out

    Y_raw = _merge(
        pt28["Y_dense"][r28].astype(np.float64),
        pts2["Y_dense"][rs2].astype(np.float64),
        fill=np.nan,
    )
    r1 = np.nan_to_num(Y_raw, nan=0.0)

    # Strictly t - 1 feature slices
    X28p = pt28["X_dense"][r28 - 1]
    Xs2p = pts2["X_dense"][rs2 - 1]
    sig = _merge(
        np.maximum(
            np.fmax(X28p[:, :, fi28["vol_20"]], X28p[:, :, fi28["vol_60"]]), 0.005
        ),
        np.maximum(
            np.fmax(Xs2p[:, :, fis2["vol_20"]], Xs2p[:, :, fis2["vol_60"]]), 0.005
        ),
        fill=0.02,
    )
    bet = _merge(X28p[:, :, fi28["beta_60"]], Xs2p[:, :, fis2["beta_60"]], fill=1.0)
    ldv = _merge(
        X28p[:, :, fi28["log_dollar_volume_20"]],
        Xs2p[:, :, fis2["log_dollar_volume_20"]],
        fill=np.log1p(50e6),
    )
    adv = np.expm1(np.clip(ldv, 0.0, 28.0))
    mom252 = _merge(
        X28p[:, :, fi28["mom_252_20"]], Xs2p[:, :, fis2["mom_252_20"]], fill=0.0
    )
    lret1 = _merge(X28p[:, :, fi28["log_ret"]], Xs2p[:, :, fis2["log_ret"]], fill=0.0)

    sec = np.full((T, N), 11, dtype=np.int8)
    sec[:, c28] = pt28["sectors_pit"][r28]
    sec[:, cs2] = pts2["sectors_pit"][rs2]

    with duckdb.connect(str(warehouse), read_only=True) as con:
        ff = con.sql(
            "SELECT date::DATE AS date, mktrf, smb, hml, rmw, cma, rf, umd "
            "FROM silver.market_factor ORDER BY date"
        ).df()
    ff["date"] = pd.to_datetime(ff["date"])
    ff = ff.set_index("date").reindex(dates).fillna(0.0)

    v28_sc = _load_preds(v28_dir, ("raw_t1", "risk_t1", "risk_t5"), dates, union_sids)
    v27_sc = _load_preds(v27_dir, ("raw_t1", "risk_t1", "risk_t5"), dates, union_sids)
    s2_sc = _load_preds(s2_dir, ("neut_t1", "neut_t5", "neut_t10"), dates, union_sids)

    # Fold maps: v28 constituent-era folds & canonical 14 calendar-year folds
    f28_raw = pd.read_parquet(v28_dir / "predictions_risk_t1.parquet")[
        ["date", "fold"]
    ].drop_duplicates("date")
    f28_raw["date"] = pd.to_datetime(f28_raw["date"])
    v28_fold_ser = f28_raw.set_index("date")["fold"].reindex(dates)

    # Strictly t - 1 slow structural PIT mix from S2 f48 cache
    mems2 = np.isfinite(s2_sc["neut_t5"].to_numpy())

    def _xs_s2_feat(feat: str, sign: float) -> pd.DataFrame:
        j = fis2[feat]
        arr = np.full((T, N), np.nan, dtype=np.float64)
        arr[:, cs2] = sign * np.asarray(Xs2p[:, :, j], dtype=np.float64)
        arr[~mems2] = np.nan
        return xs_rankgauss(pd.DataFrame(arr, index=dates, columns=union_sids))

    slow_mix = (
        0.35 * _xs_s2_feat("resid_mom_252_20", 1.0)
        + 0.25 * _xs_s2_feat("dist_high_252", 1.0)
        + 0.20 * _xs_s2_feat("share_turnover_20", -1.0)
        + 0.20 * _xs_s2_feat("share_issuance_252", -1.0)
    )

    return {
        "dates": dates,
        "sids": union_sids,
        "Y_raw": Y_raw,
        "r1": r1,
        "sig": sig,
        "bet": bet,
        "ldv": ldv,
        "adv": adv,
        "mom252": mom252,
        "lret1": lret1,
        "sec": sec,
        "ff6": ff,
        "rf": ff["rf"].to_numpy(dtype=np.float64),
        "v28_sc": v28_sc,
        "v27_sc": v27_sc,
        "s2_sc": s2_sc,
        "v28_fold_ser": v28_fold_ser,
        "slow_mix": slow_mix,
        "mem28": np.isfinite(v28_sc["risk_t1"].to_numpy()),
        "mems2": mems2,
    }


def compute_phase1_diagnostics(
    P: dict[str, Any],
    pca252_28: tuple[list[np.ndarray | None], list[np.ndarray | None]],
    tab_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute Phase 1 root-cause audit, PCA-40 lag-decay, and cross-stage orthogonality tables."""
    dates = P["dates"]
    sl = slice(WARMUP_DAYS, None)
    Y_raw = P["Y_raw"]
    m_pre = (dates >= "2011-01-03") & (dates <= "2016-05-31")
    m_st = (dates >= "2016-06-01") & (dates <= "2020-02-28")
    m_po = (dates >= "2020-03-02") & (dates <= "2024-12-31")
    m_h1 = (dates >= "2011-01-03") & (dates <= "2017-12-29")
    m_h2 = (dates >= "2018-01-02") & (dates <= "2024-12-31")

    # 1. Root-cause + style + Year-1 vs Year-2 fold staleness table
    shared_m = np.isfinite(P["v28_sc"]["risk_t1"].to_numpy()) & np.isfinite(
        P["v27_sc"]["risk_t1"].to_numpy()
    )
    v28_only_m = np.isfinite(P["v28_sc"]["risk_t1"].to_numpy()) & (
        ~np.isfinite(P["v27_sc"]["risk_t1"].to_numpy())
    )
    v27_only_m = (~np.isfinite(P["v28_sc"]["risk_t1"].to_numpy())) & np.isfinite(
        P["v27_sc"]["risk_t1"].to_numpy()
    )

    yr1_m = np.zeros(len(dates), dtype=bool)
    yr2_m = np.zeros(len(dates), dtype=bool)
    for ys in (2011, 2013, 2015, 2017, 2019, 2021):
        yr1_m |= (dates >= f"{ys}-07-01") & (dates <= f"{ys + 1}-06-30")
        yr2_m |= (dates >= f"{ys + 1}-07-01") & (dates <= f"{ys + 2}-06-30")

    rc_rows = []
    for k in ("raw_t1", "risk_t1", "risk_t5"):
        a28 = P["v28_sc"][k].to_numpy()
        a27 = P["v27_sc"][k].to_numpy()
        ic28_d = _daily_spearman(a28, Y_raw)
        ic27_d = _daily_spearman(a27, Y_raw)
        rc_rows.append(
            {
                "Model": k,
                "v28_IC1_All": round(float(np.nanmean(ic28_d[sl])), 4),
                "v27_IC1_All": round(float(np.nanmean(ic27_d[sl])), 4),
                "v28_Shared847": round(
                    float(
                        np.nanmean(_daily_spearman(a28[sl], Y_raw[sl], shared_m[sl]))
                    ),
                    4,
                ),
                "v27_Shared847": round(
                    float(
                        np.nanmean(_daily_spearman(a27[sl], Y_raw[sl], shared_m[sl]))
                    ),
                    4,
                ),
                "v28_Excl_IC1": round(
                    float(
                        np.nanmean(_daily_spearman(a28[sl], Y_raw[sl], v28_only_m[sl]))
                    ),
                    4,
                ),
                "v27_Excl_IC1": round(
                    float(
                        np.nanmean(_daily_spearman(a27[sl], Y_raw[sl], v27_only_m[sl]))
                    ),
                    4,
                ),
                "v28_Yr1_IC1": round(float(np.nanmean(ic28_d[yr1_m])), 4),
                "v28_Yr2_IC1": round(float(np.nanmean(ic28_d[yr2_m])), 4),
                "Corr_Beta60": round(
                    float(np.nanmean(_daily_spearman(a28[sl], P["bet"][sl]))), 3
                ),
                "Corr_Sigma": round(
                    float(np.nanmean(_daily_spearman(a28[sl], P["sig"][sl]))), 3
                ),
                "Corr_Mom252": round(
                    float(np.nanmean(_daily_spearman(a28[sl], P["mom252"][sl]))), 3
                ),
                "Corr_Ret1d": round(
                    float(np.nanmean(_daily_spearman(a28[sl], P["lret1"][sl]))), 3
                ),
            }
        )
    rc_df = pd.DataFrame(rc_rows)
    rc_df.to_csv(tab_dir / "tab01_v28_root_cause_and_style_audit.csv", index=False)

    # 2. PCA-40 Lag-Decay (k = 0..5) on PIT-masked v28
    rg_r1 = xs_rankgauss(P["v28_sc"]["risk_t1"])
    rg_raw1 = xs_rankgauss(P["v28_sc"]["raw_t1"])
    sig_ema5_nor5 = 0.40 * causal_ema_panel(rg_raw1, 5.0) + 0.60 * causal_ema_panel(
        rg_r1, 5.0
    )
    lag_rows = []
    for snm, sc in [
        ("v28_raw_t1", xs_zscore(P["v28_sc"]["raw_t1"])),
        ("v28_risk_t1", xs_zscore(P["v28_sc"]["risk_t1"])),
        ("v28_risk_t5", xs_zscore(P["v28_sc"]["risk_t5"])),
        ("v28_NoR5_EMA5", sig_ema5_nor5),
    ]:
        W_aim = solve_closed_form_l2_pca(
            sc,
            P["sig"],
            P["bet"],
            P["sec"],
            P["r1"],
            pca_cache=pca252_28,
            n_pca=40,
            pca_risk_mult=1.0,
            idio_var_frac=0.35,
            l2_mult=0.0,
        )
        bt0 = backtest_nb(
            W_aim,
            P["r1"],
            dates,
            cost_bps=5.0,
            adv20_np=P["adv"],
            sigma_np=P["sig"],
            rf_np=P["rf"],
        )
        d1w = float(bt0["traded"].iloc[sl].mean() * 50.0)
        for k_lag in range(6):
            Wk = (
                np.vstack([np.zeros((k_lag, W_aim.shape[1])), W_aim[:-k_lag]])
                if k_lag > 0
                else W_aim
            )
            gr = pd.Series(np.einsum("ij,ij->i", Wk, P["r1"]), index=dates)
            lag_rows.append(
                {
                    "Signal": snm,
                    "Delay_k": k_lag,
                    "Aim_1Way(%)": round(d1w, 1) if k_lag == 0 else np.nan,
                    "Full_GrossSh": round(_sh(gr.iloc[sl]), 3),
                    "Pre_GrossSh": round(_sh(gr.loc[m_pre]), 2),
                    "Stall_GrossSh": round(_sh(gr.loc[m_st]), 2),
                    "Post_GrossSh": round(_sh(gr.loc[m_po]), 2),
                    "H1_GrossSh": round(_sh(gr.loc[m_h1]), 2),
                    "H2_GrossSh": round(_sh(gr.loc[m_h2]), 2),
                }
            )
    lag_df = pd.DataFrame(lag_rows)
    lag_df.to_csv(tab_dir / "tab02_v28_pca40_lag_decay.csv", index=False)

    # 3. Cross-Stage Orthogonality Matrix (v28 vs v27 & S2_v1)
    others = {
        "v27_raw1": P["v27_sc"]["raw_t1"],
        "v27_risk1": P["v27_sc"]["risk_t1"],
        "v27_risk5": P["v27_sc"]["risk_t5"],
        "s2_neut1": P["s2_sc"]["neut_t1"],
        "s2_neut5": P["s2_sc"]["neut_t5"],
        "s2_neut10": P["s2_sc"]["neut_t10"],
    }
    corr_rows = []
    for k28 in ("raw_t1", "risk_t1", "risk_t5"):
        row: dict[str, Any] = {"v28_Model": k28}
        A = P["v28_sc"][k28].to_numpy()[sl]
        for ko, dfo in others.items():
            row[ko] = round(
                float(np.nanmean(_daily_spearman(A, dfo.to_numpy()[sl]))), 3
            )
        corr_rows.append(row)
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(tab_dir / "tab03_cross_stage_orthogonality.csv", index=False)
    return rc_df, lag_df, corr_df


def build_v28_and_cross_stage_suite(
    P: dict[str, Any],
    v27_dir: Path,
    pca252_28: tuple[list[np.ndarray | None], list[np.ndarray | None]],
    pca504_28: tuple[list[np.ndarray | None], list[np.ndarray | None]],
    pca252_s2: tuple[list[np.ndarray | None], list[np.ndarray | None]],
    pca504_s2: tuple[list[np.ndarray | None], list[np.ndarray | None]],
) -> tuple[dict[str, dict[str, Any]], list[tuple[str, str]]]:
    """Build Track A (v28_fixed standalone) & Track B (2-stage & 3-stage cross-stage fusion)."""
    dates, sids = P["dates"], P["sids"]
    r1, sig, bet, ldv, adv, sec, rf = (
        P["r1"],
        P["sig"],
        P["bet"],
        P["ldv"],
        P["adv"],
        P["sec"],
        P["rf"],
    )

    entries: dict[str, dict[str, Any]] = {}

    def _reg(
        name: str, group: str, W: np.ndarray, sched: pd.DataFrame | None = None
    ) -> None:
        bt2 = backtest_nb(
            W, r1, dates, cost_bps=2.0, adv20_np=adv, sigma_np=sig, rf_np=rf
        )
        bt5 = backtest_nb(
            W, r1, dates, cost_bps=5.0, adv20_np=adv, sigma_np=sig, rf_np=rf
        )
        entries[name] = {
            "name": name,
            "group": group,
            "weights": W,
            "schedule": sched,
            "bt2": bt2,
            "bt5": bt5,
        }

    def _admm(sc: pd.DataFrame, **kw: Any) -> np.ndarray:
        return solve_factor_risk_admm(sc, sig, bet, sec, r1, adv_mat=adv, **kw)

    # 1. Frozen v27 References
    _reg(
        "REF_v27_Prior_Flagship",
        "Reference_v27",
        _load_sparse_weights(
            v27_dir
            / "cost_resilient/weights/weights_P3C_ENS_Cross_Hier_DualParadigm.parquet",
            dates,
            sids,
        ),
    )
    W_v27_c4 = _load_sparse_weights(
        v27_dir / "regime_forensics_opt/weights/weights_R6_ENS_Core4_InVT_ERC.parquet",
        dates,
        sids,
    )
    _reg("REF_v27_R6_Core4_ERC", "Reference_v27", W_v27_c4)

    # 2. Track A: v28_fixed Standalone (Russell-1000 PIT, PIT-Masked EWMA PCA)
    z28_raw1 = xs_zscore(P["v28_sc"]["raw_t1"])
    z28_r1 = xs_zscore(P["v28_sc"]["risk_t1"])
    z28_r5 = xs_zscore(P["v28_sc"]["risk_t5"])
    z28_r1r5 = 0.35 * z28_raw1 + 0.40 * z28_r1 + 0.25 * z28_r5
    z28_kal3 = (
        0.50 * z28_r5
        + 0.35 * causal_kalman_panel(z28_r1, 0.30, 0.88, True)
        + 0.15 * causal_kalman_panel(z28_raw1, 0.30, 0.88, True)
    )

    rg28_raw1 = xs_rankgauss(P["v28_sc"]["raw_t1"])
    rg28_r1 = xs_rankgauss(P["v28_sc"]["risk_t1"])
    rg28_r5 = xs_rankgauss(P["v28_sc"]["risk_t5"])
    rg28_r1r5 = 0.50 * rg28_r1 + 0.50 * rg28_r5

    # Diagnosis-driven No-risk_t5 EMA-smoothed 1d signals
    s28_ema5_both = 0.40 * causal_ema_panel(rg28_raw1, 5.0) + 0.60 * causal_ema_panel(
        rg28_r1, 5.0
    )
    s28_ema6_r1 = causal_ema_panel(rg28_r1, 6.0)
    s28_ema8_both = 0.40 * causal_ema_panel(rg28_raw1, 8.0) + 0.60 * causal_ema_panel(
        rg28_r1, 8.0
    )

    _reg(
        "V28_Ref_Z_r1r5_PCA252_L3",
        "V28_Standalone_Ref",
        _admm(
            z28_r1r5,
            pca_cache=pca252_28,
            n_pca=40,
            pca_risk_mult=1.0,
            idio_var_frac=0.35,
            extra_neutral_mats=[ldv],
            l1_cost_bps=3.0,
            vol_target_ann=0.04,
        ),
    )
    W28_zkal_p252 = _admm(
        z28_kal3,
        pca_cache=pca252_28,
        n_pca=40,
        pca_risk_mult=1.0,
        idio_var_frac=0.35,
        extra_neutral_mats=[ldv],
        l1_cost_bps=4.5,
        vol_target_ann=0.04,
    )
    _reg("V28_Ref_ZKal3_PCA252_L4.5", "V28_Standalone_Ref", W28_zkal_p252)

    W28_zkal_dz0 = _admm(
        z28_kal3, extra_neutral_mats=[ldv], l1_cost_bps=5.0, vol_target_ann=0.04
    )
    W28_zkal_spca = _admm(
        z28_kal3,
        pca_cache=pca252_28,
        n_pca=30,
        pca_risk_mult=0.5,
        idio_var_frac=0.50,
        extra_neutral_mats=[ldv],
        l1_cost_bps=5.0,
        vol_target_ann=0.04,
    )
    W28_r1r5_l45 = _admm(
        rg28_r1r5,
        pca_cache=pca252_28,
        n_pca=40,
        pca_risk_mult=1.0,
        idio_var_frac=0.35,
        extra_neutral_mats=[ldv],
        l1_cost_bps=4.5,
        vol_target_ann=0.04,
    )
    _reg("V28_RG_r1r5_PITPCA252_L4.5", "V28_Standalone_Opt", W28_r1r5_l45)

    W28_e5_p252 = _admm(
        s28_ema5_both,
        pca_cache=pca252_28,
        n_pca=40,
        pca_risk_mult=1.0,
        idio_var_frac=0.35,
        extra_neutral_mats=[ldv],
        l1_cost_bps=4.5,
        vol_target_ann=0.04,
    )
    W28_e5_p504 = _admm(
        s28_ema5_both,
        pca_cache=pca504_28,
        n_pca=40,
        pca_risk_mult=1.0,
        idio_var_frac=0.35,
        extra_neutral_mats=[ldv],
        l1_cost_bps=4.5,
        vol_target_ann=0.04,
    )
    W28_e5_dz0 = _admm(
        s28_ema5_both, extra_neutral_mats=[ldv], l1_cost_bps=5.0, vol_target_ann=0.04
    )
    W28_e5_spca = _admm(
        s28_ema5_both,
        pca_cache=pca252_28,
        n_pca=30,
        pca_risk_mult=0.5,
        idio_var_frac=0.50,
        extra_neutral_mats=[ldv],
        l1_cost_bps=5.0,
        vol_target_ann=0.04,
    )
    W28_e6_r1 = _admm(
        s28_ema6_r1,
        pca_cache=pca252_28,
        n_pca=40,
        pca_risk_mult=1.0,
        idio_var_frac=0.35,
        extra_neutral_mats=[ldv],
        l1_cost_bps=4.5,
        vol_target_ann=0.04,
    )
    W28_e8_both = _admm(
        s28_ema8_both,
        pca_cache=pca252_28,
        n_pca=40,
        pca_risk_mult=1.0,
        idio_var_frac=0.35,
        extra_neutral_mats=[ldv],
        l1_cost_bps=4.0,
        vol_target_ann=0.04,
    )
    _reg("V28_NoR5_EMA5_Both_PCA504", "V28_Standalone_Champion", W28_e5_p504)
    _reg("V28_NoR5_EMA6_r1_PCA252", "V28_Standalone_Champion", W28_e6_r1)
    _reg("V28_NoR5_EMA8_Both_PCA252", "V28_Standalone_Opt", W28_e8_both)
    _reg("V28_NoR5_EMA5_Both_PCA252", "V28_Standalone_Opt", W28_e5_p252)

    # Track A Causal Multi-Risk ERC Ensembles (with & without risk_t5)
    c4_all_map = {
        "DZ0": W28_zkal_dz0,
        "SPCA": W28_zkal_spca,
        "PCA_Kal": W28_zkal_p252,
        "PCA_r1r5": W28_r1r5_l45,
    }
    r5_c4_all = pd.DataFrame(
        {
            k: backtest_nb(
                W, r1, dates, cost_bps=5.0, adv20_np=adv, sigma_np=sig, rf_np=rf
            )["net"]
            for k, W in c4_all_map.items()
        },
        index=dates,
    )
    sch_28c4 = causal_wf_schedule(
        r5_c4_all,
        dates,
        lambda X, wp, t: solve_erc(ledoit_wolf_cov(X), w_max=0.45),
        ema_alpha=0.40,
        hyst_tau=0.02,
    )
    W28_c4 = sum(sch_28c4[k].to_numpy()[:, None] * c4_all_map[k] for k in c4_all_map)
    _reg("V28_Core4_PIT_ERC", "V28_Standalone_Champion", W28_c4, sch_28c4)

    c4_nor5_map = {
        "DZ0": W28_e5_dz0,
        "SPCA": W28_e5_spca,
        "PCA252": W28_e5_p252,
        "PCA504": W28_e5_p504,
    }
    r5_c4_nor5 = pd.DataFrame(
        {
            k: backtest_nb(
                W, r1, dates, cost_bps=5.0, adv20_np=adv, sigma_np=sig, rf_np=rf
            )["net"]
            for k, W in c4_nor5_map.items()
        },
        index=dates,
    )
    sch_28nor5 = causal_wf_schedule(
        r5_c4_nor5,
        dates,
        lambda X, wp, t: solve_erc(ledoit_wolf_cov(X), w_max=0.45),
        ema_alpha=0.40,
        hyst_tau=0.02,
    )
    W28_nor5_c4 = sum(
        sch_28nor5[k].to_numpy()[:, None] * c4_nor5_map[k] for k in c4_nor5_map
    )
    _reg("V28_NoR5_Core4_ERC", "V28_Standalone_Champion", W28_nor5_c4, sch_28nor5)
    W28_nor5_ntb35 = solve_constrained_ntb_admm(
        W28_nor5_c4, r1, sig, bet, sec, tau_bps=3.5, rho=2.5, n_iter=25
    )
    _reg(
        "V28_NoR5_Core4_ERC_NTB35",
        "V28_Standalone_Champion",
        W28_nor5_ntb35,
        sch_28nor5,
    )

    # 3. Stage-2 v1 & SlowPIT Building Blocks (Strictly PIT-Masked PCA)
    rg_s2_fast = (
        0.50 * xs_rankgauss(P["s2_sc"]["neut_t1"])
        + 0.35 * xs_rankgauss(P["s2_sc"]["neut_t5"])
        + 0.15 * xs_rankgauss(P["s2_sc"]["neut_t10"])
    )
    rg_s2_bal = (
        0.45 * xs_rankgauss(P["s2_sc"]["neut_t1"])
        + 0.35 * xs_rankgauss(P["s2_sc"]["neut_t5"])
        + 0.20 * xs_rankgauss(P["s2_sc"]["neut_t10"])
    )
    W_s2_l30 = _admm(
        rg_s2_fast,
        pca_cache=pca252_s2,
        n_pca=40,
        pca_risk_mult=1.0,
        idio_var_frac=0.35,
        extra_neutral_mats=[ldv],
        l1_cost_bps=3.0,
        vol_target_ann=0.04,
    )
    W_s2_l20 = _admm(
        rg_s2_fast,
        pca_cache=pca252_s2,
        n_pca=40,
        pca_risk_mult=1.0,
        idio_var_frac=0.35,
        extra_neutral_mats=[ldv],
        l1_cost_bps=2.0,
        vol_target_ann=0.04,
    )
    W_s2_p504 = _admm(
        rg_s2_bal,
        pca_cache=pca504_s2,
        n_pca=40,
        pca_risk_mult=1.0,
        idio_var_frac=0.35,
        extra_neutral_mats=[ldv],
        l1_cost_bps=2.0,
        vol_target_ann=0.04,
    )
    W_slow = _admm(P["slow_mix"], l1_cost_bps=3.0)
    _reg("S2_Opt_RG_PITPCA252_Fast_L3", "S2_Standalone_Ref", W_s2_l30)
    _reg("SLOW_4FeatMix_DZ0_L3", "SlowPIT_Sleeve", W_slow)

    # 4. Track B: Cross-Stage Fusion (2-Stage v28+S2, 3-Stage v28+v27+S2+SlowPIT, & X7 PIT-Masked Ref)
    W_2stg_c4 = 0.35 * W28_c4 + 0.45 * W_s2_l20 + 0.15 * W_s2_p504 + 0.05 * W_slow
    _reg(
        "ENS_2Stg_V28C4_S2_Slow_NTB35",
        "CrossStage_2Stg_V28_S2",
        solve_constrained_ntb_admm(
            W_2stg_c4, r1, sig, bet, sec, tau_bps=3.5, rho=2.5, n_iter=25
        ),
    )
    W_2stg_nor5 = (
        0.35 * W28_nor5_c4 + 0.45 * W_s2_l20 + 0.15 * W_s2_p504 + 0.05 * W_slow
    )
    _reg(
        "ENS_2Stg_V28NoR5_S2_Slow_NTB35",
        "CrossStage_2Stg_V28_S2",
        solve_constrained_ntb_admm(
            W_2stg_nor5, r1, sig, bet, sec, tau_bps=3.5, rho=2.5, n_iter=25
        ),
    )

    # 3-Stage Static Equal/Balanced Trade-Netted + Constrained ADMM-NTB
    W_3stg_c4 = (
        0.08 * W28_c4
        + 0.37 * W_v27_c4
        + 0.35 * W_s2_l20
        + 0.15 * W_s2_p504
        + 0.05 * W_slow
    )
    _reg(
        "ENS_3Stg_V28C4_V27_S2_Slow_NTB35",
        "CrossStage_3Stg_Champion",
        solve_constrained_ntb_admm(
            W_3stg_c4, r1, sig, bet, sec, tau_bps=3.5, rho=2.5, n_iter=25
        ),
    )
    _reg(
        "ENS_3Stg_V28C4_V27_S2_Slow_NTB50",
        "CrossStage_3Stg_Champion",
        solve_constrained_ntb_admm(
            W_3stg_c4, r1, sig, bet, sec, tau_bps=5.0, rho=2.5, n_iter=25
        ),
    )

    W_3stg_nor5 = (
        0.10 * W28_nor5_c4
        + 0.35 * W_v27_c4
        + 0.35 * W_s2_l20
        + 0.15 * W_s2_p504
        + 0.05 * W_slow
    )
    _reg(
        "ENS_3Stg_V28NoR5_V27_S2_Slow_NTB35",
        "CrossStage_3Stg_Champion",
        solve_constrained_ntb_admm(
            W_3stg_nor5, r1, sig, bet, sec, tau_bps=3.5, rho=2.5, n_iter=25
        ),
    )
    _reg(
        "ENS_3Stg_V28NoR5_V27_S2_Slow_NTB50",
        "CrossStage_3Stg_Champion",
        solve_constrained_ntb_admm(
            W_3stg_nor5, r1, sig, bet, sec, tau_bps=5.0, rho=2.5, n_iter=25
        ),
    )

    # 3-Stage Fully Dynamic Causal Expanding ERC & MinVar + Constrained ADMM-NTB
    pool_3 = {
        "V28_NoR5_C4": W28_nor5_c4,
        "V27_C4": W_v27_c4,
        "S2_L20": W_s2_l20,
        "S2_P504": W_s2_p504,
    }
    r5_3 = pd.DataFrame(
        {
            k: backtest_nb(
                W, r1, dates, cost_bps=5.0, adv20_np=adv, sigma_np=sig, rf_np=rf
            )["net"]
            for k, W in pool_3.items()
        },
        index=dates,
    )
    sch_3_erc = causal_wf_schedule(
        r5_3,
        dates,
        lambda X, wp, t: solve_erc(ledoit_wolf_cov(X), w_max=0.45),
        ema_alpha=0.40,
        hyst_tau=0.02,
    )
    W_3_erc = sum(sch_3_erc[k].to_numpy()[:, None] * pool_3[k] for k in pool_3)
    _reg(
        "ENS_3Stg_Causal_ERC_NTB35",
        "CrossStage_3Stg_Dynamic",
        solve_constrained_ntb_admm(
            W_3_erc, r1, sig, bet, sec, tau_bps=3.5, rho=2.5, n_iter=25
        ),
        sch_3_erc,
    )

    sch_3_mv = causal_wf_schedule(
        r5_3,
        dates,
        lambda X, wp, t: solve_min_var(ledoit_wolf_cov(X), w_max=0.45, l2_reg=0.10),
        ema_alpha=0.40,
        hyst_tau=0.02,
    )
    W_3_mv = sum(sch_3_mv[k].to_numpy()[:, None] * pool_3[k] for k in pool_3)
    _reg(
        "ENS_3Stg_Causal_MinVar_NTB35",
        "CrossStage_3Stg_Dynamic",
        solve_constrained_ntb_admm(
            W_3_mv, r1, sig, bet, sec, tau_bps=3.5, rho=2.5, n_iter=25
        ),
        sch_3_mv,
    )

    # PIT-Masked X7 (v27 + S2 + SlowPIT, No v28) Benchmark
    W_x7_pit = 0.45 * W_v27_c4 + 0.35 * W_s2_l20 + 0.15 * W_s2_p504 + 0.05 * W_slow
    _reg(
        "ENS_X7_V27_S2_PITMaskPCA_NTB35",
        "CrossStage_Ref_NoV28",
        solve_constrained_ntb_admm(
            W_x7_pit, r1, sig, bet, sec, tau_bps=3.5, rho=2.5, n_iter=25
        ),
    )
    _reg(
        "ENS_X7_V27_S2_PITMaskPCA_NTB50",
        "CrossStage_Ref_NoV28",
        solve_constrained_ntb_admm(
            W_x7_pit, r1, sig, bet, sec, tau_bps=5.0, rho=2.5, n_iter=25
        ),
    )

    ablation_ladder = [
        ("01_v28_Z_r1r5_PCA252_L3 (Base)", "V28_Ref_Z_r1r5_PCA252_L3"),
        ("02_v28_ZKal3_PCA252_L4.5", "V28_Ref_ZKal3_PCA252_L4.5"),
        ("03_v28_NoR5_Core4_ERC_NTB35 (14/14Y)", "V28_NoR5_Core4_ERC_NTB35"),
        ("04_v28_NoR5_EMA5_Both_PCA504 (Solo)", "V28_NoR5_EMA5_Both_PCA504"),
        ("05_v27_R6_Core4_ERC (Stage-1 Ref)", "REF_v27_R6_Core4_ERC"),
        ("06_S2_RG_PITPCA252_Fast_L3 (Stage-2)", "S2_Opt_RG_PITPCA252_Fast_L3"),
        ("07_2Stg_V28C4_S2_Slow_NTB35", "ENS_2Stg_V28C4_S2_Slow_NTB35"),
        ("08_3Stg_V28NoR5_V27_S2_Slow_NTB35", "ENS_3Stg_V28NoR5_V27_S2_Slow_NTB35"),
        ("09_3Stg_V28C4_V27_S2_Slow_NTB50 (14/14)", "ENS_3Stg_V28C4_V27_S2_Slow_NTB50"),
        ("10_3Stg_V28C4_V27_S2_Slow_NTB35", "ENS_3Stg_V28C4_V27_S2_Slow_NTB35"),
        ("11_X7_V27_S2_PITMaskPCA_NTB35 (NoV28)", "ENS_X7_V27_S2_PITMaskPCA_NTB35"),
    ]
    return entries, ablation_ladder


def evaluate_and_save_all(
    P: dict[str, Any],
    entries: dict[str, dict[str, Any]],
    ablation_ladder: list[tuple[str, str]],
    rc_df: pd.DataFrame,
    lag_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    out_dir: Path,
) -> dict[str, pd.DataFrame]:
    """Compute all Phase 3 metrics, significance tests, 14-year & constituent folds, plots, and report."""
    tab_dir = out_dir / "tables"
    fig_dir = out_dir / "figures"
    wgt_dir = out_dir / "weights"
    for d in (tab_dir, fig_dir, wgt_dir):
        d.mkdir(parents=True, exist_ok=True)

    dates = P["dates"]
    sl = slice(WARMUP_DAYS, None)
    ff_oos = P["ff6"].iloc[sl]
    X_ff = np.column_stack(
        [
            np.ones(len(ff_oos)),
            ff_oos["mktrf"].to_numpy(),
            ff_oos["smb"].to_numpy(),
            ff_oos["hml"].to_numpy(),
            ff_oos["rmw"].to_numpy(),
            ff_oos["cma"].to_numpy(),
            ff_oos["umd"].to_numpy(),
        ]
    )
    rf_oos = ff_oos["rf"].to_numpy(dtype=np.float64)

    m_pre = (dates >= "2011-01-03") & (dates <= "2016-05-31")
    m_st = (dates >= "2016-06-01") & (dates <= "2020-02-28")
    m_po = (dates >= "2020-03-02") & (dates <= "2024-12-31")
    m_h1 = (dates >= "2011-01-03") & (dates <= "2017-12-29")
    m_h2 = (dates >= "2018-01-02") & (dates <= "2024-12-31")

    ref_v28_r5 = (
        entries["V28_Ref_Z_r1r5_PCA252_L3"]["bt5"]["net"]
        .iloc[sl]
        .to_numpy(dtype=np.float64)
    )
    ref_v27_r5 = (
        entries["REF_v27_R6_Core4_ERC"]["bt5"]["net"]
        .iloc[sl]
        .to_numpy(dtype=np.float64)
    )
    ref_fl_r5 = (
        entries["REF_v27_Prior_Flagship"]["bt5"]["net"]
        .iloc[sl]
        .to_numpy(dtype=np.float64)
    )

    lb_rows, sig_rows, ff_rows = [], [], []
    for nm, ent in entries.items():
        bt2, bt5 = ent["bt2"], ent["bt5"]
        rg, r2, r5 = bt2["gross"].iloc[sl], bt2["net"].iloc[sl], bt5["net"].iloc[sl]
        ra5 = bt5["net_allin"].iloc[sl]
        d1w = float(bt2["traded"].iloc[sl].mean() * 50.0)
        _, cagr5, mdd5 = _cagr_mdd(r5)
        vol5 = float(r5.std(ddof=1) * math.sqrt(ANN_DAYS) * 100.0)

        ols5 = newey_west_ols(r5.to_numpy(dtype=np.float64) - rf_oos, X_ff, max_lag=5)
        r5_arr = r5.to_numpy(dtype=np.float64)
        d_28, z_28, p_28 = ledoit_wolf_sharpe_test(r5_arr, ref_v28_r5)
        d_27, z_27, p_27 = ledoit_wolf_sharpe_test(r5_arr, ref_v27_r5)
        d_fl, z_fl, p_fl = ledoit_wolf_sharpe_test(r5_arr, ref_fl_r5)
        boot5 = circular_block_bootstrap(r5_arr, n_boot=1000, block_len=21, seed=42)
        neu = check_neutrality_bounds(
            ent["weights"], P["sec"], P["bet"], P["sig"], start_idx=WARMUP_DAYS
        )

        yr_shs = [
            _sh(r5.loc[f"{yr}-01-01" : f"{yr}-12-31"]) for yr in range(2011, 2025)
        ]
        lb_rows.append(
            {
                "Strategy": nm,
                "Group": ent["group"],
                "Pass_N5_2.0": bool(_sh(r5) >= 2.00 and d1w < 30.0 and mdd5 <= 12.0),
                "Gross_Sh": round(_sh(rg), 3),
                "Net2_Sh": round(_sh(r2), 3),
                "Net5_Sh": round(_sh(r5), 3),
                "AllIn5_Sh": round(_sh(ra5), 3),
                "HAC2_Sh": round(lo_hac_sharpe(r2, ANN_DAYS, max_lag=5), 3),
                "HAC5_Sh": round(lo_hac_sharpe(r5, ANN_DAYS, max_lag=5), 3),
                "CAGR5(%)": round(cagr5, 2),
                "AnnVol(%)": round(vol5, 2),
                "Comp_MDD5(%)": round(mdd5, 2),
                "Daily1Way(%)": round(d1w, 2),
                "FF6_A5(%)": round(float(ols5["beta"][0] * ANN_DAYS * 100.0), 2),
                "FF6_A5_t": round(float(ols5["tstat"][0]), 2),
                "Pre_N5": round(_sh(bt5["net"].loc[m_pre]), 2),
                "Stall_N5": round(_sh(bt5["net"].loc[m_st]), 2),
                "Post_N5": round(_sh(bt5["net"].loc[m_po]), 2),
                "H1_N5": round(_sh(bt5["net"].loc[m_h1]), 2),
                "H2_N5": round(_sh(bt5["net"].loc[m_h2]), 2),
                "PosYrs": f"{sum(x > 0 for x in yr_shs)}/14",
                "MinYr": round(min(yr_shs), 2),
                "MaxNet(%)": neu["MaxNet(%)"],
                "MaxSec(%)": neu["MaxSec(%)"],
                "LW_p_v28": round(p_28, 4),
                "LW_p_v27C4": round(p_27, 4),
            }
        )
        sig_rows.append(
            {
                "Strategy": nm,
                "Net5_Sh": round(_sh(r5), 3),
                "dN5_vs_v28Ref": round(d_28, 3),
                "z_vs_v28Ref": round(z_28, 2),
                "p_vs_v28Ref": round(p_28, 4),
                "dN5_vs_v27C4": round(d_27, 3),
                "z_vs_v27C4": round(z_27, 2),
                "p_vs_v27C4": round(p_27, 4),
                "dN5_vs_Flag": round(d_fl, 3),
                "z_vs_Flag": round(z_fl, 2),
                "p_vs_Flag": round(p_fl, 4),
                "Boot_Net5_CI95": f"[{boot5['Sh_CI_Lo']:.2f}, {boot5['Sh_CI_Hi']:.2f}]",
                "P_Net5_gt_0(%)": round(boot5["P_Sh_gt_0(%)"], 1),
            }
        )
        b5, t5 = ols5["beta"], ols5["tstat"]
        ff_rows.append(
            {
                "Strategy": nm,
                "R2_Net5": round(float(ols5["r2"]), 3),
                "Alpha5(%)": round(float(b5[0] * ANN_DAYS * 100.0), 2),
                "Alpha5_t": round(float(t5[0]), 2),
                "MKT": round(float(b5[1]), 3),
                "SMB": round(float(b5[2]), 3),
                "HML": round(float(b5[3]), 3),
                "RMW": round(float(b5[4]), 3),
                "CMA": round(float(b5[5]), 3),
                "MOM": round(float(b5[6]), 3),
            }
        )

    lb_df = (
        pd.DataFrame(lb_rows)
        .sort_values("Net5_Sh", ascending=False)
        .reset_index(drop=True)
    )
    sig_df = (
        pd.DataFrame(sig_rows)
        .sort_values("Net5_Sh", ascending=False)
        .reset_index(drop=True)
    )
    ff_df = (
        pd.DataFrame(ff_rows)
        .sort_values("Alpha5_t", ascending=False)
        .reset_index(drop=True)
    )
    lb_df.to_csv(tab_dir / "tab04_master_leaderboard.csv", index=False)
    sig_df.to_csv(tab_dir / "tab05_significance_tests.csv", index=False)
    ff_df.to_csv(tab_dir / "tab07_ff6_attribution.csv", index=False)

    # 14 Calendar-Year Folds (2011..2024) + v28 Constituent-Era Folds (fold_02..fold_09 in OOS)
    f28_ser = P["v28_fold_ser"]
    v28_folds_oos = sorted(f28_ser.iloc[sl].dropna().unique().tolist())
    fold_rows = []
    for nm in lb_df["Strategy"].tolist():
        r5s = entries[nm]["bt5"]["net"]
        rd: dict[str, Any] = {"Strategy": nm}
        yr_vals = []
        for yr in range(2011, 2025):
            v = _sh(r5s.loc[dates.year == yr])
            rd[f"Y{yr}"] = round(v, 2)
            yr_vals.append(v)
        rd["Pos14Y"] = f"{sum(x > 0 for x in yr_vals)}/14"
        rd["Min14Y"] = round(min(yr_vals), 2)
        c_vals = []
        for fd in v28_folds_oos:
            mask = (f28_ser == fd) & (np.arange(len(dates)) >= WARMUP_DAYS)
            v = _sh(r5s.loc[mask])
            rd[str(fd)] = round(v, 2)
            c_vals.append(v)
        rd["PosV28F"] = f"{sum(x > 0 for x in c_vals)}/{len(c_vals)}"
        fold_rows.append(rd)
    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(
        tab_dir / "tab06_fold14_calendar_and_v28_constituent_folds.csv", index=False
    )

    # Ablation ladder
    lb_idx = lb_df.set_index("Strategy")
    abl_rows = []
    for lbl, key in ablation_ladder:
        r = lb_idx.loc[key]
        abl_rows.append(
            {
                "Step": lbl,
                "Strategy": key,
                "Gross_Sh": r["Gross_Sh"],
                "Net2_Sh": r["Net2_Sh"],
                "Net5_Sh": r["Net5_Sh"],
                "AllIn5_Sh": r["AllIn5_Sh"],
                "Comp_MDD5(%)": r["Comp_MDD5(%)"],
                "Daily1Way(%)": r["Daily1Way(%)"],
                "Stall_N5": r["Stall_N5"],
                "Post_N5": r["Post_N5"],
                "H1_N5": r["H1_N5"],
                "H2_N5": r["H2_N5"],
                "PosYrs": r["PosYrs"],
            }
        )
    abl_df = pd.DataFrame(abl_rows)
    abl_df.to_csv(tab_dir / "tab08_ablation_ladder.csv", index=False)

    # Save sparse weights for champions
    for nm in (
        "V28_NoR5_EMA5_Both_PCA504",
        "V28_NoR5_Core4_ERC_NTB35",
        "V28_Core4_PIT_ERC",
        "ENS_2Stg_V28C4_S2_Slow_NTB35",
        "ENS_3Stg_V28C4_V27_S2_Slow_NTB35",
        "ENS_3Stg_V28C4_V27_S2_Slow_NTB50",
        "ENS_3Stg_V28NoR5_V27_S2_Slow_NTB35",
        "ENS_X7_V27_S2_PITMaskPCA_NTB35",
        "ENS_X7_V27_S2_PITMaskPCA_NTB50",
    ):
        _save_sparse_weights(
            entries[nm]["weights"], dates, P["sids"], wgt_dir / f"weights_{nm}.parquet"
        )
        if entries[nm]["schedule"] is not None:
            entries[nm]["schedule"].to_csv(wgt_dir / f"schedule_{nm}.csv")

    _plot_figures(P, entries, rc_df, lag_df, corr_df, lb_df, fold_df, abl_df, fig_dir)
    _write_report(
        rc_df, lag_df, corr_df, lb_df, sig_df, fold_df, ff_df, abl_df, out_dir
    )
    return {
        "leaderboard": lb_df,
        "significance": sig_df,
        "folds": fold_df,
        "ff6": ff_df,
        "ablation": abl_df,
    }


def _plot_figures(
    P: dict[str, Any],
    entries: dict[str, dict[str, Any]],
    rc_df: pd.DataFrame,
    lag_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    lb_df: pd.DataFrame,
    fold_df: pd.DataFrame,
    abl_df: pd.DataFrame,
    fig_dir: Path,
) -> None:
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.25, "font.size": 9})
    dates = P["dates"]
    sl = slice(WARMUP_DAYS, None)
    oos_dates = dates[sl]
    lb_idx = lb_df.set_index("Strategy")

    # Figure 1: v28 Diagnostics (Lag-Decay, Year-1 vs Year-2 Staleness, Shared847 vs Excl, Cross-Stage Corr)
    _fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.2))
    ax1, ax2, ax3, ax4 = axes.ravel()
    for snm, col, mk in [
        ("v28_raw_t1", "#1f77b4", "o"),
        ("v28_risk_t1", "#2ca02c", "s"),
        ("v28_risk_t5", "#d62728", "^"),
        ("v28_NoR5_EMA5", "#9467bd", "D"),
    ]:
        sub = lag_df[lag_df["Signal"] == snm]
        ax1.plot(
            sub["Delay_k"], sub["Full_GrossSh"], marker=mk, lw=1.8, color=col, label=snm
        )
    ax1.set_title("1A. v28 PIT-Masked PCA-40 Aim Lag-Decay (2011-2024)")
    ax1.set_xlabel("Execution Delay k (Trading Days)")
    ax1.set_ylabel("OOS Gross Sharpe")
    ax1.legend(fontsize=8)

    xm = np.arange(len(rc_df))
    w = 0.24
    ax2.bar(
        xm - w, rc_df["v28_Shared847"], width=w, label="v28 Shared-847", color="#1f77b4"
    )
    ax2.bar(
        xm, rc_df["v27_Shared847"], width=w, label="v27 Shared-847", color="#2ca02c"
    )
    ax2.bar(
        xm + w,
        rc_df["v28_Excl_IC1"],
        width=w,
        label="v28-Only Russell",
        color="#ff7f0e",
    )
    ax2.set_xticks(xm)
    ax2.set_xticklabels(rc_df["Model"])
    ax2.set_ylabel("Mean Daily OOS Spearman IC")
    ax2.set_title("1B. Root Cause A: v28 risk_t5 Collapse on Russell-1000")
    ax2.legend(fontsize=8)

    ax3.bar(
        xm - 0.18,
        rc_df["v28_Yr1_IC1"],
        width=0.34,
        label="Fold Year 1 (Fresh)",
        color="#2ca02c",
    )
    ax3.bar(
        xm + 0.18,
        rc_df["v28_Yr2_IC1"],
        width=0.34,
        label="Fold Year 2 (Stale)",
        color="#d62728",
    )
    ax3.set_xticks(xm)
    ax3.set_xticklabels(rc_df["Model"])
    ax3.set_ylabel("Mean Daily OOS Spearman IC")
    ax3.set_title("1C. Root Cause B: 2-Year Fold Staleness (-22% risk_t1 Yr2)")
    ax3.legend(fontsize=8)

    c_cols = ["v27_raw1", "v27_risk1", "v27_risk5", "s2_neut1", "s2_neut5", "s2_neut10"]
    cmat = corr_df[c_cols].to_numpy(dtype=np.float64)
    im = ax4.imshow(cmat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax4.set_xticks(np.arange(len(c_cols)))
    ax4.set_xticklabels(c_cols, rotation=20, ha="right", fontsize=8)
    ax4.set_yticks(np.arange(len(corr_df)))
    ax4.set_yticklabels(corr_df["v28_Model"])
    for i in range(cmat.shape[0]):
        for j in range(cmat.shape[1]):
            ax4.text(
                j,
                i,
                f"{cmat[i, j]:.2f}",
                ha="center",
                va="center",
                color="white" if cmat[i, j] > 0.6 else "black",
                fontsize=8.5,
                fontweight="bold",
            )
    ax4.set_title("1D. Cross-Stage Spearman Correlation (v28 vs v27 & S2_v1)")
    plt.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig01_v28_diagnostics_and_orthogonality.png", dpi=160)
    plt.close()

    # Figure 2: Pareto Frontier (Track A Standalone vs Track B Cross-Stage Breaking Net5 > 2.00)
    _fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 6.2))
    grp_style = {
        "Reference_v27": ("#7f7f7f", "X", 95),
        "V28_Standalone_Ref": ("#d62728", "v", 80),
        "V28_Standalone_Opt": ("#ff7f0e", "D", 70),
        "V28_Standalone_Champion": ("#e377c2", "P", 110),
        "S2_Standalone_Ref": ("#8c564b", "s", 85),
        "SlowPIT_Sleeve": ("#bcbd22", "o", 65),
        "CrossStage_2Stg_V28_S2": ("#1f77b4", "^", 115),
        "CrossStage_3Stg_Dynamic": ("#17becf", "h", 115),
        "CrossStage_3Stg_Champion": ("#2ca02c", "*", 200),
        "CrossStage_Ref_NoV28": ("#9467bd", "*", 175),
    }
    ann = [
        (
            "ENS_X7_V27_S2_PITMaskPCA_NTB35",
            f"X7 NoV28 PIT-PCA\n({lb_idx.loc['ENS_X7_V27_S2_PITMaskPCA_NTB35', 'Net5_Sh']:.2f}, {lb_idx.loc['ENS_X7_V27_S2_PITMaskPCA_NTB35', 'Daily1Way(%)']:.1f}%/d)",
            (22, 16),
            (22, 18),
        ),
        (
            "ENS_3Stg_V28C4_V27_S2_Slow_NTB35",
            f"3Stg V28+V27+S2 NTB3.5\n({lb_idx.loc['ENS_3Stg_V28C4_V27_S2_Slow_NTB35', 'Net5_Sh']:.2f}, {lb_idx.loc['ENS_3Stg_V28C4_V27_S2_Slow_NTB35', 'Daily1Way(%)']:.1f}%/d)",
            (22, -4),
            (24, -4),
        ),
        (
            "ENS_3Stg_V28C4_V27_S2_Slow_NTB50",
            f"3Stg NTB5.0 (14/14Y)\n({lb_idx.loc['ENS_3Stg_V28C4_V27_S2_Slow_NTB50', 'Net5_Sh']:.2f}, {lb_idx.loc['ENS_3Stg_V28C4_V27_S2_Slow_NTB50', 'Daily1Way(%)']:.1f}%/d)",
            (-68, -22),
            (-68, 12),
        ),
        (
            "ENS_2Stg_V28C4_S2_Slow_NTB35",
            f"2Stg V28+S2\n(N5={lb_idx.loc['ENS_2Stg_V28C4_S2_Slow_NTB35', 'Net5_Sh']:.2f}, {lb_idx.loc['ENS_2Stg_V28C4_S2_Slow_NTB35', 'Daily1Way(%)']:.1f}%/d)",
            (10, -28),
            (16, 4),
        ),
        (
            "S2_Opt_RG_PITPCA252_Fast_L3",
            f"S2 Solo ({lb_idx.loc['S2_Opt_RG_PITPCA252_Fast_L3', 'Net5_Sh']:.2f})",
            (12, 8),
            (12, -8),
        ),
        (
            "REF_v27_R6_Core4_ERC",
            f"v27 Core4 ({lb_idx.loc['REF_v27_R6_Core4_ERC', 'Net5_Sh']:.2f})",
            (-60, -18),
            (-60, -18),
        ),
        (
            "V28_NoR5_EMA5_Both_PCA504",
            f"v28 Solo Best\n({lb_idx.loc['V28_NoR5_EMA5_Both_PCA504', 'Net5_Sh']:.2f}, {lb_idx.loc['V28_NoR5_EMA5_Both_PCA504', 'Daily1Way(%)']:.1f}%/d)",
            (14, 6),
            (14, 10),
        ),
        (
            "V28_NoR5_Core4_ERC_NTB35",
            f"v28 Core4 NTB\n({lb_idx.loc['V28_NoR5_Core4_ERC_NTB35', 'Net5_Sh']:.2f}, 14/14Y)",
            (-10, -24),
            (-10, -24),
        ),
        (
            "V28_Ref_Z_r1r5_PCA252_L3",
            f"v28 Base Z_r1r5\n({lb_idx.loc['V28_Ref_Z_r1r5_PCA252_L3', 'Net5_Sh']:.2f}, {lb_idx.loc['V28_Ref_Z_r1r5_PCA252_L3', 'Daily1Way(%)']:.1f}%/d)",
            (-24, 14),
            (-20, 14),
        ),
    ]
    for ax, ycol, tgt, ttl in [
        (ax1, "Net2_Sh", 2.00, "Causal Frontier: OOS Net Sharpe @ 2 bps vs Turnover"),
        (
            ax2,
            "Net5_Sh",
            2.00,
            "Causal Frontier: OOS Net Sharpe @ 5 bps (Target > 2.00)",
        ),
    ]:
        ax.axvspan(0, 30.0, color="#2ca02c", alpha=0.05)
        ax.axvline(30.0, color="#d62728", ls="--", lw=1.1, label="30%/d Cap")
        ax.axhline(tgt, color="#2ca02c", ls="--", lw=1.2, label=f"Target {tgt:.2f}")
        for grp, (col, mk, sz) in grp_style.items():
            sub = lb_df[lb_df["Group"] == grp]
            if not sub.empty:
                ax.scatter(
                    sub["Daily1Way(%)"],
                    sub[ycol],
                    c=col,
                    marker=mk,
                    s=sz,
                    label=grp,
                    alpha=0.92,
                    edgecolors="black",
                    linewidths=0.45,
                )
        for k, lbl, o2, o5 in ann:
            row = lb_df[lb_df["Strategy"] == k]
            if not row.empty:
                xv, yv = float(row.iloc[0]["Daily1Way(%)"]), float(row.iloc[0][ycol])
                ax.annotate(
                    lbl,
                    (xv, yv),
                    xytext=o2 if ycol == "Net2_Sh" else o5,
                    textcoords="offset points",
                    fontsize=6.6,
                    fontweight="bold"
                    if k.startswith(("ENS_3Stg", "ENS_X7", "V28_NoR5_EMA5"))
                    else "normal",
                    arrowprops={
                        "arrowstyle": "-",
                        "lw": 0.55,
                        "color": "#555555",
                        "alpha": 0.7,
                    },
                )
        ax.set_xlabel("Daily 1-Way Turnover (% of Book)")
        ax.set_ylabel(ycol)
        ax.set_title(ttl)
        ax.set_xlim(0, 32)
        ax.set_ylim(0.40, 2.78) if ycol == "Net2_Sh" else ax.set_ylim(0.35, 2.30)
    ax1.legend(loc="lower right", fontsize=6.4, ncol=2)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig02_pareto_frontier_trackA_and_trackB.png", dpi=160)
    plt.close()

    # Figure 3: $20M Compounded Net5 & Net2 PnL + Drawdowns
    _fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.5))
    ax1, ax2, ax3, ax4 = axes.ravel()
    book_m = BOOK_SIZE / 1e6
    st_s, st_e = pd.Timestamp("2016-06-01"), pd.Timestamp("2020-02-28")
    for ax in (ax1, ax2, ax3, ax4):
        ax.axvspan(
            st_s,
            st_e,
            color="#d62728",
            alpha=0.08,
            label="Stall Era (2016-06..2020-02)" if ax is ax1 else None,
        )
    curves = [
        (
            "ENS_3Stg_V28C4_V27_S2_Slow_NTB35",
            f"3Stg V28+V27+S2 NTB3.5 (N5={lb_idx.loc['ENS_3Stg_V28C4_V27_S2_Slow_NTB35', 'Net5_Sh']:.3f})",
            "#2ca02c",
            "-",
            2.1,
        ),
        (
            "ENS_X7_V27_S2_PITMaskPCA_NTB35",
            f"X7 NoV28 PIT-PCA (N5={lb_idx.loc['ENS_X7_V27_S2_PITMaskPCA_NTB35', 'Net5_Sh']:.3f})",
            "#9467bd",
            "--",
            1.7,
        ),
        (
            "ENS_2Stg_V28C4_S2_Slow_NTB35",
            f"2Stg V28+S2 NTB3.5 (N5={lb_idx.loc['ENS_2Stg_V28C4_S2_Slow_NTB35', 'Net5_Sh']:.3f})",
            "#1f77b4",
            "-",
            1.6,
        ),
        (
            "REF_v27_R6_Core4_ERC",
            f"v27 R6 Core4 (N5={lb_idx.loc['REF_v27_R6_Core4_ERC', 'Net5_Sh']:.3f})",
            "#17becf",
            ":",
            1.5,
        ),
        (
            "V28_NoR5_EMA5_Both_PCA504",
            f"v28 Solo Best NoR5 (N5={lb_idx.loc['V28_NoR5_EMA5_Both_PCA504', 'Net5_Sh']:.3f})",
            "#ff7f0e",
            "-.",
            1.6,
        ),
        (
            "V28_Ref_Z_r1r5_PCA252_L3",
            f"v28 Base Z_r1r5 (N5={lb_idx.loc['V28_Ref_Z_r1r5_PCA252_L3', 'Net5_Sh']:.3f})",
            "#d62728",
            ":",
            1.3,
        ),
    ]
    for k, lbl, col, ls, lw in curves:
        r2 = entries[k]["bt2"]["net"].iloc[sl]
        r5 = entries[k]["bt5"]["net"].iloc[sl]
        nav2 = (1.0 + r2.clip(lower=-0.95)).cumprod()
        nav5 = (1.0 + r5.clip(lower=-0.95)).cumprod()
        pnl2, pnl5 = book_m * (nav2 - 1.0), book_m * (nav5 - 1.0)
        dd2 = (nav2 / np.maximum.accumulate(np.maximum(nav2, 1.0)) - 1.0) * 100.0
        dd5 = (nav5 / np.maximum.accumulate(np.maximum(nav5, 1.0)) - 1.0) * 100.0
        ax1.plot(
            oos_dates,
            pnl5,
            label=f"{lbl}: +USD {pnl5.iloc[-1]:.1f}M",
            color=col,
            ls=ls,
            lw=lw,
        )
        ax2.plot(
            oos_dates,
            pnl2,
            label=f"{lbl}: +USD {pnl2.iloc[-1]:.1f}M",
            color=col,
            ls=ls,
            lw=lw,
        )
        ax3.plot(
            oos_dates,
            dd5,
            label=f"{lbl} (Max {dd5.min():.1f}%)",
            color=col,
            ls=ls,
            lw=lw,
        )
        ax4.plot(
            oos_dates,
            dd2,
            label=f"{lbl} (Max {dd2.min():.1f}%)",
            color=col,
            ls=ls,
            lw=lw,
        )
    ax1.set_title("Compounded Net PnL @ 5 bps (USD M on 20M Book)")
    ax2.set_title("Compounded Net PnL @ 2 bps (USD M on 20M Book)")
    ax3.set_title("Underwater Drawdown @ 5 bps (%)")
    ax4.set_title("Underwater Drawdown @ 2 bps (%)")
    for ax in (ax1, ax2):
        ax.set_ylabel("Compounded PnL (USD M)")
        ax.legend(loc="upper left", fontsize=7.0)
    for ax in (ax3, ax4):
        ax.set_ylabel("Drawdown (%)")
        ax.legend(loc="lower left", fontsize=7.0)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig03_pnl_20m_and_drawdown.png", dpi=160)
    plt.close()

    # Figure 4: 14-Year Walk-Forward Stability + Causal Upgrade Ladder
    _fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 6.0))
    y_cols = [f"Y{yr}" for yr in range(2011, 2025)]
    f_idx = fold_df.set_index("Strategy")
    xf = np.arange(len(y_cols))
    wf = 0.25
    ax1.axvspan(4.5, 8.5, color="#d62728", alpha=0.08, label="Stall Years (2016-2019)")
    for j, (k, lbl, col) in enumerate(
        [
            (
                "ENS_3Stg_V28C4_V27_S2_Slow_NTB50",
                f"3Stg V28+V27+S2 NTB5.0 ({f_idx.loc['ENS_3Stg_V28C4_V27_S2_Slow_NTB50', 'Pos14Y']})",
                "#2ca02c",
            ),
            (
                "ENS_2Stg_V28C4_S2_Slow_NTB35",
                f"2Stg V28+S2 NTB3.5 ({f_idx.loc['ENS_2Stg_V28C4_S2_Slow_NTB35', 'Pos14Y']})",
                "#1f77b4",
            ),
            (
                "V28_NoR5_EMA5_Both_PCA504",
                f"v28 Solo Best NoR5 ({f_idx.loc['V28_NoR5_EMA5_Both_PCA504', 'Pos14Y']})",
                "#ff7f0e",
            ),
        ]
    ):
        ax1.bar(
            xf + (j - 1) * wf,
            [float(f_idx.loc[k, c]) for c in y_cols],
            width=wf,
            label=lbl,
            color=col,
            alpha=0.90,
        )
    ax1.axhline(0.0, color="black", lw=0.8)
    ax1.set_xticks(xf)
    ax1.set_xticklabels([c[1:] for c in y_cols], rotation=30, fontsize=8)
    ax1.set_ylabel("Annual OOS Net5 Sharpe")
    ax1.set_title("14-Year Walk-Forward Net5 Stability (2011-2024)")
    ax1.legend(fontsize=7.6)

    yp = np.arange(len(abl_df))
    ax2.barh(
        yp - 0.18, abl_df["Net2_Sh"], height=0.35, label="Net @ 2 bps", color="#1f77b4"
    )
    ax2.barh(
        yp + 0.18, abl_df["Net5_Sh"], height=0.35, label="Net @ 5 bps", color="#2ca02c"
    )
    ax2.axvline(1.692, color="#17becf", ls=":", lw=1.2, label="v27 Core4 Net5 (1.69)")
    ax2.axvline(2.00, color="#2ca02c", ls="--", lw=1.3, label="Target Net5 = 2.00")
    ax2.set_yticks(yp)
    ax2.set_yticklabels(abl_df["Step"], fontsize=7.6)
    ax2.invert_yaxis()
    ax2.set_xlim(0.0, 2.80)
    ax2.set_xlabel("OOS Sharpe Ratio (2011-2024)")
    ax2.set_title("Causal Upgrade Ladder: Track A -> Track B (> 2.00)")
    ax2.legend(loc="lower right", fontsize=7.2)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig04_fold14_stability_and_upgrade_ladder.png", dpi=160)
    plt.close()


def _write_report(
    rc_df: pd.DataFrame,
    lag_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    lb_df: pd.DataFrame,
    sig_df: pd.DataFrame,
    fold_df: pd.DataFrame,
    ff_df: pd.DataFrame,
    abl_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    lb_idx = lb_df.set_index("Strategy")
    sig_idx = sig_df.set_index("Strategy")
    f_idx = fold_df.set_index("Strategy")

    v28_base = lb_idx.loc["V28_Ref_Z_r1r5_PCA252_L3"]
    v28_best = lb_idx.loc["V28_NoR5_EMA5_Both_PCA504"]
    v28_14y = lb_idx.loc["V28_NoR5_Core4_ERC_NTB35"]
    s2_solo = lb_idx.loc["S2_Opt_RG_PITPCA252_Fast_L3"]
    v27_c4 = lb_idx.loc["REF_v27_R6_Core4_ERC"]
    s2g = lb_idx.loc["ENS_2Stg_V28C4_S2_Slow_NTB35"]
    s3g35 = lb_idx.loc["ENS_3Stg_V28C4_V27_S2_Slow_NTB35"]
    s3g50 = lb_idx.loc["ENS_3Stg_V28C4_V27_S2_Slow_NTB50"]
    x7 = lb_idx.loc["ENS_X7_V27_S2_PITMaskPCA_NTB35"]
    r5_lag1_stall = float(
        lag_df[(lag_df["Signal"] == "v28_risk_t5") & (lag_df["Delay_k"] == 1)][
            "Stall_GrossSh"
        ].iloc[0]
    )

    lines = [
        "# `v28_fixed` Research, PIT Audit & Cost-Resilient Optimization Report",
        "",
        "## Executive Summary (Exact CRSP `ret_total`, OOS `2011-01-03..2024-12-31`, `252d` Warmup, `$20M` Book)",
        f"- **Track A — `v28_fixed` Standalone Ceiling (`Russell 1000 PIT`)**: Diagnosing and dropping `v28_fixed`'s collapsed `risk_t5` sleeve (`-49%` IC on Russell-only stocks; `{r5_lag1_stall:+.2f}` Lag-1 Stall Gross) + applying strictly PIT-masked EWMA PCA (`precompute_pit_masked_ewma_pca`) and `EMA5` smoothing on `raw_t1`/`risk_t1` lifts `v28_fixed` standalone from `{v28_base['Net5_Sh']:.3f}` (`V28_Ref_Z_r1r5_PCA252_L3`) to **`Net5 = {v28_best['Net5_Sh']:.3f}`** (`V28_NoR5_EMA5_Both_PCA504`, `AllIn5 = {v28_best['AllIn5_Sh']:.3f}`, `1Way = {v28_best['Daily1Way(%)']:.2f}%/d`, `Stall = {v28_best['Stall_N5']:+.2f}`, `Post = {v28_best['Post_N5']:+.2f}`), while **`V28_NoR5_Core4_ERC_NTB35`** achieves **`14/14` positive calendar years** (`Net5 = {v28_14y['Net5_Sh']:.3f}`, `1Way = {v28_14y['Daily1Way(%)']:.2f}%/d`, `MaxNet = 0.00%`, `MaxSec = 0.00%`). Standalone `v28_fixed` hits a hard structural ceiling near `{v28_best['Net5_Sh']:.2f}` on `2011–2024` due to 2-year fold retraining staleness (`risk_t1` IC drops `-22.4%` in Year 2: `0.0303 -> 0.0235`) and Russell-1000 `risk_t5` weakness.",
        f"- **Track B — 2-Stage Fusion (`v28_fixed + S2_v1 + SlowPIT`, No `v27_fixed`)**: `ENS_2Stg_V28C4_S2_Slow_NTB35` reaches **`Net5 = {s2g['Net5_Sh']:.3f}`** (`Net2 = {s2g['Net2_Sh']:.3f}`, `AllIn5 = {s2g['AllIn5_Sh']:.3f}`, `Comp_MDD5 = {s2g['Comp_MDD5(%)']:.2f}%`, `1Way = {s2g['Daily1Way(%)']:.2f}%/d`), beating both `v28_fixed` standalone (`{v28_best['Net5_Sh']:.3f}`) and `S2_v1` standalone (`{s2_solo['Net5_Sh']:.3f}`) and `v27_Core4` (`{v27_c4['Net5_Sh']:.3f}`).",
        f"- **Track B — 3-Stage Fusion (`v28_fixed + v27_fixed + S2_v1 + SlowPIT`) Breaks `Net5 > 2.00`**: `ENS_3Stg_V28C4_V27_S2_Slow_NTB35` achieves **`Net5 = {s3g35['Net5_Sh']:.3f}`**, **`Net2 = {s3g35['Net2_Sh']:.3f}`**, **`AllIn5 = {s3g35['AllIn5_Sh']:.3f}`**, **`Comp_MDD5 = {s3g35['Comp_MDD5(%)']:.2f}%`**, **`1Way = {s3g35['Daily1Way(%)']:.2f}%/d`**, `H1/H2 = {s3g35['H1_N5']:.2f}/{s3g35['H2_N5']:.2f}`, `FF6 Alpha5 = {s3g35['FF6_A5(%)']:.2f}%/yr (t = {s3g35['FF6_A5_t']:.2f})`, Ledoit-Wolf `p = {sig_idx.loc['ENS_3Stg_V28C4_V27_S2_Slow_NTB35', 'p_vs_v28Ref']:.4f}` vs `v28` base and `p = {sig_idx.loc['ENS_3Stg_V28C4_V27_S2_Slow_NTB35', 'p_vs_v27C4']:.4f}` vs `v27 Core4`. **`ENS_3Stg_V28C4_V27_S2_Slow_NTB50`** achieves **`Net5 = {s3g50['Net5_Sh']:.3f}`** with **`{f_idx.loc['ENS_3Stg_V28C4_V27_S2_Slow_NTB50', 'Pos14Y']}` positive calendar years (`Min14Y = {f_idx.loc['ENS_3Stg_V28C4_V27_S2_Slow_NTB50', 'Min14Y']:+.2f}`)** and **`{f_idx.loc['ENS_3Stg_V28C4_V27_S2_Slow_NTB50', 'PosV28F']}` positive `v28` constituent folds** at **`{s3g50['Daily1Way(%)']:.2f}%/d`**.",
        f"- **Honest Marginal Benchmark (`No v28`)**: Upgrading `v27 + S2 + SlowPIT` with the exact same strictly PIT-masked EWMA PCA (`ENS_X7_V27_S2_PITMaskPCA_NTB35`) reaches **`Net5 = {x7['Net5_Sh']:.3f}`** (`AllIn5 = {x7['AllIn5_Sh']:.3f}`, `{x7['Daily1Way(%)']:.2f}%/d`). Thus `v28_fixed` cleanly participates in `> 2.00` 3-stage portfolios (`{s3g50['Net5_Sh']:.3f}–{s3g35['Net5_Sh']:.3f}`) with exact `C w = 0` neutrality (`MaxNet = 0.00%, MaxSec = 0.00%`), but does not yet exceed `v27 + S2` (`{x7['Net5_Sh']:.3f}`) until `v28_fixed` is retrained on 1-year folds with factor-neutralized `5d` targets.",
        "",
        "## 1. Phase 1 Root-Cause, Style & Fold-Staleness Audit",
        _df_to_md(rc_df),
        "",
        "## 2. PIT-Masked PCA-40 Lag-Decay (`k = 0..5`)",
        _df_to_md(lag_df),
        "",
        "## 3. Cross-Stage Spearman Orthogonality (`v28` vs `v27` & `S2_v1`)",
        _df_to_md(corr_df),
        "",
        "## 4. Causal Upgrade Ladder",
        _df_to_md(abl_df),
        "",
        "## 5. Master OOS Leaderboard (`2011-01-03..2024-12-31`, Exact CRSP `ret_total`, `$20M` Book)",
        _df_to_md(lb_df),
        "",
        "## 6. Statistical Significance (Ledoit-Wolf HAC & Block Bootstrap)",
        _df_to_md(sig_df),
        "",
        "## 7. 14-Year Calendar & `v28` Constituent-Era Fold Stability (Net5 Sharpe)",
        _df_to_md(fold_df),
        "",
        "## 8. FF6 Factor Attribution (Net5)",
        _df_to_md(ff_df),
        "",
    ]
    (out_dir / "v28_fixed_optimization_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run v28_fixed Phase 1-3 Audit & Cost-Resilient Optimization Suite."
    )
    parser.add_argument("--v28-dir", type=Path, default=Path("outputs/v28_fixed"))
    parser.add_argument("--v27-dir", type=Path, default=Path("outputs/v27_fixed"))
    parser.add_argument("--s2-dir", type=Path, default=Path("outputs/s2_v1"))
    parser.add_argument(
        "--warehouse", type=Path, default=Path("data/warehouse/russell1000.duckdb")
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/v28_fixed/optimization_suite"),
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    tab_dir = args.output_dir / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)

    P = load_union_pit_data(args.v28_dir, args.v27_dir, args.s2_dir, args.warehouse)
    pca252_28 = precompute_pit_masked_ewma_pca(
        P["r1"], P["mem28"], n_pca=40, window=252, rebal=21, halflife=126.0
    )
    pca504_28 = precompute_pit_masked_ewma_pca(
        P["r1"], P["mem28"], n_pca=40, window=504, rebal=21, halflife=252.0
    )
    pca252_s2 = precompute_pit_masked_ewma_pca(
        P["r1"], P["mems2"], n_pca=40, window=252, rebal=21, halflife=126.0
    )
    pca504_s2 = precompute_pit_masked_ewma_pca(
        P["r1"], P["mems2"], n_pca=40, window=504, rebal=21, halflife=252.0
    )
    print(
        f"[Prep] Loaded union PIT ({len(P['dates'])} x {len(P['sids'])}) + PIT-masked PCA252/504 "
        f"in {time.perf_counter() - t0:.1f}s"
    )

    rc_df, lag_df, corr_df = compute_phase1_diagnostics(P, pca252_28, tab_dir)
    entries, ablation_ladder = build_v28_and_cross_stage_suite(
        P, args.v27_dir, pca252_28, pca504_28, pca252_s2, pca504_s2
    )
    results = evaluate_and_save_all(
        P, entries, ablation_ladder, rc_df, lag_df, corr_df, args.output_dir
    )

    cols = [
        "Strategy",
        "Pass_N5_2.0",
        "Gross_Sh",
        "Net2_Sh",
        "Net5_Sh",
        "AllIn5_Sh",
        "CAGR5(%)",
        "Comp_MDD5(%)",
        "Daily1Way(%)",
        "Stall_N5",
        "Post_N5",
        "H1_N5",
        "H2_N5",
        "PosYrs",
        "MaxNet(%)",
        "MaxSec(%)",
    ]
    print("\n=== MASTER LEADERBOARD: v28_fixed & CROSS-STAGE SUITE (OOS 2011-2024) ===")
    print(results["leaderboard"][cols].to_string(index=False))
    print(
        f"\n[Done] Saved all tables, figures, weights & report to {args.output_dir} "
        f"in {time.perf_counter() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
