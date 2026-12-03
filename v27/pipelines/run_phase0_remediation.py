"""Reproducible Phase 0 Remediation runner generating all versioned verification artifacts.

Strictly read-only against historical DuckDB tables, checkpoints, predictions,
and saved weights under ``outputs/v27_fixed`` and ``outputs/s2_v1``. Writes all
remediated outputs exclusively into a new versioned directory
(default: ``outputs/phase0_remediation_v1``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import polars as pl
import torch

from v27.backtest.execution import (
    CONVENTION_SPECS,
    ExecutionConvention,
    backtest_execution_convention,
    build_execution_return_panels,
    evaluate_multiday_holding_period,
)
from v27.backtest.metrics import compounded_dd_episodes
from v27.backtest.tca import (
    DEFAULT_TCA_SCENARIOS,
    build_causal_crsp_half_spread_panel,
    evaluate_tca_scenarios,
)
from v27.config import SECTOR12_NAMES, PathConfig
from v27.cost_resilient.factor_risk_opt import (
    precompute_causal_active_ewma_pca,
    precompute_causal_ewma_pca,
    solve_factor_risk_admm,
)
from v27.cost_resilient.signals import xs_rankgauss
from v27.data.bundle import load_v7_data_bundle, sic_to_sector12
from v27.data.universe_pit import (
    RUSSELL_CONSISTENT_SHRCDS,
    audit_warehouse_universe_provenance,
    build_pit_eligibility_mask,
)
from v27.features.normalizer import cs_normalize_with_validity
from v27.features.pit_macro_factors import (
    LIVE_MACRO_FACTOR_SPEC,
    build_live_pit_macro_proxies,
    verify_live_macro_causality,
)
from v27.features.stock_features import FEATURE_RETURN_BASIS
from v27.governance.paper_trading import (
    DailyDecisionRecord,
    DailyPredictionBatch,
    FreezeManifest,
    ProspectivePaperLedger,
)
from v27.targets.target_builder import (
    DELISTING_SETTLEMENT_POLICY,
    build_delisting_safe_forward_returns,
)

ANN_DAYS = 252.0
WARMUP_DAYS = 252

# Complete availability registry covering ALL 8 minimum-list strategies plus key saved weights
STRATEGY_REGISTRY: list[dict[str, Any]] = [
    {
        "strategy": "v27_R6_ENS_Core4_InVT_ERC",
        "stage": "v27_fixed",
        "model_horizon": "raw_t1+risk_t1+risk_t5 (1d/5d)",
        "weight_path": "outputs/v27_fixed/regime_forensics_opt/weights/weights_R6_ENS_Core4_InVT_ERC.parquet",
        "pred_paths": [
            "outputs/v27_fixed/predictions_raw_t1.parquet",
            "outputs/v27_fixed/predictions_risk_t1.parquet",
            "outputs/v27_fixed/predictions_risk_t5.parquet",
        ],
        "in_minimum_list": True,
        "historical_moc_ref_source": "outputs/v27_fixed/regime_forensics_opt/tables/tab08_master_leaderboard.csv",
        "historical_moc_ref_name": "R6_ENS_Core4_InVT_ERC",
    },
    {
        "strategy": "v27_R3_DZ0_Kal3+Sz_L5",
        "stage": "v27_fixed",
        "model_horizon": "raw_t1+risk_t1+risk_t5 (1d/5d)",
        "weight_path": None,
        "pred_paths": [
            "outputs/v27_fixed/predictions_raw_t1.parquet",
            "outputs/v27_fixed/predictions_risk_t1.parquet",
            "outputs/v27_fixed/predictions_risk_t5.parquet",
        ],
        "in_minimum_list": True,
        "historical_moc_ref_source": "outputs/v27_fixed/regime_forensics_opt/tables/tab08_master_leaderboard.csv",
        "historical_moc_ref_name": "R3_DZ0_Kal3+Sz_InVT4_L1_5bp",
    },
    {
        "strategy": "v27_FAST_PCA40_r1r5_L2",
        "stage": "v27_fixed",
        "model_horizon": "risk_t1+risk_t5 (1d/5d fast)",
        "weight_path": "outputs/v27_fixed/regime_forensics_opt/weights/weights_FAST_PCA40_r1r5+Sz_InVT4_L1_2bp.parquet",
        "pred_paths": [
            "outputs/v27_fixed/predictions_risk_t1.parquet",
            "outputs/v27_fixed/predictions_risk_t5.parquet",
        ],
        "in_minimum_list": True,
        "historical_moc_ref_source": "outputs/v27_fixed/regime_forensics_opt/tables/tab08_master_leaderboard.csv",
        "historical_moc_ref_name": "FAST_PCA40_r1r5+Sz_InVT4_L1_2bp",
    },
    {
        "strategy": "S2_FAST_PCA40_L2",
        "stage": "s2_v1",
        "model_horizon": "neut_t1+neut_t5+neut_t10 (1d/5d/10d fast)",
        "weight_path": None,
        "pred_paths": [
            "outputs/s2_v1/predictions_neut_t1.parquet",
            "outputs/s2_v1/predictions_neut_t5.parquet",
            "outputs/s2_v1/predictions_neut_t10.parquet",
        ],
        "in_minimum_list": True,
        "historical_moc_ref_source": "outputs/s2_v1/s2_v1_portfolio_leaderboard.csv",
        "historical_moc_ref_name": "S2_FAST_PCA40_InVT4_L1_2bp",
    },
    {
        "strategy": "S2_PCA40_Blend+Sz_L4.5",
        "stage": "s2_v1",
        "model_horizon": "neut_t1+neut_t5+neut_t10 (1d/5d/10d)",
        "weight_path": None,
        "pred_paths": [
            "outputs/s2_v1/predictions_neut_t1.parquet",
            "outputs/s2_v1/predictions_neut_t5.parquet",
            "outputs/s2_v1/predictions_neut_t10.parquet",
        ],
        "in_minimum_list": True,
        "historical_moc_ref_source": "outputs/s2_v1/s2_v1_portfolio_leaderboard.csv",
        "historical_moc_ref_name": "S2_PCA40_Blend+Sz_InVT4_L1_4.5bp",
    },
    {
        "strategy": "S2_ENS_Core4_InVT_ERC",
        "stage": "s2_v1",
        "model_horizon": "neut_t1+neut_t5+neut_t10 (1d/5d/10d)",
        "weight_path": None,
        "pred_paths": [
            "outputs/s2_v1/predictions_neut_t1.parquet",
            "outputs/s2_v1/predictions_neut_t5.parquet",
            "outputs/s2_v1/predictions_neut_t10.parquet",
        ],
        "in_minimum_list": True,
        "historical_moc_ref_source": "outputs/s2_v1/s2_v1_portfolio_leaderboard.csv",
        "historical_moc_ref_name": "S2_ENS_Core4_InVT_ERC",
    },
    {
        "strategy": "S2_Opt_RG_PCA252_Bal_L3.5",
        "stage": "s2_v1",
        "model_horizon": "neut_t1+neut_t5+neut_t10 (1d/5d/10d)",
        "weight_path": "outputs/s2_v1/optimization_suite/weights/weights_S2_Opt_RG_PCA252_Bal_L3.5.parquet",
        "pred_paths": [
            "outputs/s2_v1/predictions_neut_t1.parquet",
            "outputs/s2_v1/predictions_neut_t5.parquet",
            "outputs/s2_v1/predictions_neut_t10.parquet",
        ],
        "in_minimum_list": True,
        "historical_moc_ref_source": "outputs/s2_v1/optimization_suite/tables/tab03_master_leaderboard.csv",
        "historical_moc_ref_name": "S2_Opt_RG_PCA252_Bal_L3.5",
    },
    {
        "strategy": "X6_ENS_EqualStage_V27_S2Bal",
        "stage": "cross_stage",
        "model_horizon": "6-model v27_fixed + s2_v1 (1d/5d/10d)",
        "weight_path": "outputs/s2_v1/optimization_suite/weights/weights_ENS_X6_EqualStage_V27_S2Bal.parquet",
        "pred_paths": [
            "outputs/v27_fixed/predictions_raw_t1.parquet",
            "outputs/v27_fixed/predictions_risk_t1.parquet",
            "outputs/v27_fixed/predictions_risk_t5.parquet",
            "outputs/s2_v1/predictions_neut_t1.parquet",
            "outputs/s2_v1/predictions_neut_t5.parquet",
            "outputs/s2_v1/predictions_neut_t10.parquet",
        ],
        "in_minimum_list": True,
        "historical_moc_ref_source": "outputs/s2_v1/optimization_suite/tables/tab03_master_leaderboard.csv",
        "historical_moc_ref_name": "ENS_X6_EqualStage_V27_S2Bal",
    },
    # Additional saved weight parquets on disk (zero reconstruction)
    {
        "strategy": "v27_R4_SPCA30_Kal3+Sz_InVT4_L1_5bp",
        "stage": "v27_fixed",
        "model_horizon": "raw_t1+risk_t1+risk_t5 (1d/5d)",
        "weight_path": "outputs/v27_fixed/regime_forensics_opt/weights/weights_R4_SPCA30_Kal3+Sz_InVT4_L1_5bp.parquet",
        "pred_paths": [
            "outputs/v27_fixed/predictions_raw_t1.parquet",
            "outputs/v27_fixed/predictions_risk_t1.parquet",
            "outputs/v27_fixed/predictions_risk_t5.parquet",
        ],
        "in_minimum_list": False,
        "historical_moc_ref_source": "outputs/v27_fixed/regime_forensics_opt/tables/tab08_master_leaderboard.csv",
        "historical_moc_ref_name": "R4_SPCA30_Kal3+Sz_InVT4_L1_5bp",
    },
    {
        "strategy": "v27_P3C_ENS_Cross_Hier_DualParadigm",
        "stage": "v27_fixed",
        "model_horizon": "raw_t1+risk_t1+risk_t5 (1d/5d)",
        "weight_path": "outputs/v27_fixed/cost_resilient/weights/weights_P3C_ENS_Cross_Hier_DualParadigm.parquet",
        "pred_paths": [
            "outputs/v27_fixed/predictions_raw_t1.parquet",
            "outputs/v27_fixed/predictions_risk_t1.parquet",
            "outputs/v27_fixed/predictions_risk_t5.parquet",
        ],
        "in_minimum_list": False,
        "historical_moc_ref_source": "outputs/v27_fixed/regime_forensics_opt/tables/tab08_master_leaderboard.csv",
        "historical_moc_ref_name": "REF_P3C_Flagship_HierDP",
    },
    {
        "strategy": "S2_ENS_A_S2Only_RG_SlowPCA_ERC",
        "stage": "s2_v1",
        "model_horizon": "neut_t1+neut_t5+neut_t10 (1d/5d/10d)",
        "weight_path": "outputs/s2_v1/optimization_suite/weights/weights_ENS_A_S2Only_RG_SlowPCA_ERC.parquet",
        "pred_paths": [
            "outputs/s2_v1/predictions_neut_t1.parquet",
            "outputs/s2_v1/predictions_neut_t5.parquet",
            "outputs/s2_v1/predictions_neut_t10.parquet",
        ],
        "in_minimum_list": False,
        "historical_moc_ref_source": "outputs/s2_v1/optimization_suite/tables/tab03_master_leaderboard.csv",
        "historical_moc_ref_name": "ENS_A_S2Only_RG_SlowPCA_ERC",
    },
    {
        "strategy": "X6_ENS_EqualStage_V27_S2Fast",
        "stage": "cross_stage",
        "model_horizon": "6-model v27_fixed + s2_v1 (1d/5d/10d)",
        "weight_path": "outputs/s2_v1/optimization_suite/weights/weights_ENS_X6_EqualStage_V27_S2Fast.parquet",
        "pred_paths": [
            "outputs/v27_fixed/predictions_raw_t1.parquet",
            "outputs/v27_fixed/predictions_risk_t1.parquet",
            "outputs/v27_fixed/predictions_risk_t5.parquet",
            "outputs/s2_v1/predictions_neut_t1.parquet",
            "outputs/s2_v1/predictions_neut_t5.parquet",
            "outputs/s2_v1/predictions_neut_t10.parquet",
        ],
        "in_minimum_list": False,
        "historical_moc_ref_source": "outputs/s2_v1/optimization_suite/tables/tab03_master_leaderboard.csv",
        "historical_moc_ref_name": "ENS_X6_EqualStage_V27_S2Fast",
    },
    {
        "strategy": "X6_ENS_Causal_MinVar_6M",
        "stage": "cross_stage",
        "model_horizon": "6-model v27_fixed + s2_v1 (1d/5d/10d)",
        "weight_path": "outputs/s2_v1/optimization_suite/weights/weights_ENS_X6_Causal_MinVar_6M.parquet",
        "pred_paths": [
            "outputs/v27_fixed/predictions_raw_t1.parquet",
            "outputs/v27_fixed/predictions_risk_t1.parquet",
            "outputs/v27_fixed/predictions_risk_t5.parquet",
            "outputs/s2_v1/predictions_neut_t1.parquet",
            "outputs/s2_v1/predictions_neut_t5.parquet",
            "outputs/s2_v1/predictions_neut_t10.parquet",
        ],
        "in_minimum_list": False,
        "historical_moc_ref_source": "outputs/s2_v1/optimization_suite/tables/tab03_master_leaderboard.csv",
        "historical_moc_ref_name": "ENS_X6_Causal_MinVar_6M",
    },
]


def _sharpe(s: pd.Series) -> float:
    arr = s.dropna().to_numpy(dtype=np.float64)
    if len(arr) < 10:
        return float("nan")
    sd = float(np.std(arr, ddof=1))
    return float(np.mean(arr) / sd * math.sqrt(ANN_DAYS)) if sd > 1e-12 else 0.0


def _perf_stats(r_g: pd.Series, r_n: pd.Series, r_a: pd.Series, tr: pd.Series) -> dict[str, float]:
    n_clean = r_n.dropna()
    a_clean = r_a.dropna()
    if len(n_clean) < 10:
        return {
            "Gross_Sharpe": np.nan,
            "Net_Sharpe": np.nan,
            "AllIn_Net_Sharpe": np.nan,
            "CAGR_Net_Pct": np.nan,
            "CAGR_AllIn_Pct": np.nan,
            "MDD_Net_Pct": np.nan,
            "MDD_AllIn_Pct": np.nan,
            "CVaR95_Net_Pct": np.nan,
            "Daily_1Way_Turnover_Pct": np.nan,
            "N_Days": len(n_clean),
        }
    n_yrs = len(n_clean) / ANN_DAYS
    nav_n = (1.0 + n_clean.clip(lower=-0.95)).cumprod()
    nav_a = (1.0 + a_clean.clip(lower=-0.95)).cumprod()
    cagr_n = float((nav_n.iloc[-1] ** (1.0 / n_yrs) - 1.0) * 100.0)
    cagr_a = float((nav_a.iloc[-1] ** (1.0 / n_yrs) - 1.0) * 100.0)
    mdd_n = float(compounded_dd_episodes(n_clean)["Comp_MaxDD(%)"])
    mdd_a = float(compounded_dd_episodes(a_clean)["Comp_MaxDD(%)"])
    q05 = float(n_clean.quantile(0.05))
    cvar95 = float(n_clean[n_clean <= q05].mean() * 100.0)
    tvr_1way = float(tr.dropna().mean() * 0.5 * 100.0)
    return {
        "Gross_Sharpe": round(_sharpe(r_g), 3),
        "Net_Sharpe": round(_sharpe(n_clean), 3),
        "AllIn_Net_Sharpe": round(_sharpe(a_clean), 3),
        "CAGR_Net_Pct": round(cagr_n, 2),
        "CAGR_AllIn_Pct": round(cagr_a, 2),
        "MDD_Net_Pct": round(mdd_n, 2),
        "MDD_AllIn_Pct": round(mdd_a, 2),
        "CVaR95_Net_Pct": round(cvar95, 3),
        "Daily_1Way_Turnover_Pct": round(tvr_1way, 2),
        "N_Days": len(n_clean),
    }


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


def _compute_frozen_prediction_ic(
    root: Path,
    exec_panels: Any,
    dates: pd.DatetimeIndex,
    sec_ids: np.ndarray,
) -> pd.DataFrame:
    """Evaluate all 6 frozen model prediction streams across execution conventions."""
    models = [
        ("v27_raw_t1", "v27_fixed", 1, root / "outputs/v27_fixed/predictions_raw_t1.parquet"),
        ("v27_risk_t1", "v27_fixed", 1, root / "outputs/v27_fixed/predictions_risk_t1.parquet"),
        ("v27_risk_t5", "v27_fixed", 5, root / "outputs/v27_fixed/predictions_risk_t5.parquet"),
        ("s2_neut_t1", "s2_v1", 1, root / "outputs/s2_v1/predictions_neut_t1.parquet"),
        ("s2_neut_t5", "s2_v1", 5, root / "outputs/s2_v1/predictions_neut_t5.parquet"),
        ("s2_neut_t10", "s2_v1", 10, root / "outputs/s2_v1/predictions_neut_t10.parquet"),
    ]
    dates_d = dates.to_numpy(dtype="datetime64[D]")
    sl = slice(WARMUP_DAYS, None)
    oos_dates = dates[sl]
    m_11_20 = (oos_dates >= "2011-01-01") & (oos_dates <= "2020-12-31")
    m_21_24 = (oos_dates >= "2021-01-01") & (oos_dates <= "2024-12-31")

    rows: list[dict[str, Any]] = []
    for m_name, stage, native_h, ppath in models:
        df = pl.read_parquet(ppath).drop_nulls(subset=["score"]).filter(pl.col("score").is_not_nan())
        df_sids = df["security_id"].to_numpy().astype(np.int64)
        df_dts = df["date"].to_numpy().astype("datetime64[D]")
        r_i = np.searchsorted(dates_d, df_dts)
        c_i = np.searchsorted(sec_ids, df_sids)
        ok = (r_i < len(dates_d)) & (c_i < len(sec_ids))
        ok[ok] &= (dates_d[r_i[ok]] == df_dts[ok]) & (
            sec_ids[c_i[ok]] == df_sids[ok]
        )
        sc_mat = np.full((len(dates), len(sec_ids)), np.nan, dtype=np.float64)
        sc_mat[r_i[ok], c_i[ok]] = df["score"].to_numpy().astype(np.float64)[ok]
        sc_df = pd.DataFrame(sc_mat[sl], index=oos_dates, columns=sec_ids)

        eval_targets = [
            ("next_open", 1, "Open[t] -> Open[t+1]", exec_panels.ret_next_open_1d),
            ("next_open", native_h, f"Open[t] -> Open[t+{native_h}]", exec_panels.ret_next_open_h[native_h]),
            ("next_open_to_close", native_h, f"Open[t] -> Close[t+{native_h - 1}]", exec_panels.ret_open_to_close_h[native_h]),
            ("delayed_close", native_h, f"Close[t] -> Close[t+{native_h}]", exec_panels.ret_delayed_h[native_h]),
            ("moc_theoretical", native_h, f"Close[t-1] -> Close[t+{native_h - 1}]", exec_panels.ret_moc_h[native_h]),
        ]
        # Deduplicate when native_h == 1
        seen = set()
        for conv, h_val, interval_lbl, mat in eval_targets:
            key = (conv, h_val)
            if key in seen:
                continue
            seen.add(key)
            r_df = pd.DataFrame(mat[sl], index=oos_dates, columns=sec_ids)
            ric = sc_df.corrwith(r_df, axis=1, method="spearman").dropna()
            pic = sc_df.corrwith(r_df, axis=1, method="pearson").dropna()
            ic_11_20 = ric.reindex(oos_dates[m_11_20]).dropna()
            ic_21_24 = ric.reindex(oos_dates[m_21_24]).dropna()
            rows.append(
                {
                    "Model": m_name,
                    "Stage": stage,
                    "Native_Horizon": native_h,
                    "Eval_Horizon": h_val,
                    "Execution_Convention": conv,
                    "Return_Interval": interval_lbl,
                    "Rank_IC_Full_11_24": round(float(ric.mean()), 5),
                    "Pearson_IC_Full_11_24": round(float(pic.mean()), 5),
                    "Rank_ICIR_Full": round(_sharpe(ric), 3),
                    "Pos_Days_Pct": round(float((ric > 0).mean() * 100.0), 1),
                    "Rank_IC_Dev_11_20": round(float(ic_11_20.mean()), 5),
                    "Rank_IC_Contam_21_24": round(float(ic_21_24.mean()), 5),
                    "N_Days": len(ric),
                }
            )
    return pd.DataFrame(rows)


def _run_gate2_data_integrity_audits(
    root: Path,
    warehouse_path: Path,
    bundle: Any,
    bundle_buggy_ref: Any,
    exec_panels: Any,
    s2_scores: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Run quantitative before-vs-after audits for Gate 2 (splits, divs, delists, burn-in, PCA)."""
    issue_rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}

    con = duckdb.connect(str(warehouse_path), read_only=True)
    try:
        # 5.1 Split-adjusted gap audit (2000-2024 silver.v_prices)
        splits_df = con.sql(
            """
            WITH p AS (
                SELECT security_id, date, open, close, cfacpr, adj_close,
                       LAG(close) OVER (PARTITION BY security_id ORDER BY date) AS prev_close,
                       LAG(cfacpr) OVER (PARTITION BY security_id ORDER BY date) AS prev_cfacpr,
                       LAG(adj_close) OVER (PARTITION BY security_id ORDER BY date) AS prev_adj_close
                FROM silver.v_prices
                WHERE date BETWEEN DATE '2000-01-01' AND DATE '2024-12-31'
            ),
            g AS (
                SELECT security_id, date, open, prev_close, cfacpr, prev_cfacpr,
                       LEAST(GREATEST(open / (prev_close + 1e-8) - 1.0, -0.5), 0.5) AS old_gap_clamped,
                       (open / (prev_close + 1e-8) - 1.0) AS old_gap_raw,
                       LEAST(GREATEST((open / cfacpr) / prev_adj_close - 1.0, -0.5), 0.5) AS new_gap_clamped,
                       ((open / cfacpr) / prev_adj_close - 1.0) AS new_gap_raw,
                       cfacpr / prev_cfacpr AS split_ratio
                FROM p
                WHERE open > 0 AND prev_close > 0 AND cfacpr > 0 AND prev_cfacpr > 0 AND prev_adj_close > 0
            )
            SELECT *
            FROM g
            WHERE ABS(old_gap_raw - new_gap_raw) > 0.05
            ORDER BY ABS(old_gap_raw - new_gap_raw) DESC
            """
        ).df()

        n_split_events = len(splits_df)
        n_split_stocks = int(splits_df["security_id"].nunique()) if n_split_events else 0
        n_gt20 = int((splits_df["old_gap_raw"].sub(splits_df["new_gap_raw"]).abs() > 0.20).sum())
        n_clamp = int((splits_df["old_gap_clamped"].abs() >= 0.4999).sum())
        n_forward = int((splits_df["split_ratio"] < 0.95).sum())
        n_reverse = int((splits_df["split_ratio"] > 1.05).sum())
        summary["gate2_splits"] = {
            "affected_gap_events_gt_5pct": n_split_events,
            "affected_securities": n_split_stocks,
            "events_gt_20pct_error": n_gt20,
            "events_hitting_50pct_clamp": n_clamp,
            "forward_splits": n_forward,
            "reverse_splits": n_reverse,
            "est_polluted_rolling_20d_obs": n_split_events * 20,
            "mean_abs_gap_error_raw_pct": round(
                float((splits_df["old_gap_raw"] - splits_df["new_gap_raw"]).abs().mean() * 100.0), 2
            ),
        }
        for r in splits_df.head(50).itertuples(index=False):
            issue_rows.append(
                {
                    "issue_id": "G2_1_SPLIT_GAP",
                    "affected_target": "feature:gap & overnight_vs_intraday_20",
                    "security_id": int(r.security_id),
                    "date": str(pd.Timestamp(r.date).date()),
                    "old_value": round(float(r.old_gap_clamped), 6),
                    "corrected_value": round(float(r.new_gap_clamped), 6),
                    "impact_classification": (
                        "HIGH_REVERSE_SPLIT_CLAMP"
                        if r.split_ratio > 1.05
                        else "HIGH_FORWARD_SPLIT_CLAMP"
                    ),
                }
            )

        # 5.2 Dividend omission in adj_close momentum (2000-2024)
        div_df = con.sql(
            """
            WITH p AS (
                SELECT security_id, date, adj_close, ret,
                       LAG(adj_close) OVER (PARTITION BY security_id ORDER BY date) AS prev_adj
                FROM silver.v_prices
                WHERE date BETWEEN DATE '2000-01-01' AND DATE '2024-12-31'
            ),
            d AS (
                SELECT security_id, date,
                       (adj_close / prev_adj - 1.0) AS price_ret,
                       ret AS total_ret,
                       (ret - (adj_close / prev_adj - 1.0)) AS div_yield_1d
                FROM p
                WHERE adj_close > 0 AND prev_adj > 0 AND ret IS NOT NULL
            )
            SELECT *
            FROM d
            WHERE div_yield_1d > 0.0005
            ORDER BY div_yield_1d DESC
            """
        ).df()

        # Annual dividend drag per security-year
        div_yr = con.sql(
            """
            WITH p AS (
                SELECT security_id, EXTRACT(YEAR FROM date) AS yr, adj_close, ret,
                       LAG(adj_close) OVER (PARTITION BY security_id ORDER BY date) AS prev_adj
                FROM silver.v_prices
                WHERE date BETWEEN DATE '2000-01-01' AND DATE '2024-12-31'
            )
            SELECT security_id, yr,
                   SUM(GREATEST(ret - (adj_close / prev_adj - 1.0), 0.0)) AS ann_div_drag
            FROM p
            WHERE adj_close > 0 AND prev_adj > 0 AND ret IS NOT NULL
            GROUP BY 1, 2
            HAVING COUNT(*) >= 200
            """
        ).df()

        summary["gate2_dividends"] = {
            "ex_dividend_events_gt_5bps": len(div_df),
            "affected_securities": int(div_df["security_id"].nunique()),
            "special_or_large_dividends_gt_5pct": int((div_df["div_yield_1d"] > 0.05).sum()),
            "mean_ex_div_yield_bps": round(float(div_df["div_yield_1d"].mean() * 1e4), 2),
            "mean_annual_dividend_drag_pct": round(float(div_yr["ann_div_drag"].mean() * 100.0), 3),
            "p90_annual_dividend_drag_pct": round(float(div_yr["ann_div_drag"].quantile(0.90) * 100.0), 3),
            "separated_total_return_momentum_features": [
                k for k, v in FEATURE_RETURN_BASIS.items() if v == "total_return" and k.startswith("mom_")
            ],
            "preserved_split_adj_price_features": [
                k for k, v in FEATURE_RETURN_BASIS.items() if v == "split_adjusted_price"
            ],
        }
        for r in div_df.head(50).itertuples(index=False):
            issue_rows.append(
                {
                    "issue_id": "G2_2_DIVIDEND_OMISSION",
                    "affected_target": "features:mom_5/10/20/60/120_20/252_20",
                    "security_id": int(r.security_id),
                    "date": str(pd.Timestamp(r.date).date()),
                    "old_value": round(float(r.price_ret), 6),
                    "corrected_value": round(float(r.total_ret), 6),
                    "impact_classification": (
                        "HIGH_SPECIAL_DIVIDEND"
                        if r.div_yield_1d > 0.05
                        else "MEDIUM_ORDINARY_DIVIDEND"
                    ),
                }
            )
    finally:
        con.close()

    # 5.3 Delisting-safe multi-day targets & 5.4 Burn-in audit on saved v27 PIT cache
    cache_path = root / "outputs/v27_fixed/dataset_top1000_f34_pit_cache-001.pt"
    pt = torch.load(cache_path, map_location="cpu", weights_only=False)
    cal_c = pd.to_datetime(pt["calendar"])
    act_c = np.asarray(pt["active_ids"], dtype=np.int64)
    Y_c = np.asarray(pt["Y_dense"], dtype=np.float64)
    slots_c = np.asarray(pt["slots"], dtype=np.int32)
    X_c = np.asarray(pt["X_dense"], dtype=np.float32)

    mem_c = np.zeros(Y_c.shape, dtype=bool)
    rr = np.repeat(np.arange(Y_c.shape[0]), slots_c.shape[1])
    cc = slots_c.reshape(-1)
    ok_s = cc >= 0
    mem_c[rr[ok_s], cc[ok_s]] = True

    # Pull delisting dates & categories for active_ids
    con = duckdb.connect(str(warehouse_path), read_only=True)
    try:
        con.register("_c_sids", pd.DataFrame({"security_id": act_c}))
        dl_df = con.sql(
            """
            SELECT d.security_id::BIGINT AS security_id,
                   d.delist_date::DATE AS delist_date,
                   d.delist_code::BIGINT AS delist_code,
                   d.delist_category,
                   d.dlret::DOUBLE AS dlret
            FROM silver.delisting d
            INNER JOIN _c_sids s ON d.security_id = s.security_id
            """
        ).df()
    finally:
        con.close()

    cal_d = cal_c.to_numpy(dtype="datetime64[D]")
    dl_mask_c = np.zeros(Y_c.shape, dtype=bool)
    dl_cat_map: dict[tuple[int, int], str] = {}
    for r in dl_df.itertuples(index=False):
        dt64 = np.datetime64(pd.Timestamp(r.delist_date).date(), "D")
        ti = int(np.searchsorted(cal_d, dt64))
        si = int(np.searchsorted(act_c, int(r.security_id)))
        if ti < len(cal_d) and cal_d[ti] == dt64 and si < len(act_c) and act_c[si] == int(r.security_id):
            dl_mask_c[ti, si] = True
            dl_cat_map[(ti, si)] = str(r.delist_category or "unknown")

    # Compare legacy naive multi-day (drops pre-delisting) vs remediated delisting-safe forward targets
    fwd_old, _, _ = build_delisting_safe_forward_returns(Y_c, delist_mask=None, horizons=(1, 5, 10))
    fwd_new, _tflags_new, _ = build_delisting_safe_forward_returns(
        Y_c, delist_mask=dl_mask_c, horizons=(1, 5, 10)
    )
    rec5_mask = mem_c & np.isnan(fwd_old[5]) & np.isfinite(fwd_new[5])
    rec10_mask = mem_c & np.isnan(fwd_old[10]) & np.isfinite(fwd_new[10])
    rec5_vals = fwd_new[5][rec5_mask]
    rec10_vals = fwd_new[10][rec10_mask]

    # Classify recovered 5d observations by terminal delisting category
    cat_vals: dict[str, list[float]] = {}
    ti_arr, si_arr = np.where(rec5_mask)
    for ti, si in zip(ti_arr, si_arr):
        # Find exact delisting day within [ti .. ti+4]
        cat = "other"
        for k in range(5):
            if (int(ti) + k, int(si)) in dl_cat_map:
                cat = dl_cat_map[(int(ti) + k, int(si))]
                break
        cat_vals.setdefault(cat, []).append(float(fwd_new[5][ti, si]))

    summary["gate2_delistings"] = {
        "settlement_policy": DELISTING_SETTLEMENT_POLICY,
        "active_pit_delisting_events": int((mem_c & dl_mask_c).sum()),
        "recovered_5d_obs": int(rec5_mask.sum()),
        "recovered_5d_mean_ret_pct": round(float(np.mean(rec5_vals) * 100.0), 3) if len(rec5_vals) else np.nan,
        "recovered_5d_p10_ret_pct": round(float(np.quantile(rec5_vals, 0.10) * 100.0), 3) if len(rec5_vals) else np.nan,
        "recovered_10d_obs": int(rec10_mask.sum()),
        "recovered_10d_mean_ret_pct": round(float(np.mean(rec10_vals) * 100.0), 3) if len(rec10_vals) else np.nan,
        "recovered_5d_by_category": {
            cat: {
                "count": len(vals),
                "mean_ret_pct": round(float(np.mean(vals) * 100.0), 2),
                "min_ret_pct": round(float(np.min(vals) * 100.0), 2),
            }
            for cat, vals in sorted(cat_vals.items())
        },
    }
    # Add worst recovered distressed delisting obs to issue table
    if len(rec5_vals) > 0:
        order_w = np.argsort(rec5_vals)[:40]
        for idx_w in order_w:
            ti, si = int(ti_arr[idx_w]), int(si_arr[idx_w])
            issue_rows.append(
                {
                    "issue_id": "G2_3_DELIST_TRUNCATION_5D",
                    "affected_target": "target:raw_5d/risk_5d",
                    "security_id": int(act_c[si]),
                    "date": str(cal_c[ti].date()),
                    "old_value": np.nan,
                    "corrected_value": round(float(fwd_new[5][ti, si]), 6),
                    "impact_classification": "HIGH_CENSORED_DELISTING_TARGET",
                }
            )

    # 5.4 Early-panel burn-in normalization audit
    empty_slot_days = int((slots_c[:, 0] < 0).sum())
    Xn_burn_fix, valid_cs_burn = cs_normalize_with_validity(
        X_c[:80, :, :4], mem_c[:80], mode="rankgauss", min_cs_valid=20, invalid_fill=float("nan")
    )
    summary["gate2_burnin_normalization"] = {
        "legacy_cache_empty_burnin_days": empty_slot_days,
        "legacy_cache_affected_slot_entries": empty_slot_days * int(slots_c.shape[1]),
        "remediated_invalid_cs_days_detected_in_first_80d": int((~valid_cs_burn.all(axis=1)).sum()),
        "remediated_burnin_all_nan_when_empty": bool(torch.isnan(Xn_burn_fix[:empty_slot_days]).all()),
    }
    issue_rows.append(
        {
            "issue_id": "G2_4_BURNIN_EMPTY_RANKGAUSS",
            "affected_target": "cache:slots[0:60] & cs_normalize",
            "security_id": -1,
            "date": f"{cal_c[0].date()}..{cal_c[max(empty_slot_days - 1, 0)].date()}",
            "old_value": 0.0,
            "corrected_value": np.nan,
            "impact_classification": "MEDIUM_ARTIFICIAL_CONSTANT_BURNIN",
        }
    )

    # 5.5 Sparse-Panel PCA vs Active-Only Dense Causal EWMA PCA controlled comparison
    dates = bundle.dates
    r1_sparse_buggy = bundle_buggy_ref.ret1d_df.to_numpy(dtype=np.float64)
    r1_dense_clean = exec_panels.ret_moc_1d
    r1_next_open = exec_panels.ret_next_open_1d
    active_union = np.isfinite(bundle.scores["raw_t1"].to_numpy()) | np.isfinite(
        s2_scores["neut_t5"].to_numpy()
    )

    V_leg, lam_leg = precompute_causal_ewma_pca(
        r1_sparse_buggy, n_pca=40, window=252, rebal=21, halflife=126.0
    )
    (V_fix, lam_fix), pca_diag = precompute_causal_active_ewma_pca(
        r1_dense_clean,
        active_mask=active_union,
        n_pca=40,
        window=252,
        rebal=21,
        halflife=126.0,
        min_obs_ratio=0.75,
    )

    eig_leg = [float(x.sum()) for x in lam_leg if x is not None]
    eig_fix = [float(x.sum()) for x in lam_fix if x is not None]
    norm_ratios = []
    for rec in pca_diag["rebal_records"]:
        t = rec["t"]
        if V_leg[t] is not None and V_fix[t] is not None:
            est_m = pca_diag["status"][t] == 2
            n_leg = np.linalg.norm(V_leg[t][est_m], axis=1)
            n_fix = np.linalg.norm(V_fix[t][est_m], axis=1)
            ok_n = n_fix > 1e-8
            if ok_n.any():
                norm_ratios.append(float(np.median(n_leg[ok_n] / n_fix[ok_n])))

    # Controlled portfolio comparison using identical frozen S2 balanced RankGauss signal
    rg_s2_bal = (
        0.45 * xs_rankgauss(s2_scores["neut_t1"])
        + 0.35 * xs_rankgauss(s2_scores["neut_t5"])
        + 0.20 * xs_rankgauss(s2_scores["neut_t10"])
    )
    adv_np = bundle.adv20_df.to_numpy(dtype=np.float64)
    sig_np = bundle.sigma_prev_df.to_numpy(dtype=np.float64)
    bet_np = bundle.beta60_df.to_numpy(dtype=np.float64)
    rf_np = bundle.ff6_df["rf"].to_numpy(dtype=np.float64)
    ldv_np = np.log1p(np.maximum(np.nan_to_num(adv_np, nan=50e6), 1e6))
    r_drift_no = np.nan_to_num(r1_next_open, nan=0.0)

    W_pca_leg = solve_factor_risk_admm(
        rg_s2_bal,
        sig_np,
        bet_np,
        bundle.sectors,
        r_drift_no,
        adv_np=adv_np,
        pca_cache=(V_leg, lam_leg),
        n_pca=40,
        pca_risk_mult=1.0,
        idio_var_frac=0.35,
        extra_neutral_mats=[ldv_np],
        l1_cost_bps=3.5,
        vol_target_ann=0.04,
    )
    W_pca_fix = solve_factor_risk_admm(
        rg_s2_bal,
        sig_np,
        bet_np,
        bundle.sectors,
        r_drift_no,
        adv_np=adv_np,
        pca_cache=(V_fix, lam_fix),
        n_pca=40,
        pca_risk_mult=1.0,
        idio_var_frac=0.35,
        extra_neutral_mats=[ldv_np],
        l1_cost_bps=3.5,
        vol_target_ann=0.04,
    )

    sl = slice(WARMUP_DAYS, None)
    l1_div = float(
        np.mean(
            np.abs(W_pca_fix[sl] - W_pca_leg[sl]).sum(axis=1)
            / np.maximum(np.abs(W_pca_leg[sl]).sum(axis=1), 1e-12)
        )
        * 100.0
    )

    pca_rows = []
    for pca_lbl, W_cur in [
        ("Legacy_Sparse_ZeroFill_PCA40", W_pca_leg),
        ("Remediated_ActiveDense_PCA40", W_pca_fix),
    ]:
        for conv in ("next_open", "moc_theoretical"):
            r_mat = exec_panels.daily_matrix(conv)
            bt5 = backtest_execution_convention(
                W_cur,
                r_mat,
                dates,
                convention=conv,
                cost_bps=5.0,
                adv20_np=adv_np,
                sigma_np=sig_np,
                rf_np=rf_np,
            )
            st = _perf_stats(
                bt5["gross"].iloc[sl],
                bt5["net"].iloc[sl],
                bt5["net_allin"].iloc[sl],
                bt5["traded"].iloc[sl],
            )
            pca_rows.append(
                {
                    "PCA_Variant": pca_lbl,
                    "Execution_Convention": conv,
                    "Mean_Top40_EigSum": round(
                        float(np.mean(eig_leg if "Legacy" in pca_lbl else eig_fix)), 5
                    ),
                    "Mean_L1_Weight_Divergence_Pct": round(
                        0.0 if "Legacy" in pca_lbl else l1_div, 2
                    ),
                    **st,
                }
            )
    pca_df = pd.DataFrame(pca_rows)
    summary["gate2_sparse_vs_dense_pca"] = {
        "n_rebalances": len(pca_diag["rebal_records"]),
        "legacy_mean_top40_eig_sum": round(float(np.mean(eig_leg)), 5),
        "remediated_mean_top40_eig_sum": round(float(np.mean(eig_fix)), 5),
        "top40_eig_understatement_pct": round(
            float((1.0 - np.mean(eig_leg) / max(np.mean(eig_fix), 1e-12)) * 100.0), 2
        ),
        "median_loading_norm_ratio_legacy_over_dense": round(
            float(np.median(norm_ratios)), 3
        )
        if norm_ratios
        else np.nan,
        "mean_new_entrants_excluded_from_pca": round(
            float(np.mean([r["n_new_entrants"] for r in pca_diag["rebal_records"]])), 1
        ),
        "min_raw_eig_across_rebalances": round(
            float(min(r["min_raw_eig"] for r in pca_diag["rebal_records"])), 6
        ),
        "mean_daily_l1_weight_divergence_pct": round(l1_div, 2),
        "portfolio_comparison": pca_rows,
    }
    issue_rows.append(
        {
            "issue_id": "G2_5_SPARSE_PCA_ZEROFILL",
            "affected_target": "optimizer:precompute_causal_ewma_pca",
            "security_id": -1,
            "date": "2011-01-03..2024-12-31",
            "old_value": round(float(np.mean(eig_leg)), 6),
            "corrected_value": round(float(np.mean(eig_fix)), 6),
            "impact_classification": "MEDIUM_HIGH_COVARIANCE_SHRINKAGE",
        }
    )

    return pd.DataFrame(issue_rows), summary, pca_df


def _run_gate4_live_macro_audit(
    root: Path,
    warehouse_path: Path,
) -> dict[str, Any]:
    """Build real local PIT macro proxies (2001-2024), verify causality, and check offline FF6 corr."""
    cache_path = root / "outputs/v27_fixed/dataset_top1000_f34_pit_cache-001.pt"
    pt = torch.load(cache_path, map_location="cpu", weights_only=False)
    cal = pd.to_datetime(pt["calendar"])
    act_ids = np.asarray(pt["active_ids"], dtype=np.int64)
    feats = list(pt["FEATURES"])
    X = np.asarray(pt["X_dense"], dtype=np.float64)
    Y = np.asarray(pt["Y_dense"], dtype=np.float64)
    slots = np.asarray(pt["slots"], dtype=np.int32)

    mem = np.zeros(Y.shape, dtype=bool)
    rr = np.repeat(np.arange(Y.shape[0]), slots.shape[1])
    cc = slots.reshape(-1)
    ok = cc >= 0
    mem[rr[ok], cc[ok]] = True

    # Pull PIT market cap (close * shrout) & PIT SCD2 sectors & offline FF6
    con = duckdb.connect(str(warehouse_path), read_only=True)
    try:
        con.register("_m_sids", pd.DataFrame({"security_id": act_ids}))
        df_mc = con.sql(
            f"""
            SELECT p.security_id::BIGINT AS security_id,
                   p.date::DATE AS date,
                   (p.close * p.shrout)::DOUBLE AS mktcap
            FROM silver.v_prices p
            INNER JOIN _m_sids s ON p.security_id = s.security_id
            WHERE p.date BETWEEN DATE '{cal[0].date()}' AND DATE '{cal[-1].date()}'
            """
        ).pl()
        df_sec = con.sql(
            """
            SELECT security_id::BIGINT AS security_id, valid_from, siccd
            FROM silver.security_history
            WHERE valid_from IS NOT NULL
            ORDER BY security_id, valid_from
            """
        ).pl()
        df_ff6 = con.sql(
            f"""
            SELECT date::DATE AS date, mktrf, smb, hml, rmw, cma, umd, rf
            FROM silver.market_factor
            WHERE date BETWEEN DATE '{cal[0].date()}' AND DATE '{cal[-1].date()}'
            ORDER BY date
            """
        ).df()
    finally:
        con.close()

    cal_d = cal.to_numpy(dtype="datetime64[D]")
    mc_mat = np.full(Y.shape, np.nan, dtype=np.float64)
    mc_dts = df_mc["date"].to_numpy().astype("datetime64[D]")
    mc_sids = df_mc["security_id"].to_numpy().astype(np.int64)
    ri = np.searchsorted(cal_d, mc_dts)
    ci = np.searchsorted(act_ids, mc_sids)
    ok_mc = (ri < len(cal_d)) & (ci < len(act_ids))
    ok_mc[ok_mc] &= (cal_d[ri[ok_mc]] == mc_dts[ok_mc]) & (
        act_ids[ci[ok_mc]] == mc_sids[ok_mc]
    )
    mc_vals = df_mc["mktcap"].fill_null(np.nan).to_numpy().astype(np.float64)[ok_mc]
    mc_mat[ri[ok_mc], ci[ok_mc]] = np.where(mc_vals > 0.0, np.log(mc_vals), np.nan)

    # Fallback log_dv20 where shrout missing
    ldv20 = X[:, :, feats.index("log_dollar_volume_20")]
    size_char = np.where(np.isfinite(mc_mat), mc_mat, ldv20)
    dv20 = np.expm1(np.clip(ldv20, 0.0, 28.0))
    mom_char = X[:, :, feats.index("mom_252_20")]
    vol_char = X[:, :, feats.index("vol_60")]
    illiq_char = X[:, :, feats.index("amihud_20")]

    # SCD2 PIT sectors
    sectors_2d = np.full(Y.shape, "Other_Services", dtype=object)
    id_to_col = {int(s): i for i, s in enumerate(act_ids)}
    h_sids = df_sec["security_id"].to_numpy().astype(np.int64)
    h_vf = df_sec["valid_from"].to_numpy().astype("datetime64[D]")
    h_sic = df_sec["siccd"].to_list()
    uniq_h, st_i = np.unique(h_sids, return_index=True)
    en_i = np.append(st_i[1:], len(h_sids))
    for u_sid, s_i, e_i in zip(uniq_h, st_i, en_i):
        col = id_to_col.get(int(u_sid))
        if col is None:
            continue
        vf_arr = h_vf[s_i:e_i]
        sec_arr = np.array([sic_to_sector12(x) for x in h_sic[s_i:e_i]], dtype=object)
        pos = np.searchsorted(vf_arr, cal_d, side="right") - 1
        ok_p = pos >= 0
        if ok_p.any():
            sectors_2d[ok_p, col] = sec_arr[pos[ok_p]]

    # Build full 2000-2024 live PIT macro proxies
    macro_bundle = build_live_pit_macro_proxies(
        dates=cal,
        ret_total_mat=Y,
        mem_mat=mem,
        size_char_mat=size_char,
        mom_char_mat=mom_char,
        vol_char_mat=vol_char,
        illiq_char_mat=illiq_char,
        dv20_mat=dv20,
        sectors_2d=sectors_2d,
        sector_names=SECTOR12_NAMES,
    )

    # Causality mutation test on a 200-day real slice (proving exact 0.0 diff)
    sl_c = slice(2500, 2700)
    causality_max_diff = verify_live_macro_causality(
        cal[sl_c],
        Y[sl_c],
        mem[sl_c],
        size_char[sl_c],
        mom_char[sl_c],
        vol_char[sl_c],
        illiq_char[sl_c],
        dv20[sl_c],
        sectors_2d[sl_c],
        cutoff_idx=150,
    )

    # Offline-only diagnostic correlation against Ken French FF6 (2011-2024 OOS)
    df_ff6["date"] = pd.to_datetime(df_ff6["date"])
    ff6_idx = df_ff6.set_index("date").reindex(cal)
    oos_m = (cal >= "2011-01-01") & (cal <= "2024-12-31")
    df_f = macro_bundle.daily_factors.loc[oos_m]
    ff_o = ff6_idx.loc[oos_m]
    corrs = {
        "mkt_ew_vs_ff6_mktrf": round(float(df_f["mkt_ew"].corr(ff_o["mktrf"])), 4),
        "mkt_dvw_vs_ff6_mktrf": round(float(df_f["mkt_dvw"].corr(ff_o["mktrf"])), 4),
        "size_proxy_vs_ff6_smb": round(float(df_f["size_proxy"].corr(ff_o["smb"])), 4),
        "mom_proxy_vs_ff6_umd": round(float(df_f["mom_proxy"].corr(ff_o["umd"])), 4),
        "lowvol_proxy_vs_ff6_mktrf": round(float(df_f["lowvol_proxy"].corr(ff_o["mktrf"])), 4),
    }

    return {
        "spec": LIVE_MACRO_FACTOR_SPEC,
        "n_dates": len(cal),
        "n_live_macro_features": len(macro_bundle.feature_names),
        "feature_names_sample": macro_bundle.feature_names[:20],
        "causality_mutation_max_abs_diff": causality_max_diff,
        "causality_verified": causality_max_diff == 0.0,
        "daily_factor_coverage_oos_pct": {
            col: round(float(df_f[col].notna().mean() * 100.0), 2)
            for col in df_f.columns
        },
        "offline_diagnostic_corr_vs_ff6_oos_2011_2024": corrs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run reproducible Phase 0 Remediation audit & generate versioned deliverables."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/phase0_remediation_v1"),
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent.parent.parent
    out_dir = args.output_dir if args.output_dir.is_absolute() else (root / args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    warehouse_path = root / PathConfig().warehouse_path
    v27_dir = root / "outputs/v27_fixed"
    s2_dir = root / "outputs/s2_v1"

    print(f"[Phase0] Starting reproducible remediation pipeline -> {out_dir}")

    # 1. Load canonical bundle with cross-stage security union (preserving legacy raw_t1 label for diff)
    s2_pred_paths = [
        s2_dir / f"predictions_{e}.parquet" for e in ("neut_t1", "neut_t5", "neut_t10")
    ]
    bundle_buggy_ref = load_v7_data_bundle(
        qh_dir=v27_dir,
        warehouse_path=warehouse_path,
        extra_pred_paths=s2_pred_paths,
        return_source="raw_t1_label",
    )
    bundle = load_v7_data_bundle(
        qh_dir=v27_dir,
        warehouse_path=warehouse_path,
        extra_pred_paths=s2_pred_paths,
        return_source="warehouse",
    )
    dates, sec_ids = bundle.dates, bundle.security_ids
    adv_np = bundle.adv20_df.to_numpy(dtype=np.float64)
    sig_np = bundle.sigma_prev_df.to_numpy(dtype=np.float64)
    rf_np = bundle.ff6_df["rf"].to_numpy(dtype=np.float64)
    fold_ser = bundle.fold_ser

    # Build canonical execution return panels across ALL 4 conventions & horizons (1, 5, 10)
    exec_panels = build_execution_return_panels(
        warehouse_path=warehouse_path,
        dates=dates,
        security_ids=sec_ids,
        horizons=(1, 5, 10),
    )

    # Load S2 scores for cross-stage & PCA diagnostics
    s2_scores: dict[str, pd.DataFrame] = {}
    for exp in ("neut_t1", "neut_t5", "neut_t10"):
        df = pd.read_parquet(s2_dir / f"predictions_{exp}.parquet").dropna(subset=["score"])
        df["date"] = pd.to_datetime(df["date"])
        s2_scores[exp] = (
            df.pivot(index="date", columns="security_id", values="score")
            .reindex(index=dates, columns=sec_ids)
            .astype(np.float64)
        )

    # 2. Gate 1: Frozen prediction IC evaluation across all conventions
    print("[Gate 1] Evaluating 6 frozen prediction streams across execution conventions...")
    pred_ic_df = _compute_frozen_prediction_ic(root, exec_panels, dates, sec_ids)
    pred_ic_df.to_csv(out_dir / "frozen_predictions_execution_ic.csv", index=False)

    # 3. Gate 1 & Gate 3 & Gate 5: Evaluate all available saved weight parquets (zero weight reconstruction!)
    print("[Gate 1/5] Loading CRSP closing quote half-spreads & auditing universe provenance...")
    causal_hs_bps, quote_yr_df, quote_exch_df = build_causal_crsp_half_spread_panel(
        warehouse_path=warehouse_path, dates=dates, security_ids=sec_ids
    )
    quote_yr_df.to_csv(out_dir / "crsp_quote_quality_by_year_oos_universe.csv", index=False)
    quote_exch_df.to_csv(out_dir / "crsp_quote_quality_by_exchange_oos_universe.csv", index=False)

    # Full 2000-2024 CRSP quote quality across warehouse
    con_q = duckdb.connect(str(warehouse_path), read_only=True)
    try:
        full_q_yr = con_q.sql(
            """
            SELECT CAST(FLOOR(date / 10000) AS INT) AS year,
                   COUNT(*) AS n_rows,
                   ROUND(100.0 * AVG(CASE WHEN BID > 0 AND ASK > 0 AND ASK > BID THEN 1 ELSE 0 END), 3) AS valid_pct,
                   ROUND(100.0 * AVG(CASE WHEN BID IS NULL OR ASK IS NULL THEN 1 ELSE 0 END), 3) AS null_pct,
                   ROUND(100.0 * AVG(CASE WHEN BID > 0 AND ASK > 0 AND ASK = BID THEN 1 ELSE 0 END), 3) AS locked_pct,
                   ROUND(100.0 * AVG(CASE WHEN BID > 0 AND ASK > 0 AND ASK < BID THEN 1 ELSE 0 END), 3) AS crossed_pct,
                   ROUND(MEDIAN(CASE WHEN BID > 0 AND ASK > 0 AND ASK > BID THEN (ASK - BID) / (0.5 * (ASK + BID)) * 10000 END), 2) AS med_full_bps
            FROM bronze.crsp_daily
            WHERE date BETWEEN 20000101 AND 20241231
            GROUP BY 1
            ORDER BY 1
            """
        ).df()
    finally:
        con_q.close()
    full_q_yr.to_csv(out_dir / "crsp_quote_quality_by_year_2000_2024.csv", index=False)

    # Gate 3 provenance audit
    univ_audit = audit_warehouse_universe_provenance(warehouse_path, historical_cutoff_year=2024)
    univ_audit.bucket_summary.to_csv(out_dir / "universe_provenance_audit.csv", index=False)
    univ_audit.shrcd_summary.to_csv(out_dir / "universe_shrcd_audit.csv", index=False)

    # Build OOS PIT eligibility mask (quarantining source=C, spepro_*, unverified spinoffs)
    con_sh = duckdb.connect(str(warehouse_path), read_only=True)
    try:
        sh_df = con_sh.sql(
            "SELECT security_id::BIGINT AS security_id, valid_from, shrcd FROM silver.security_history WHERE valid_from IS NOT NULL ORDER BY 1, 2"
        ).pl()
    finally:
        con_sh.close()
    shrcd_mat = np.full((len(dates), len(sec_ids)), -1, dtype=np.int64)
    dates_d = dates.to_numpy(dtype="datetime64[D]")
    id_to_col = {int(s): i for i, s in enumerate(sec_ids)}
    hs_s = sh_df["security_id"].to_numpy().astype(np.int64)
    hs_vf = sh_df["valid_from"].to_numpy().astype("datetime64[D]")
    hs_sc = sh_df["shrcd"].fill_null(-1).to_numpy().astype(np.int64)
    uh, si = np.unique(hs_s, return_index=True)
    ei = np.append(si[1:], len(hs_s))
    for us, s_i, e_i in zip(uh, si, ei):
        col = id_to_col.get(int(us))
        if col is None:
            continue
        pos = np.searchsorted(hs_vf[s_i:e_i], dates_d, side="right") - 1
        ok_p = pos >= 0
        if ok_p.any():
            shrcd_mat[ok_p, col] = hs_sc[s_i:e_i][pos[ok_p]]

    pit_elig_mask, pit_excl_counts = build_pit_eligibility_mask(
        dates=dates,
        security_ids=sec_ids,
        provenance_df=univ_audit.security_table,
        shrcd_mat=shrcd_mat,
        allowed_shrcds=RUSSELL_CONSISTENT_SHRCDS,
    )
    pit_strict_mask, pit_strict_counts = build_pit_eligibility_mask(
        dates=dates,
        security_ids=sec_ids,
        provenance_df=univ_audit.security_table,
        shrcd_mat=shrcd_mat,
        strict_post_first_russell_year=True,
        allowed_shrcds=RUSSELL_CONSISTENT_SHRCDS,
    )

    # Evaluate all strategies (availability matrix + execution comparison + yearly/fold + TCA)
    print("[Gate 1] Re-evaluating frozen saved-weight strategies across all conventions...")
    sl = slice(WARMUP_DAYS, None)
    oos_dates = dates[sl]
    oos_folds = fold_ser.iloc[sl]
    r_buggy_np = bundle_buggy_ref.ret1d_df.to_numpy(dtype=np.float64)

    avail_rows: list[dict[str, Any]] = []
    comp_rows: list[dict[str, Any]] = []
    multiday_rows: list[dict[str, Any]] = []
    tca_frames: list[pd.DataFrame] = []
    cross_stage_audit_rows: list[dict[str, Any]] = []
    quarantine_impact_rows: list[dict[str, Any]] = []

    conventions: tuple[ExecutionConvention, ...] = (
        "next_open",
        "next_open_to_close",
        "delayed_close",
        "moc_theoretical",
    )

    tca_flagships = {
        "v27_R6_ENS_Core4_InVT_ERC",
        "v27_FAST_PCA40_r1r5_L2",
        "S2_Opt_RG_PCA252_Bal_L3.5",
        "X6_ENS_EqualStage_V27_S2Bal",
    }

    for item in STRATEGY_REGISTRY:
        sname = item["strategy"]
        w_rel = item["weight_path"]
        w_exists = bool(w_rel is not None and (root / w_rel).exists())
        preds_exist = all((root / p).exists() for p in item["pred_paths"])

        # Read original reported MOC Net5 from CSV for reference
        ref_csv = root / item["historical_moc_ref_source"]
        ref_net5 = np.nan
        if ref_csv.exists():
            rdf = pd.read_csv(ref_csv)
            hit = rdf[rdf["Strategy"] == item["historical_moc_ref_name"]]
            if len(hit):
                for col_c in ("Net5_Sh", "Net5_Sharpe"):
                    if col_c in hit.columns:
                        ref_net5 = float(hit.iloc[0][col_c])
                        break

        avail_rows.append(
            {
                "Strategy": sname,
                "Stage": item["stage"],
                "Model_Horizon": item["model_horizon"],
                "In_Minimum_List": item["in_minimum_list"],
                "Frozen_Predictions_Available": preds_exist,
                "Saved_Weight_Parquet_Available": w_exists,
                "Weight_Path": w_rel or "MISSING_ON_DISK_NOT_RECONSTRUCTED",
                "Historical_Reported_MOC_Net5_Ref": ref_net5,
            }
        )

        if not w_exists:
            # Strictly obey: Do not fabricate or reconstruct missing weights!
            comp_rows.append(
                {
                    "Strategy": sname,
                    "Stage": item["stage"],
                    "Model_Horizon": item["model_horizon"],
                    "Weight_Source": "MISSING_WEIGHT_PARQUET_NOT_RECONSTRUCTED",
                    "Return_Source": "NA",
                    "Execution_Convention": "NOT_EVALUATED_NO_SAVED_WEIGHTS",
                    "Return_Interval": "NA",
                    "Period_Type": "availability_gap",
                    "Period_Label": "OOS_2011_2024",
                    "Cost_Assumption": "NA",
                    "Gross_Sharpe": np.nan,
                    "Net_Sharpe": np.nan,
                    "AllIn_Net_Sharpe": np.nan,
                    "CAGR_Net_Pct": np.nan,
                    "CAGR_AllIn_Pct": np.nan,
                    "MDD_Net_Pct": np.nan,
                    "MDD_AllIn_Pct": np.nan,
                    "CVaR95_Net_Pct": np.nan,
                    "Daily_1Way_Turnover_Pct": np.nan,
                    "N_Days": 0,
                    "Missing_Position_Count_Interior": 0,
                }
            )
            continue

        W = _load_sparse_weights(root / w_rel, dates, sec_ids)

        # Cross-stage accounting audit: buggy raw_t1 label pivot vs canonical warehouse MOC
        bt_bug = backtest_execution_convention(
            W,
            r_buggy_np,
            dates,
            convention="moc_theoretical",
            cost_bps=5.0,
            adv20_np=adv_np,
            sigma_np=sig_np,
            rf_np=rf_np,
        )
        bt_moc_clean = backtest_execution_convention(
            W,
            exec_panels.ret_moc_1d,
            dates,
            convention="moc_theoretical",
            cost_bps=5.0,
            adv20_np=adv_np,
            sigma_np=sig_np,
            rf_np=rf_np,
        )
        st_bug = _perf_stats(
            bt_bug["gross"].iloc[sl],
            bt_bug["net"].iloc[sl],
            bt_bug["net_allin"].iloc[sl],
            bt_bug["traded"].iloc[sl],
        )
        st_clean = _perf_stats(
            bt_moc_clean["gross"].iloc[sl],
            bt_moc_clean["net"].iloc[sl],
            bt_moc_clean["net_allin"].iloc[sl],
            bt_moc_clean["traded"].iloc[sl],
        )
        cross_stage_audit_rows.append(
            {
                "Strategy": sname,
                "Buggy_RawT1_Missing_Pos_Count": bt_bug["audit"]["missing_position_count_interior"],
                "Buggy_RawT1_Missing_Notional_Frac": round(
                    bt_bug["audit"]["missing_notional_frac_interior"], 5
                ),
                "Clean_Warehouse_Missing_Pos_Count": bt_moc_clean["audit"]["missing_position_count_interior"],
                "Buggy_MOC_Net5": st_bug["Net_Sharpe"],
                "Clean_Warehouse_MOC_Net5": st_clean["Net_Sharpe"],
                "Delta_MOC_Net5": round(st_clean["Net_Sharpe"] - st_bug["Net_Sharpe"], 3),
            }
        )

        # Record buggy legacy MOC row explicitly tagged for before-vs-after comparison
        comp_rows.append(
            {
                "Strategy": sname,
                "Stage": item["stage"],
                "Model_Horizon": item["model_horizon"],
                "Weight_Source": "saved_parquet",
                "Return_Source": "legacy_buggy_raw_t1_label_pivot",
                "Execution_Convention": "moc_theoretical_legacy_buggy",
                "Return_Interval": "Close[t-1] -> Close[t] (NON-EXECUTABLE UPPER BOUND)",
                "Period_Type": "full_oos",
                "Period_Label": "OOS_2011_2024",
                "Cost_Assumption": "5bps_linear_+_20M_impact_+_50bps_borrow_proxy",
                **st_bug,
                "Missing_Position_Count_Interior": bt_bug["audit"]["missing_position_count_interior"],
            }
        )

        # Evaluate across all 4 canonical/diagnostic execution conventions on warehouse panel
        for conv in conventions:
            r_mat = exec_panels.daily_matrix(conv)
            spec = CONVENTION_SPECS[conv]
            interval_lbl = f"{spec['entry']} -> {spec['daily_mtm_exit']}"
            if conv == "moc_theoretical":
                interval_lbl += " (THEORETICAL UPPER BOUND ONLY)"
            elif conv == "next_open_to_close":
                interval_lbl += " (INTRADAY FLAT AT CLOSE)"

            bt5 = backtest_execution_convention(
                W,
                r_mat,
                dates,
                convention=conv,
                cost_bps=5.0,
                adv20_np=adv_np,
                sigma_np=sig_np,
                rf_np=rf_np,
            )
            cost_lbl = (
                "5bps_linear_roundtrip_intraday_+_20M_impact_0_borrow"
                if conv == "next_open_to_close"
                else "5bps_linear_+_20M_impact_+_50bps_borrow_proxy"
            )

            # Full OOS (2011-2024), Dev (2011-2020), Contaminated (2021-2024)
            periods = [
                ("full_oos", "OOS_2011_2024", np.ones(len(oos_dates), dtype=bool)),
                ("dev_era", "Dev_2011_2020", (oos_dates >= "2011-01-01") & (oos_dates <= "2020-12-31")),
                ("contaminated_era", "Contaminated_2021_2024", (oos_dates >= "2021-01-01") & (oos_dates <= "2024-12-31")),
            ]
            # Annual rows (2011..2024)
            for yr in range(2011, 2025):
                periods.append(("year", str(yr), oos_dates.year == yr))
            # Walk-forward fold rows (F01..F14)
            for fl in sorted(oos_folds.dropna().unique()):
                periods.append(("fold", str(fl), (oos_folds == fl).to_numpy()))

            g_oos = bt5["gross"].iloc[sl]
            n_oos = bt5["net"].iloc[sl]
            a_oos = bt5["net_allin"].iloc[sl]
            tr_oos = bt5["traded"].iloc[sl]

            for ptype, plbl, pmask in periods:
                # Only emit yearly/fold granularity for next_open, delayed_close, moc_theoretical
                if ptype in ("year", "fold") and conv == "next_open_to_close":
                    continue
                st = _perf_stats(g_oos.loc[pmask], n_oos.loc[pmask], a_oos.loc[pmask], tr_oos.loc[pmask])
                comp_rows.append(
                    {
                        "Strategy": sname,
                        "Stage": item["stage"],
                        "Model_Horizon": item["model_horizon"],
                        "Weight_Source": "saved_parquet",
                        "Return_Source": "canonical_warehouse_silver_v_prices",
                        "Execution_Convention": conv,
                        "Return_Interval": interval_lbl,
                        "Period_Type": ptype,
                        "Period_Label": plbl,
                        "Cost_Assumption": cost_lbl,
                        **st,
                        "Missing_Position_Count_Interior": bt5["audit"]["missing_position_count_interior"],
                    }
                )

            # Multi-day 5-session holding period comparison (strictly separating Open[t]->Open[t+5] vs Open[t]->Close[t+4])
            md5 = evaluate_multiday_holding_period(
                W[sl], exec_panels.multiday_matrix(conv, 5)[sl], oos_dates, 5, conv, 5.0
            )
            multiday_rows.append(
                {
                    "Strategy": sname,
                    "Execution_Convention": conv,
                    "Horizon_Sessions": 5,
                    "Return_Interval": md5["return_interval"],
                    "N_Valid_Tranches": md5["n_valid_tranches"],
                    "Mean_Tranche_Gross_Bps": md5["mean_tranche_gross_bps"],
                    "Mean_Tranche_Net5_Bps": md5["mean_tranche_net_bps"],
                    "NonOverlap_5d_Gross_Sharpe": md5["non_overlap_gross_sharpe"],
                    "NonOverlap_5d_Net5_Sharpe": md5["non_overlap_net_sharpe"],
                }
            )

        # Gate 3 Quarantine impact on Next-Open saved weights (zeroing quarantined securities + renorm)
        W_q = np.where(pit_elig_mask, W, 0.0)
        q_removed_notional = float(np.abs(W[sl] - W_q[sl]).sum() / max(np.abs(W[sl]).sum(), 1e-12) * 100.0)
        W_strict = np.where(pit_strict_mask, W, 0.0)
        s_removed_notional = float(np.abs(W[sl] - W_strict[sl]).sum() / max(np.abs(W[sl]).sum(), 1e-12) * 100.0)

        bt_orig_no = backtest_execution_convention(
            W, exec_panels.ret_next_open_1d, dates, "next_open", 5.0, adv_np, sig_np, rf_np
        )
        bt_quar_no = backtest_execution_convention(
            W_q, exec_panels.ret_next_open_1d, dates, "next_open", 5.0, adv_np, sig_np, rf_np
        )
        bt_str_no = backtest_execution_convention(
            W_strict, exec_panels.ret_next_open_1d, dates, "next_open", 5.0, adv_np, sig_np, rf_np
        )
        quarantine_impact_rows.append(
            {
                "Strategy": sname,
                "Quarantined_Notional_Removed_Pct": round(q_removed_notional, 3),
                "Strict_PostFirstYr_Notional_Removed_Pct": round(s_removed_notional, 3),
                "NextOpen_Net5_Original": round(_sharpe(bt_orig_no["net"].iloc[sl]), 3),
                "NextOpen_Net5_Quarantined": round(_sharpe(bt_quar_no["net"].iloc[sl]), 3),
                "NextOpen_AllIn5_Original": round(_sharpe(bt_orig_no["net_allin"].iloc[sl]), 3),
                "NextOpen_AllIn5_Quarantined": round(_sharpe(bt_quar_no["net_allin"].iloc[sl]), 3),
                "NextOpen_Net5_StrictPostFirstYr": round(_sharpe(bt_str_no["net"].iloc[sl]), 3),
            }
        )

        # Gate 5 TCA scenarios for flagship saved-weight strategies
        if sname in tca_flagships:
            tca_frames.append(
                evaluate_tca_scenarios(
                    strategy_name=sname,
                    W=W,
                    ret_panel=exec_panels.ret_next_open_1d,
                    dates=dates,
                    convention="next_open",
                    adv20_np=adv_np,
                    sigma_np=sig_np,
                    rf_np=rf_np,
                    causal_half_spread_bps=causal_hs_bps,
                    warmup_days=WARMUP_DAYS,
                    scenarios=DEFAULT_TCA_SCENARIOS,
                )
            )

    avail_df = pd.DataFrame(avail_rows)
    comp_df = pd.DataFrame(comp_rows)
    md5_df = pd.DataFrame(multiday_rows)
    cs_audit_df = pd.DataFrame(cross_stage_audit_rows)
    quar_df = pd.DataFrame(quarantine_impact_rows)
    tca_df = pd.concat(tca_frames, ignore_index=True)

    avail_df.to_csv(out_dir / "strategy_availability_matrix.csv", index=False)
    comp_df.to_csv(out_dir / "execution_realistic_strategy_comparison.csv", index=False)
    comp_df.to_parquet(out_dir / "execution_realistic_strategy_comparison.parquet", index=False)
    md5_df.to_csv(out_dir / "multiday_5d_holding_comparison.csv", index=False)
    cs_audit_df.to_csv(out_dir / "cross_stage_accounting_repair_audit.csv", index=False)
    quar_df.to_csv(out_dir / "universe_quarantine_strategy_impact.csv", index=False)
    tca_df.to_csv(out_dir / "tca_scenario_sensitivity.csv", index=False)

    # 4. Gate 2 Data Integrity Audits
    print("[Gate 2] Running split, dividend, delisting, burn-in, and Sparse-vs-Dense PCA audits...")
    issues_df, g2_summary, pca_df = _run_gate2_data_integrity_audits(
        root, warehouse_path, bundle, bundle_buggy_ref, exec_panels, s2_scores
    )
    # Append Gate 1 cross-stage alignment issue rows
    cs_issue_rows = [
        {
            "issue_id": "G1_1_CROSS_STAGE_LABEL_ZEROING",
            "affected_target": f"strategy:{r['Strategy']}",
            "security_id": -1,
            "date": "2011-01-03..2024-12-31",
            "old_value": r["Buggy_MOC_Net5"],
            "corrected_value": r["Clean_Warehouse_MOC_Net5"],
            "impact_classification": (
                f"HIGH_SILENT_ZERO_RETURN_{r['Buggy_RawT1_Missing_Pos_Count']}_POS"
                if r["Buggy_RawT1_Missing_Pos_Count"] > 0
                else "NONE_STAGE1_ONLY"
            ),
        }
        for r in cross_stage_audit_rows
    ]
    issues_all = pd.concat([issues_df, pd.DataFrame(cs_issue_rows)], ignore_index=True)
    issues_all.to_csv(out_dir / "data_integrity_issues.csv", index=False)
    issues_all.to_parquet(out_dir / "data_integrity_issues.parquet", index=False)
    pca_df.to_csv(out_dir / "pca_sparse_vs_dense_comparison.csv", index=False)

    # 5. Gate 4 Live PIT Macro Factor Proxies Audit
    print("[Gate 4] Building local PIT equity macro proxies & running causality proof...")
    g4_summary = _run_gate4_live_macro_audit(root, warehouse_path)
    (out_dir / "macro_factor_proxies_spec.json").write_text(
        json.dumps(g4_summary, indent=2), encoding="utf-8"
    )

    # 6. Gate 6 Prospective Paper-Trading Schema & Smoke Verification
    print("[Gate 6] Exporting prospective paper-trading schema & running ledger smoke check...")
    schema_bundle = {
        "FreezeManifest": FreezeManifest.model_json_schema(),
        "DailyPredictionBatch": DailyPredictionBatch.model_json_schema(),
        "DailyDecisionRecord": DailyDecisionRecord.model_json_schema(),
    }
    (out_dir / "paper_trading_schema_v1.json").write_text(
        json.dumps(schema_bundle, indent=2), encoding="utf-8"
    )

    # Verify smoke hash-chained ledger in a dedicated smoke subdir
    manifest_file = out_dir / "baseline_manifest.json"
    ckpt_hashes: dict[str, str] = {}
    git_sha = "298035ec0cedaedc08ccd672562b10571b8d37f6"
    if manifest_file.exists():
        bm = json.loads(manifest_file.read_text(encoding="utf-8"))
        git_sha = bm["git"]["base_commit"]
        for k, v in bm["artifact_hashes"].get("checkpoints_and_manifests", {}).items():
            if "sha256" in v and k.endswith(".pt"):
                ckpt_hashes[k] = v["sha256"]

    smoke_dir = out_dir / "paper_trading_smoke_ledger"
    if smoke_dir.exists():
        for f in smoke_dir.iterdir():
            f.unlink()
    fm = FreezeManifest(
        freeze_timestamp_utc=datetime(2026, 12, 1, 22, 0, tzinfo=UTC),
        first_allowed_prospective_date=date(2026, 12, 2),
        git_commit_sha=git_sha,
        model_version="v27_fixed_s2_v1_phase0_remediated_baseline",
        checkpoint_hashes=ckpt_hashes or {"placeholder": hashlib.sha256(b"smoke").hexdigest()},
        feature_schema_version="phase0_remediation_v1",
        data_schema_version="russell1000_duckdb_v1",
        universe_selection_version="pit_russell_quarantined_v1",
        normalization_version="rankgauss_valid_burnin_v1",
        portfolio_config={
            "primary_candidate": "v27_R6_ENS_Core4_InVT_ERC",
            "secondary_candidate": "X6_ENS_EqualStage_V27_S2Bal",
            "book_size_usd": 20_000_000,
            "note": "Smoke-test manifest only; operational freeze occurs after live macro retraining decision.",
        },
        execution_convention="next_open",
        tca_assumptions={
            "baseline_linear_bps_per_side": 5.0,
            "impact_eta": 0.10,
            "short_borrow_ann_bps_proxy": 50.0,
            "borrow_status": "unverified_flat_proxy",
        },
    )
    smoke_ledger = ProspectivePaperLedger(smoke_dir, fm)
    mh = smoke_ledger.initialize()
    smoke_batch = DailyPredictionBatch(
        trade_date=date(2026, 12, 2),
        manifest_hash=mh,
        model_version=fm.model_version,
        checkpoint_sha256=next(iter(fm.checkpoint_hashes.values())),
        feature_schema_version=fm.feature_schema_version,
        universe_selection_version=fm.universe_selection_version,
        signal_data_cutoff_utc=datetime(2026, 12, 1, 21, 0, tzinfo=UTC),
        prediction_generated_utc=datetime(2026, 12, 1, 22, 10, tzinfo=UTC),
        n_universe_eligible=1000,
        n_predictions_recorded=1000,
        predictions_artifact_path="smoke_preds_20261202.parquet",
        predictions_artifact_sha256=hashlib.sha256(b"smoke_preds").hexdigest(),
    )
    smoke_dec = DailyDecisionRecord(
        trade_date=date(2026, 12, 2),
        manifest_hash=mh,
        model_version=fm.model_version,
        checkpoint_sha256=next(iter(fm.checkpoint_hashes.values())),
        feature_schema_version=fm.feature_schema_version,
        universe_selection_version=fm.universe_selection_version,
        signal_data_cutoff_utc=datetime(2026, 12, 1, 21, 0, tzinfo=UTC),
        prediction_generated_utc=datetime(2026, 12, 1, 22, 10, tzinfo=UTC),
        portfolio_optimization_utc=datetime(2026, 12, 1, 22, 20, tzinfo=UTC),
        intended_entry_utc=datetime(2026, 12, 2, 14, 30, tzinfo=UTC),
        actual_open_reference_utc=datetime(2026, 12, 2, 14, 30, tzinfo=UTC),
        intended_exit_utc=datetime(2026, 12, 3, 14, 30, tzinfo=UTC),
        holding_period_sessions=1,
        actual_reference_open_source="NYSE_NASDAQ_OFFICIAL_OPEN_AUCTION",
        estimated_tc_bps_per_side=5.0,
        estimated_borrow_ann_bps=50.0,
        gross_exposure=1.80,
        net_exposure=0.0,
        one_way_turnover=0.08,
        n_long_positions=350,
        n_short_positions=350,
        holdings_artifact_path="smoke_holdings_20261202.parquet",
        holdings_artifact_sha256=hashlib.sha256(b"smoke_holdings").hexdigest(),
    )
    smoke_ledger.append_record(smoke_batch)
    smoke_ledger.append_record(smoke_dec)
    chain_ok, chain_n, chain_msg = smoke_ledger.verify_chain()

    # Save master consolidated JSON summary
    master_summary = {
        "pipeline_version": "phase0_remediation_v1",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "gate1_execution_bounds": exec_panels.interval_bounds,
        "gate1_coverage_audit": exec_panels.coverage_audit,
        "gate1_cross_stage_repair": cross_stage_audit_rows,
        "gate2_data_integrity": g2_summary,
        "gate3_universe_provenance": {
            "n_quarantined_securities": len(univ_audit.quarantined_ids),
            "oos_exclusion_counts": pit_excl_counts,
            "oos_strict_post_first_yr_counts": pit_strict_counts,
            "ticker_continuity": univ_audit.ticker_continuity,
            "delisting_retention": univ_audit.delisting_retention,
            "coverage_limitations": univ_audit.coverage_limitations,
            "strategy_impact": quarantine_impact_rows,
        },
        "gate4_live_macro": g4_summary,
        "gate6_smoke_ledger": {
            "manifest_hash": mh,
            "chain_valid": chain_ok,
            "n_records": chain_n,
            "status": chain_msg,
        },
    }
    (out_dir / "data_integrity_summary.json").write_text(
        json.dumps(master_summary, indent=2, default=str), encoding="utf-8"
    )

    # Print crisp console summary
    full_oos = comp_df[comp_df["Period_Type"] == "full_oos"][
        [
            "Strategy",
            "Execution_Convention",
            "Gross_Sharpe",
            "Net_Sharpe",
            "AllIn_Net_Sharpe",
            "CAGR_Net_Pct",
            "MDD_Net_Pct",
            "Daily_1Way_Turnover_Pct",
            "Missing_Position_Count_Interior",
        ]
    ]
    print("\n=== FULL OOS (2011-2024) EXECUTION-REALISTIC COMPARISON ===")
    print(full_oos.to_string(index=False))
    print(f"\n[Done] Phase 0 remediation artifacts written to {out_dir} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
