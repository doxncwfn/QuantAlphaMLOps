"""CRSP closing quote filtering and transparent Next-Open TCA scenario analysis (Phase 0 Gate 5).

Important data-limitation disclosures (never omit or weaken)
------------------------------------------------------------
1. **Closing vs. Opening Spreads:** CRSP ``BID``/``ASK`` fields are **4:00 PM ET
   closing quotes**, NOT 09:30 AM ET opening-auction spreads. Opening spreads
   and adverse selection are typically wider than closing quotes; closing
   spreads serve ONLY as a causal relative-liquidity proxy / lower-bound floor.
2. **No L1 Depth / Order-Book Data:** CRSP contains zero quote-size or order-
   book depth observations. Modeled Almgren-Chriss impact at ``$100M`` or
   ``$250M`` book sizes is an **unverified model extrapolation**, NOT an
   established capacity proof.
3. **Unverified Short-Borrow Fee Proxy:** The flat ``50 bps/year`` (or stress
   ``100 bps/year``) short-borrow rate is an unverified proxy; stock-level
   historical borrow fees (e.g., Markit / FIS Astec) are absent from
   ``russell1000.duckdb`` and remain an unresolved data gap.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from v27.backtest.execution import ExecutionConvention, backtest_execution_convention


@dataclass(frozen=True)
class TCAScenario:
    """Explicit transaction-cost & execution-stress scenario definition."""

    name: str
    description: str
    cost_mode: str  # "flat_bps" or "crsp_close_proxy_mult"
    flat_bps_per_side: float = 0.0
    close_spread_mult: float = 0.0
    fixed_fee_bps_per_side: float = 0.0
    impact_eta: float = 0.10
    book_size: float = 20_000_000.0
    short_borrow_ann: float = 0.0050
    borrow_status: str = "unverified_flat_proxy"
    spread_status: str = "flat_assumption"
    capacity_status: str = "baseline_20m_unverified_without_opening_depth"


DEFAULT_TCA_SCENARIOS: tuple[TCAScenario, ...] = (
    TCAScenario(
        name="S1_Optimistic_2bps_Linear_Ref",
        description="Legacy optimistic 2 bps/side linear TC only (0 impact, 0 borrow); understates realistic opening costs.",
        cost_mode="flat_bps",
        flat_bps_per_side=2.0,
        impact_eta=0.0,
        book_size=20_000_000.0,
        short_borrow_ann=0.0,
        borrow_status="omitted_optimistic_reference",
        spread_status="flat_2bps_optimistic_reference",
        capacity_status="zero_impact_reference_only",
    ),
    TCAScenario(
        name="S2_Baseline_5bps_AllIn_20M",
        description="Canonical Phase 0 baseline: 5 bps/side linear + sqrt impact (eta=0.10, $20M) + 50 bps/yr borrow proxy.",
        cost_mode="flat_bps",
        flat_bps_per_side=5.0,
        impact_eta=0.10,
        book_size=20_000_000.0,
        short_borrow_ann=0.0050,
        borrow_status="unverified_flat_50bps_proxy",
        spread_status="flat_5bps_proxy",
        capacity_status="modeled_20m_unverified_no_l1_depth",
    ),
    TCAScenario(
        name="S3_CRSP_CloseFloor_1.0x_20M",
        description="Causal (t-1) valid CRSP closing half-spread x 1.0 + 0.5 bps fee + sqrt impact ($20M) + 50 bps/yr borrow proxy. Closing floor only, NOT opening spread.",
        cost_mode="crsp_close_proxy_mult",
        close_spread_mult=1.0,
        fixed_fee_bps_per_side=0.5,
        impact_eta=0.10,
        book_size=20_000_000.0,
        short_borrow_ann=0.0050,
        borrow_status="unverified_flat_50bps_proxy",
        spread_status="crsp_4pm_closing_half_spread_floor_NOT_opening_spread",
        capacity_status="modeled_20m_unverified_no_l1_depth",
    ),
    TCAScenario(
        name="S4_OpenStress_2.0x_CloseSpread_20M",
        description="Opening-auction stress: causal CRSP closing half-spread x 2.0 + 1.0 bps fee + sqrt impact (eta=0.10, $20M) + 50 bps/yr borrow proxy.",
        cost_mode="crsp_close_proxy_mult",
        close_spread_mult=2.0,
        fixed_fee_bps_per_side=1.0,
        impact_eta=0.10,
        book_size=20_000_000.0,
        short_borrow_ann=0.0050,
        borrow_status="unverified_flat_50bps_proxy",
        spread_status="stress_2x_crsp_closing_half_spread_scenario",
        capacity_status="modeled_20m_unverified_no_l1_depth",
    ),
    TCAScenario(
        name="S5_OpenStress_3.0x_CloseSpread_100bpsBorrow_20M",
        description="Severe opening & borrow stress: causal CRSP closing half-spread x 3.0 + 1.5 bps fee + sqrt impact (eta=0.15, $20M) + 100 bps/yr borrow stress proxy.",
        cost_mode="crsp_close_proxy_mult",
        close_spread_mult=3.0,
        fixed_fee_bps_per_side=1.5,
        impact_eta=0.15,
        book_size=20_000_000.0,
        short_borrow_ann=0.0100,
        borrow_status="unverified_stress_100bps_proxy",
        spread_status="stress_3x_crsp_closing_half_spread_scenario",
        capacity_status="modeled_20m_unverified_no_l1_depth",
    ),
    TCAScenario(
        name="S6_Modeled_100M_Unverified_Extrapolation",
        description="Sensitivity ONLY: 5 bps/side + sqrt impact (eta=0.10, $100M) + 50 bps/yr borrow proxy. NOT established capacity (no L1 depth).",
        cost_mode="flat_bps",
        flat_bps_per_side=5.0,
        impact_eta=0.10,
        book_size=100_000_000.0,
        short_borrow_ann=0.0050,
        borrow_status="unverified_flat_50bps_proxy",
        spread_status="flat_5bps_proxy",
        capacity_status="UNVERIFIED_MODEL_EXTRAPOLATION_NO_L1_DEPTH",
    ),
    TCAScenario(
        name="S7_Modeled_250M_Unverified_Extrapolation",
        description="Sensitivity ONLY: 5 bps/side + sqrt impact (eta=0.10, $250M) + 50 bps/yr borrow proxy. NOT established capacity (no L1 depth).",
        cost_mode="flat_bps",
        flat_bps_per_side=5.0,
        impact_eta=0.10,
        book_size=250_000_000.0,
        short_borrow_ann=0.0050,
        borrow_status="unverified_flat_50bps_proxy",
        spread_status="flat_5bps_proxy",
        capacity_status="UNVERIFIED_MODEL_EXTRAPOLATION_NO_L1_DEPTH",
    ),
)


def classify_crsp_quotes(
    bid: np.ndarray,
    ask: np.ndarray,
    extreme_full_spread_bps: float = 500.0,
) -> dict[str, np.ndarray]:
    """Filter raw CRSP BID/ASK quotes and compute valid full/half spreads in bps.

    Rejects null, non-positive, locked (``BID == ASK``), and crossed
    (``BID > ASK``) quotes. Flags extreme spreads (``> extreme_full_spread_bps``)
    explicitly rather than silently clipping them.
    """
    b = np.asarray(bid, dtype=np.float64)
    a = np.asarray(ask, dtype=np.float64)
    is_null = (~np.isfinite(b)) | (~np.isfinite(a))
    is_nonpos = (~is_null) & ((b <= 0.0) | (a <= 0.0))
    is_locked = (~is_null) & (~is_nonpos) & (a == b)
    is_crossed = (~is_null) & (~is_nonpos) & (a < b)
    is_valid = (~is_null) & (~is_nonpos) & (a > b)

    mid = np.where(is_valid, 0.5 * (a + b), np.nan)
    full_bps = np.where(is_valid & (mid > 0.0), (a - b) / mid * 1e4, np.nan)
    half_bps = 0.5 * full_bps
    is_extreme = is_valid & (full_bps > extreme_full_spread_bps)

    return {
        "is_null": is_null,
        "is_nonpositive": is_nonpos,
        "is_locked": is_locked,
        "is_crossed": is_crossed,
        "is_valid": is_valid,
        "is_extreme": is_extreme,
        "full_spread_bps": full_bps,
        "half_spread_bps": half_bps,
    }


def build_causal_crsp_half_spread_panel(
    warehouse_path: Path,
    dates: pd.DatetimeIndex,
    security_ids: np.ndarray,
    fallback_half_spread_bps: float = 2.5,
    max_half_spread_bps: float = 100.0,
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Build strictly causal ``t-1`` CRSP closing half-spread (bps) matrix & quality tables.

    At trading date ``t``, the half-spread proxy uses the most recent valid
    filtered CRSP closing quote observed on or before ``Close[t-1]`` (shifted by
    1 trading day, forward-filled up to 5 trading days for transient missing
    quotes, then falling back to the cross-sectional causal median of day ``t-1``
    or ``fallback_half_spread_bps``).
    """
    import duckdb

    sec_arr = np.sort(np.unique(np.asarray(security_ids, dtype=np.int64)))
    d_min_int = int((dates[0] - pd.Timedelta(days=15)).strftime("%Y%m%d"))
    d_max_int = int(dates[-1].strftime("%Y%m%d"))

    con = duckdb.connect(str(warehouse_path), read_only=True)
    try:
        con.register("_tca_sids", pd.DataFrame({"security_id": sec_arr}))
        df_q = con.sql(
            f"""
            SELECT c.PERMNO::BIGINT AS security_id,
                   STRPTIME(CAST(c.date AS VARCHAR), '%Y%m%d')::DATE AS date,
                   c.EXCHCD::BIGINT AS exchcd,
                   c.BID::DOUBLE AS bid,
                   c.ASK::DOUBLE AS ask
            FROM bronze.crsp_daily c
            INNER JOIN _tca_sids s ON c.PERMNO = s.security_id
            WHERE c.date BETWEEN {d_min_int} AND {d_max_int}
            ORDER BY c.date, c.PERMNO
            """
        ).pl()
    finally:
        con.close()

    q_dates = pd.to_datetime(df_q["date"].to_numpy())
    q_sids = df_q["security_id"].to_numpy().astype(np.int64)
    q_exch = df_q["exchcd"].fill_null(-1).to_numpy().astype(np.int64)
    q_bid = df_q["bid"].fill_null(np.nan).to_numpy().astype(np.float64)
    q_ask = df_q["ask"].fill_null(np.nan).to_numpy().astype(np.float64)

    cls = classify_crsp_quotes(q_bid, q_ask)

    # Year-by-year & exchange quality audit summaries
    audit_df = pd.DataFrame(
        {
            "year": q_dates.year,
            "exchcd": q_exch,
            "is_valid": cls["is_valid"],
            "is_null": cls["is_null"],
            "is_nonpos": cls["is_nonpositive"],
            "is_locked": cls["is_locked"],
            "is_crossed": cls["is_crossed"],
            "is_extreme": cls["is_extreme"],
            "full_bps": cls["full_spread_bps"],
            "half_bps": cls["half_spread_bps"],
        }
    )

    def _agg_quality(grp_col: str) -> pd.DataFrame:
        rows = []
        for key, g in audit_df.groupby(grp_col):
            n = len(g)
            v = g.loc[g["is_valid"], "full_bps"]
            rows.append(
                {
                    grp_col: int(key),
                    "n_rows": int(n),
                    "valid_pct": round(100.0 * float(g["is_valid"].mean()), 3),
                    "null_pct": round(100.0 * float(g["is_null"].mean()), 3),
                    "locked_pct": round(100.0 * float(g["is_locked"].mean()), 3),
                    "crossed_pct": round(100.0 * float(g["is_crossed"].mean()), 3),
                    "extreme_gt500bps_pct": round(
                        100.0 * float(g["is_extreme"].mean()), 3
                    ),
                    "med_full_bps": round(float(v.median()), 2) if len(v) else np.nan,
                    "med_half_bps": round(float(v.median() * 0.5), 2)
                    if len(v)
                    else np.nan,
                    "p90_full_bps": round(float(v.quantile(0.90)), 2)
                    if len(v)
                    else np.nan,
                }
            )
        return pd.DataFrame(rows).sort_values(grp_col).reset_index(drop=True)

    by_year_df = _agg_quality("year")
    by_exch_df = _agg_quality("exchcd")

    # Scatter valid half-spreads onto full calendar including lookback days, then shift(1)
    all_dates = pd.DatetimeIndex(np.sort(q_dates.unique())).union(dates).sort_values()
    all_d = all_dates.to_numpy(dtype="datetime64[D]")
    r_idx = np.searchsorted(all_d, q_dates.to_numpy(dtype="datetime64[D]"))
    c_idx = np.searchsorted(sec_arr, q_sids)
    mat = np.full((len(all_dates), len(sec_arr)), np.nan, dtype=np.float64)
    mat[r_idx, c_idx] = np.clip(cls["half_spread_bps"], 0.0, max_half_spread_bps)

    # Strictly causal shift(1): date t receives closing quote from <= Close[t-1]
    df_mat = pd.DataFrame(mat, index=all_dates, columns=sec_arr)
    df_causal = df_mat.shift(1).ffill(limit=5).reindex(dates)
    row_med = df_causal.median(axis=1).fillna(fallback_half_spread_bps)
    arr_causal = df_causal.to_numpy(dtype=np.float64, copy=True)
    miss = ~np.isfinite(arr_causal)
    if miss.any():
        arr_causal[miss] = np.broadcast_to(
            row_med.to_numpy(dtype=np.float64)[:, None], arr_causal.shape
        )[miss]
    return arr_causal, by_year_df, by_exch_df


def evaluate_tca_scenarios(
    strategy_name: str,
    W: np.ndarray,
    ret_panel: np.ndarray,
    dates: pd.DatetimeIndex,
    convention: ExecutionConvention,
    adv20_np: np.ndarray,
    sigma_np: np.ndarray,
    rf_np: np.ndarray,
    causal_half_spread_bps: np.ndarray,
    warmup_days: int = 252,
    ann_days: float = 252.0,
    scenarios: tuple[TCAScenario, ...] = DEFAULT_TCA_SCENARIOS,
) -> pd.DataFrame:
    """Evaluate a weight panel across transparent Next-Open TCA stress scenarios."""
    rows: list[dict[str, Any]] = []
    sl = slice(warmup_days, None)

    for sc in scenarios:
        if sc.cost_mode == "flat_bps":
            cost_arg: float | np.ndarray = sc.flat_bps_per_side
            eff_med_bps = sc.flat_bps_per_side
        elif sc.cost_mode == "crsp_close_proxy_mult":
            cost_arg = (
                causal_half_spread_bps * sc.close_spread_mult
                + sc.fixed_fee_bps_per_side
            )
            eff_med_bps = float(np.nanmedian(cost_arg[sl]))
        else:
            raise ValueError(f"Unsupported cost_mode: {sc.cost_mode}")

        bt = backtest_execution_convention(
            W=W,
            ret_panel=ret_panel,
            dates=dates,
            convention=convention,
            cost_bps=cost_arg,
            adv20_np=adv20_np,
            sigma_np=sigma_np,
            rf_np=rf_np,
            book_size=sc.book_size,
            short_borrow_ann=sc.short_borrow_ann,
            impact_eta=sc.impact_eta,
            ann_days=ann_days,
        )
        r_g = bt["gross"].iloc[sl].dropna()
        r_n = bt["net"].iloc[sl].dropna()
        r_a = bt["net_allin"].iloc[sl].dropna()

        def _sh(s: pd.Series) -> float:
            sd = float(s.std(ddof=1))
            return float(s.mean() / sd * np.sqrt(ann_days)) if sd > 1e-12 else 0.0

        nav_a = (1.0 + r_a.clip(lower=-0.95)).cumprod()
        n_yrs = len(r_a) / ann_days
        cagr_a = float((nav_a.iloc[-1] ** (1.0 / max(n_yrs, 1e-6)) - 1.0) * 100.0)
        dd_a = float(-(nav_a / np.maximum(nav_a.cummax(), 1.0) - 1.0).min() * 100.0)

        rows.append(
            {
                "Strategy": strategy_name,
                "Execution_Convention": convention,
                "Scenario": sc.name,
                "Book_Size_USD": int(sc.book_size),
                "Median_PerSide_Cost_Bps": round(eff_med_bps, 2),
                "Impact_Eta": sc.impact_eta,
                "Borrow_Ann_Bps": round(sc.short_borrow_ann * 1e4, 1),
                "Gross_Sharpe": round(_sh(r_g), 3),
                "Net_Linear_Sharpe": round(_sh(r_n), 3),
                "AllIn_Net_Sharpe": round(_sh(r_a), 3),
                "AllIn_CAGR_Pct": round(cagr_a, 2),
                "AllIn_MDD_Pct": round(dd_a, 2),
                "TC_Ann_Pct": round(float(bt["tc"].iloc[sl].dropna().mean() * ann_days * 100.0), 2),
                "Impact_Ann_Pct": round(float(bt["impact"].iloc[sl].dropna().mean() * ann_days * 100.0), 2),
                "Borrow_Ann_Pct": round(float(bt["borrow"].iloc[sl].dropna().mean() * ann_days * 100.0), 2),
                "Spread_Status": sc.spread_status,
                "Borrow_Status": sc.borrow_status,
                "Capacity_Status": sc.capacity_status,
            }
        )
    return pd.DataFrame(rows)
