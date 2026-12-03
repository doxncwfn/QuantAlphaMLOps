"""Live-available point-in-time local equity macro factor proxies (Phase 0 Gate 4).

Replaces unavailable daily Ken French FF6 inputs in the live/deployable inference
path with strictly causal factor proxies constructed EXCLUSIVELY from the local
point-in-time equity panel through ``Close[t-1]``.

Design invariants
-----------------
1. **Zero FF6 dependency in live path:** ``silver.market_factor`` (Ken French
   daily FF6, subject to monthly real-world publication lag) is NEVER read by
   this module; it remains isolated for offline historical attribution only.
2. **No unsupported fundamental labels:** Does NOT fabricate Value (HML),
   Profitability (RMW), or Investment (CMA) factors without PIT accounting data.
3. **Strict causal timing (verified by mutation test):**
   - Factor portfolio weights on trading day ``s`` use ONLY characteristics
     observed at ``Close[s-1]`` across securities active in the PIT universe
     on day ``s`` (``mem[s]`` determined from ``<= s-1``).
   - Daily factor returns realized through ``Close[s]`` are shifted by 1 trading
     day before entering the decision-date ``t = s + 1`` macro state tensor
     ``M_live_pit[t]``.
   - Expanding z-score mean and std are shifted by an additional 1 day
     (``expanding(min_periods=60).mean().shift(1)``) so day ``t`` standardization
     never sees day ``t`` or any future observation.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

LIVE_MACRO_FACTOR_SPEC: dict[str, Any] = {
    "spec_version": "pit_local_macro_proxies_v1",
    "source": "local_pit_equity_panel_only",
    "uses_ken_french_ff6": False,
    "uses_fundamental_accounting_labels": False,
    "signal_cutoff": "Close[t-1]",
    "earliest_execution": "Open[t]",
    "rebalancing_frequency": "daily_causal_lag1_ranks",
    "weighting_scheme": {
        "mkt_ew": "Equal-weighted daily total return across PIT-eligible active securities",
        "mkt_dvw": "Lagged 20d dollar-volume-weighted daily total return across PIT-eligible securities",
        "size_proxy": "Dollar-neutral equal-weighted bottom-30% minus top-30% by lagged PIT size proxy (log market cap = log(close * shrout), fallback log_dv_20)",
        "mom_proxy": "Dollar-neutral equal-weighted top-30% minus bottom-30% by lagged total-return skip-month momentum (mom_252_20)",
        "lowvol_proxy": "Dollar-neutral equal-weighted bottom-30% minus top-30% by lagged 60d realized vol (vol_60)",
        "liq_proxy": "Dollar-neutral equal-weighted top-30% (illiquid) minus bottom-30% (liquid) by lagged 20d Amihud illiquidity",
        "cs_disp": "Cross-sectional standard deviation of PIT-eligible daily total returns",
        "cs_iqr": "Cross-sectional interquartile range (75th - 25th pct) of PIT-eligible daily total returns",
        "sector_ew_returns": "Equal-weighted daily total return for each of the 12 PIT SIC sectors (from SCD2 silver.security_history)",
        "sector_disp": "Cross-sectional standard deviation across the 12 PIT sector daily returns",
    },
    "lag_and_normalization": {
        "portfolio_formation_lag": "1 trading day (weights from Close[s-1], returns realized on day s)",
        "feature_availability_lag": "1 trading day (rolling summaries through Close[t-1] via shift(1))",
        "rolling_windows": [1, 5, 20, 60],
        "normalization": "Causal expanding z-score (min_periods=60, shifted by 1 day, clipped to [-5, 5], pre-warmup filled with 0.0)",
    },
    "caveat": (
        "These are locally constructed equity factor proxies from the Russell-master-constrained "
        "PIT panel, NOT exact reproductions of Fama-French factors. Do NOT substitute them directly "
        "into frozen S2_v1 checkpoints trained on Ken French FF6; a retrained model using this "
        "specification is a separate controlled experiment."
    ),
}


@dataclass
class LivePITMacroBundle:
    """Daily local PIT factor return series and causal normalized macro state tensor."""

    dates: pd.DatetimeIndex
    daily_factors: pd.DataFrame
    sector_returns: pd.DataFrame
    macro_features_df: pd.DataFrame
    macro_tensor: np.ndarray
    feature_names: list[str]
    spec: dict[str, Any]


def _long_short_quantile_factor(
    ret_mat: np.ndarray,
    char_lag1: np.ndarray,
    mem_mat: np.ndarray,
    long_high: bool = True,
    q: float = 0.30,
    min_names_per_leg: int = 10,
) -> np.ndarray:
    """Compute strictly causal daily long-short factor proxy using t-1 characteristics."""
    T, _N = ret_mat.shape
    out = np.full(T, np.nan, dtype=np.float64)
    for t in range(T):
        ok = mem_mat[t] & np.isfinite(ret_mat[t]) & np.isfinite(char_lag1[t])
        n_ok = int(ok.sum())
        if n_ok < 2 * min_names_per_leg:
            continue
        c = char_lag1[t, ok]
        r = ret_mat[t, ok]
        lo_thr = float(np.quantile(c, q))
        hi_thr = float(np.quantile(c, 1.0 - q))
        hi_m = c >= hi_thr
        lo_m = c <= lo_thr
        if int(hi_m.sum()) < min_names_per_leg or int(lo_m.sum()) < min_names_per_leg:
            continue
        r_hi = float(np.mean(r[hi_m]))
        r_lo = float(np.mean(r[lo_m]))
        out[t] = (r_hi - r_lo) if long_high else (r_lo - r_hi)
    return out


def build_live_pit_macro_proxies(
    dates: pd.DatetimeIndex,
    ret_total_mat: np.ndarray,
    mem_mat: np.ndarray,
    size_char_mat: np.ndarray,
    mom_char_mat: np.ndarray,
    vol_char_mat: np.ndarray,
    illiq_char_mat: np.ndarray,
    dv20_mat: np.ndarray,
    sectors_2d: np.ndarray,
    sector_names: Sequence[str] | None = None,
    windows: Sequence[int] = (1, 5, 20, 60),
    z_min_periods: int = 60,
    clip_z: float = 5.0,
) -> LivePITMacroBundle:
    """Build strictly causal local PIT equity factor proxies and normalized macro features.

    All input characteristic matrices (``size_char_mat``, ``mom_char_mat``,
    ``vol_char_mat``, ``illiq_char_mat``, ``dv20_mat``) represent values observed
    at ``Close[t]``. Internally this function lags EVERY characteristic by 1
    trading day (``[t-1]``) before forming day-``t`` factor returns, and then
    shifts ALL daily factor summaries by 1 trading day before creating decision-
    date ``t`` macro features (so signal generation after ``Close[t-1]`` uses
    only data through ``Close[t-1]``).
    """
    T, N = ret_total_mat.shape
    R = np.asarray(ret_total_mat, dtype=np.float64)
    M = np.asarray(mem_mat, dtype=bool)
    if M.shape != (T, N):
        raise ValueError(f"mem_mat shape {M.shape} != ret_total_mat shape {(T, N)}")

    def _lag1(arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float64)
        out = np.full_like(a, np.nan)
        if T > 1:
            out[1:] = a[:-1]
        return out

    size_l1 = _lag1(size_char_mat)
    mom_l1 = _lag1(mom_char_mat)
    vol_l1 = _lag1(vol_char_mat)
    illiq_l1 = _lag1(illiq_char_mat)
    dv20_l1 = _lag1(dv20_mat)

    # Market equal-weight, dollar-volume-weight, cross-sectional dispersion & IQR
    mkt_ew = np.full(T, np.nan, dtype=np.float64)
    mkt_dvw = np.full(T, np.nan, dtype=np.float64)
    cs_disp = np.full(T, np.nan, dtype=np.float64)
    cs_iqr = np.full(T, np.nan, dtype=np.float64)
    for t in range(T):
        ok = M[t] & np.isfinite(R[t])
        if int(ok.sum()) >= 20:
            rt = R[t, ok]
            mkt_ew[t] = float(np.mean(rt))
            cs_disp[t] = float(np.std(rt, ddof=1))
            q75, q25 = np.quantile(rt, [0.75, 0.25])
            cs_iqr[t] = float(q75 - q25)
            ok_dv = ok & np.isfinite(dv20_l1[t]) & (dv20_l1[t] > 0.0)
            if int(ok_dv.sum()) >= 20:
                w = dv20_l1[t, ok_dv]
                w_sum = float(w.sum())
                if w_sum > 0.0:
                    mkt_dvw[t] = float(np.dot(w, R[t, ok_dv]) / w_sum)

    # Local style factor proxies (strictly formed on t-1 characteristics)
    size_proxy = _long_short_quantile_factor(R, size_l1, M, long_high=False)
    mom_proxy = _long_short_quantile_factor(R, mom_l1, M, long_high=True)
    lowvol_proxy = _long_short_quantile_factor(R, vol_l1, M, long_high=False)
    liq_proxy = _long_short_quantile_factor(R, illiq_l1, M, long_high=True)

    # PIT Sector daily equal-weighted returns (12 SIC buckets)
    sec_arr = np.asarray(sectors_2d)
    if sec_arr.ndim == 1:
        sec_arr = np.broadcast_to(sec_arr[None, :], (T, N))
    uniq_secs = (
        list(sector_names)
        if sector_names is not None
        else sorted({str(x) for x in np.unique(sec_arr)})
    )
    sec_cols: dict[str, np.ndarray] = {}
    for s_name in uniq_secs:
        sr = np.full(T, np.nan, dtype=np.float64)
        s_mask = M & (sec_arr == s_name) & np.isfinite(R)
        cnt = s_mask.sum(axis=1)
        valid_d = cnt >= 3
        if valid_d.any():
            r_sum = np.where(s_mask, R, 0.0).sum(axis=1)
            sr[valid_d] = r_sum[valid_d] / cnt[valid_d]
        sec_cols[f"sec_{s_name}"] = sr
    sector_df = pd.DataFrame(sec_cols, index=dates)
    sector_disp = sector_df.std(axis=1, ddof=1).to_numpy(dtype=np.float64)

    daily_factors = pd.DataFrame(
        {
            "mkt_ew": mkt_ew,
            "mkt_dvw": mkt_dvw,
            "size_proxy": size_proxy,
            "mom_proxy": mom_proxy,
            "lowvol_proxy": lowvol_proxy,
            "liq_proxy": liq_proxy,
            "cs_disp": cs_disp,
            "cs_iqr": cs_iqr,
            "sector_disp": sector_disp,
        },
        index=dates,
    )

    # Build multi-window causal rolling summaries (strictly shifted by 1 trading day
    # so row t sees ONLY realized returns through Close[t-1])
    base_for_roll = pd.concat(
        [
            daily_factors[
                [
                    "mkt_ew",
                    "mkt_dvw",
                    "size_proxy",
                    "mom_proxy",
                    "lowvol_proxy",
                    "liq_proxy",
                    "cs_disp",
                    "sector_disp",
                ]
            ],
            sector_df,
        ],
        axis=1,
    )
    roll_frames = [
        base_for_roll.rolling(int(w), min_periods=int(w))
        .mean()
        .shift(1)
        .add_suffix(f"_w{int(w)}")
        for w in windows
    ]
    merged = pd.concat(roll_frames, axis=1)

    # Strictly causal expanding standardization (mean & std lagged an extra day)
    mu = merged.expanding(min_periods=z_min_periods).mean().shift(1)
    sd = merged.expanding(min_periods=z_min_periods).std(ddof=1).shift(1)
    z_df = ((merged - mu) / (sd + 1e-8)).clip(-clip_z, clip_z).fillna(0.0)

    return LivePITMacroBundle(
        dates=dates,
        daily_factors=daily_factors,
        sector_returns=sector_df,
        macro_features_df=z_df,
        macro_tensor=z_df.to_numpy(dtype=np.float32),
        feature_names=list(z_df.columns),
        spec=LIVE_MACRO_FACTOR_SPEC,
    )


def verify_live_macro_causality(
    dates: pd.DatetimeIndex,
    ret_total_mat: np.ndarray,
    mem_mat: np.ndarray,
    size_char_mat: np.ndarray,
    mom_char_mat: np.ndarray,
    vol_char_mat: np.ndarray,
    illiq_char_mat: np.ndarray,
    dv20_mat: np.ndarray,
    sectors_2d: np.ndarray,
    cutoff_idx: int,
    windows: Sequence[int] = (1, 5, 20),
    z_min_periods: int = 20,
) -> float:
    """Perturb ALL inputs on ``t >= cutoff_idx`` and return max abs diff at ``t <= cutoff_idx``.

    Returns ``0.0`` iff day ``cutoff_idx`` macro features are strictly invariant
    to same-day (``t == cutoff_idx``) and future (``t > cutoff_idx``) market data.
    """
    b1 = build_live_pit_macro_proxies(
        dates,
        ret_total_mat,
        mem_mat,
        size_char_mat,
        mom_char_mat,
        vol_char_mat,
        illiq_char_mat,
        dv20_mat,
        sectors_2d,
        windows=windows,
        z_min_periods=z_min_periods,
    )
    rng = np.random.default_rng(12345)
    r2 = ret_total_mat.copy()
    s2 = size_char_mat.copy()
    m2 = mom_char_mat.copy()
    v2 = vol_char_mat.copy()
    i2 = illiq_char_mat.copy()
    d2 = dv20_mat.copy()
    r2[cutoff_idx:] = rng.normal(0.05, 0.25, size=r2[cutoff_idx:].shape)
    s2[cutoff_idx:] += 5.0
    m2[cutoff_idx:] -= 3.0
    v2[cutoff_idx:] *= 4.0
    i2[cutoff_idx:] *= 10.0
    d2[cutoff_idx:] *= 0.1

    b2 = build_live_pit_macro_proxies(
        dates,
        r2,
        mem_mat,
        s2,
        m2,
        v2,
        i2,
        d2,
        sectors_2d,
        windows=windows,
        z_min_periods=z_min_periods,
    )
    diff = np.abs(b1.macro_tensor[: cutoff_idx + 1] - b2.macro_tensor[: cutoff_idx + 1])
    return float(np.max(diff))
