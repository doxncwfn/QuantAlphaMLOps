"""Performance statistics shared by the strategies and the executor: ports of v27's backtest/metrics.py (BM),
backtest/statistics.py (BS) and `newey_west_ols` (explainability/factor_exposure.py, FE:16-33); notes-p3 §6, §1.3.
Hiếu's notebook `brain_stats` is here too, as `brain_stats_hieu` (notes-p3 §8).

Ported op for op (same pandas reductions, same numpy calls, same expression order), so the values are bit-equal on
CPU. v27 rounds its table rows (BM:178-219, BS:214-348); `full_metrics_row` keeps the leaderboard values unrounded
and `round_metrics_row` reproduces v27's rounding. The other table rows are returned rounded, as v27 writes them.

Which entries a table covers (v27's "top names", the cost-resilient focus list) and the benchmarks they are tested
against are strategy recipes: they stay in the strategy files. The rows here take the series they need.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from qam.common.types import PortfolioInputs
from qam.portfolio.allocation import WARMUP
from qam.portfolio.simulator import ANN_DAYS

HAC_LAGS = 5  # parity: BM:128, BS:22, BS:308, Bartlett/Newey-West lags of every HAC estimate
HAC_MIN_OBS = 20  # parity: BM:18, lo_hac_sharpe is 0 on fewer observations (a sample size, not a cross-section)
BOOT_DRAWS = 1000  # parity: BS:212, CRR:238
BOOT_BLOCK = 21  # parity: BS:212, CRR:238, circular block length in days
BOOT_SEED = 42  # parity: BS:212, CRR:238, np.random.default_rng(seed)
BASELINE_COST_BPS = 2.0  # parity: BM:102, v27's portfolio.baseline_cost_bps (the Net2 Sharpe and legacy NetSh)
_SHARPE_EPS = 1e-12  # parity: BM:125-127, BS:119, std floor of every plain Sharpe
_NAV_FLOOR = -0.95  # parity: BM:39, 116, BS:77, a day's loss is clipped here before compounding
_NAV_CAP = 5.0  # parity: BM:39, BS:77
_UNDERWATER_EPS = 1e-9  # parity: BM:44
_HAC_VAR_EPS = 1e-16  # parity: BM:28
_HAC_DENOM_MIN = 0.25  # parity: BM:32, floor on 1 + 2·Σ w_k ρ_k
_LEGACY_TURN_MIN = 0.125  # parity: BM:76, Fitness divides by max(turnover, 0.125)
_CALMAR_DD_MIN = 1e-4  # parity: BM:135
_EFFN_EPS = 1e-12  # parity: BM:162, rows with Σw² at most this are skipped
_BETA_FILL = 1.0  # parity: BM:165, a NaN beta counts as 1
_LW_VAR_MIN = 1e-16  # parity: BS:30
_LW_SE_MIN = 1e-18  # parity: BS:47
_NW_EPS = 1e-18  # parity: FE:29, 32
_FOLD_MIN_DAYS = 10  # parity: BS:276, a fold's Sharpe needs more days than this
_ALLOC_MIN_W = 1e-4  # parity: BS:338, a schedule column is summarized when its OOS max exceeds this
_HIEU_ANN = 252  # parity: NB brain_stats, np.sqrt(252)
_HIEU_COST_BPS = 2  # parity: NB PLOT_COST_BPS
_HIEU_LEG_EPS = 1e-12  # parity: NB brain_stats, |w| above this counts as a long / short name

BENCH_NAME = "Bench_EW_Russell1000"  # BS:153
BENCH_GROUP = "Benchmark"  # BS:154
FF6_COLUMNS = ("mktrf", "smb", "hml", "rmw", "cma", "umd")  # BS:290-299, the regressors after the intercept
FF6_NAMES = ("Alpha_Ann(%)", "MKT", "SMB", "HML", "RMW", "CMA", "MOM")  # BS:301

# v27's rounding of the leaderboard row (BM:178-219): digits per column; the others are not rounded.
METRICS_DIGITS: dict[str, int] = {
    "CumRet(%)": 2, "CAGR(%)": 2, "AnnRet(%)": 2, "AnnVol(%)": 2,
    "Gross_Sharpe": 3, "Net2_Sharpe": 3, "AllIn_Sharpe": 3, "HAC_Sharpe": 3, "AC1": 3, "Sortino": 3, "Calmar": 3,
    "Omega": 3, "IR_vs_EW": 3, "IR_vs_BestInd": 3, "Comp_MaxDD(%)": 2, "UlcerIdx": 2,
    "PosMonths(%)": 1, "PosYears(%)": 1, "VaR95(%)": 3, "VaR99(%)": 3, "CVaR95(%)": 3, "CVaR99(%)": 3,
    "Skew": 3, "ExKurt": 2, "Worst5d(%)": 2, "Worst20d(%)": 2, "AvgGross": 3, "AvgNet": 3,
    "DailyTurn(%)": 2, "AnnTurn_1Way(%)": 1, "TC_Ann(%)": 2, "Borrow_Ann(%)": 2,
    "EffN_Stock": 1, "Port_Beta60": 3, "Alloc_TO_Ann(%)": 1,
}  # fmt: skip
_NAN_IF_NOT_FINITE = ("EffN_Stock", "Port_Beta60")  # BM:215-216 write NaN instead of rounding a non-finite value


# --- primitives (BM:14-89, BS:21-89, FE:16-33) ---


def sharpe(s: pd.Series, ann_days: float = ANN_DAYS) -> float:
    """Annualized Sharpe `mean / (std(ddof=1) + 1e-12) · √ann` with pandas' NaN-skipping reductions (BS:117-121)."""
    return float(s.mean() / (s.std(ddof=1) + _SHARPE_EPS) * math.sqrt(ann_days))


def positive_period_pct(r: pd.Series, freq: str) -> float:
    """Share (%) of calendar periods (`"ME"` months, `"YE"` years) with a positive compounded return (BM:122-123,
    199-200). `r` must be on a DatetimeIndex."""
    period = (1.0 + r).resample(freq).prod() - 1.0
    return float((period > 0).mean() * 100.0)


def lo_hac_sharpe(r: pd.Series, ann_days: float = ANN_DAYS, max_lag: int = HAC_LAGS) -> float:
    """Lo (2002) autocorrelation-adjusted annualized Sharpe of the non-NaN values (BM:14-33); 0 on fewer than 20
    observations or a flat series."""
    arr = r.dropna().to_numpy(dtype=np.float64)
    n = len(arr)
    if n < HAC_MIN_OBS:
        return 0.0
    mu = float(arr.mean())
    sd = float(arr.std(ddof=1))
    if sd < _SHARPE_EPS:
        return 0.0
    sr_1d = mu / sd
    rho_sum = 0.0
    x = arr - mu
    var = float(np.dot(x, x))
    if var > _HAC_VAR_EPS:
        for k in range(1, max_lag + 1):
            rk = float(np.dot(x[k:], x[:-k]) / var)
            rho_sum += (1.0 - k / (max_lag + 1.0)) * rk
    denom = math.sqrt(max(1.0 + 2.0 * rho_sum, _HAC_DENOM_MIN))
    return float((sr_1d * math.sqrt(ann_days)) / denom)


def compounded_dd_episodes(r: pd.Series) -> dict[str, float]:
    """Drawdowns of the compounded NAV of the non-NaN returns (clipped to [-0.95, 5], high-water mark floored at 1):
    max drawdown (%), longest underwater run and longest trough-to-end-of-run recovery (days), Ulcer index
    (BM:36-63). A run still underwater at the end counts to the last day."""
    arr = r.dropna().to_numpy(dtype=np.float64)
    nav = np.cumprod(1.0 + np.clip(arr, _NAV_FLOOR, _NAV_CAP))
    hwm = np.maximum.accumulate(np.maximum(nav, 1.0))
    dd = nav / hwm - 1.0
    mdd = float(-dd.min())
    ulcer = float(np.sqrt(np.mean((dd * 100.0) ** 2)))
    uw = dd < -_UNDERWATER_EPS
    durs, recs = [], []
    i, n = 0, len(dd)
    while i < n:
        if uw[i]:
            st = i
            while i < n and uw[i]:
                i += 1
            en = i
            tr = st + int(np.argmin(dd[st:en]))
            durs.append(en - st)
            recs.append(min(n, en) - tr)
        else:
            i += 1
    return {
        "Comp_MaxDD(%)": mdd * 100.0,
        "MaxDD_Dur(d)": float(max(durs)) if durs else 0.0,
        "MaxRecov(d)": float(max(recs)) if recs else 0.0,
        "UlcerIdx": ulcer,
    }


def compute_legacy_brain_stats(
    bt: Mapping[str, pd.Series], cost_bps: float = BASELINE_COST_BPS, ann_days: float = ANN_DAYS
) -> dict[str, float]:
    """WorldQuant BRAIN-style arithmetic stats of `bt["gross"]` and `bt["traded"]` (BM:66-89): Sharpe, turnover
    (half the mean traded, %), Fitness, return, arithmetic max drawdown of the cumulated sum, margin (bps) and the
    net Sharpe at `cost_bps`."""
    g = bt["gross"]
    tr = bt["traded"]
    net = g - tr * (cost_bps / 1e4)
    sh = float(g.mean() / (g.std() + _SHARPE_EPS) * math.sqrt(ann_days))
    ret = float(g.mean() * ann_days)
    turn = float(0.5 * tr.mean())
    fit = sh * math.sqrt(abs(ret) / max(turn, _LEGACY_TURN_MIN))
    cum = g.cumsum()
    dd = float((np.maximum(cum.cummax(), 0.0) - cum).max())
    mar = float(g.sum() / (tr.sum() + 1e-12) * 1e4)
    nsh = float(net.mean() / (net.std() + _SHARPE_EPS) * math.sqrt(ann_days))
    return {
        "Legacy_GrossSh": sh,
        "Legacy_Turn(%)": turn * 100.0,
        "Legacy_Fitness": fit,
        "Legacy_Ret(%)": ret * 100.0,
        "Legacy_ArithDD(%)": dd * 100.0,
        "Legacy_Margin(bps)": mar,
        f"Legacy_NetSh@{cost_bps:g}bps": nsh,
    }


def ledoit_wolf_sharpe_test(
    r_a: np.ndarray, r_b: np.ndarray, max_lag: int = HAC_LAGS, ann_days: float = ANN_DAYS
) -> tuple[float, float, float]:
    """Ledoit-Wolf (2008) test of Sharpe(r_a) - Sharpe(r_b) with population moments, the delta method and a
    Bartlett HAC covariance (BS:21-53). Returns (annualized difference, z, two-sided p)."""
    a = np.asarray(r_a, dtype=np.float64)
    b = np.asarray(r_b, dtype=np.float64)
    n = len(a)
    mu_a, mu_b = float(a.mean()), float(b.mean())
    s2_a, s2_b = float(np.mean(a**2)), float(np.mean(b**2))
    var_a, var_b = max(s2_a - mu_a**2, _LW_VAR_MIN), max(s2_b - mu_b**2, _LW_VAR_MIN)
    delta_1d = (mu_a / math.sqrt(var_a)) - (mu_b / math.sqrt(var_b))
    grad = np.array(
        [
            s2_a / (var_a**1.5),
            -s2_b / (var_b**1.5),
            -0.5 * mu_a / (var_a**1.5),
            0.5 * mu_b / (var_b**1.5),
        ],
        dtype=np.float64,
    )
    Y = np.column_stack([a - mu_a, b - mu_b, a**2 - s2_a, b**2 - s2_b])
    Psi = (Y.T @ Y) / n
    for lag in range(1, max_lag + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        G = (Y[lag:].T @ Y[:-lag]) / n
        Psi += w * (G + G.T)
    se_1d = math.sqrt(max(float(grad @ Psi @ grad) / n, _LW_SE_MIN))
    z = delta_1d / se_1d
    return (
        float(delta_1d * math.sqrt(ann_days)),
        float(z),
        float(2.0 * (1.0 - norm.cdf(abs(z)))),
    )


def circular_block_bootstrap(
    r: np.ndarray,
    n_boot: int = BOOT_DRAWS,
    block_len: int = BOOT_BLOCK,
    seed: int = BOOT_SEED,
    ann_days: float = ANN_DAYS,
) -> dict[str, float]:
    """Circular block bootstrap (BS:56-89): `n_boot` resamples of ceil(n / block_len) blocks with uniform starts
    from `np.random.default_rng(seed)` (one `integers` draw per resample, so the stream is v27's), each cut to n.
    Returns 95% percentile intervals of the Sharpe, CAGR (%) and compounded MaxDD (%), and P(Sharpe > 0) (%)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(r, dtype=np.float64)
    n = len(x)
    n_blocks = math.ceil(n / block_len)
    sh_b = np.empty(n_boot, dtype=np.float64)
    cagr_b = np.empty(n_boot, dtype=np.float64)
    mdd_b = np.empty(n_boot, dtype=np.float64)
    n_yrs = n / ann_days
    offsets = np.arange(block_len)[None, :]
    for b in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)[:, None]
        xb = x[(starts + offsets).ravel()[:n] % n]
        sh_b[b] = xb.mean() / (xb.std(ddof=1) + _SHARPE_EPS) * math.sqrt(ann_days)
        nav = np.cumprod(1.0 + np.clip(xb, _NAV_FLOOR, _NAV_CAP))
        cagr_b[b] = (nav[-1] ** (1.0 / n_yrs) - 1.0) * 100.0
        hwm = np.maximum.accumulate(np.maximum(nav, 1.0))
        mdd_b[b] = -(nav / hwm - 1.0).min() * 100.0
    return {
        "Sh_CI_Lo": float(np.percentile(sh_b, 2.5)),
        "Sh_CI_Hi": float(np.percentile(sh_b, 97.5)),
        "P_Sh_gt_0(%)": float((sh_b > 0).mean() * 100.0),
        "CAGR_CI_Lo": float(np.percentile(cagr_b, 2.5)),
        "CAGR_CI_Hi": float(np.percentile(cagr_b, 97.5)),
        "MDD_CI_Lo": float(np.percentile(mdd_b, 2.5)),
        "MDD_CI_Hi": float(np.percentile(mdd_b, 97.5)),
    }


def newey_west_ols(y: np.ndarray, X: np.ndarray, max_lag: int = HAC_LAGS) -> dict[str, Any]:
    """OLS of y on X (X carries its own intercept column) through `pinv`, with a Newey-West HAC covariance
    (FE:16-33). A zero regressor column gets beta 0 and the 1e-18 variance floor. Returns beta, se, tstat, r2."""
    n, _ = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    Xe = X * resid[:, None]
    S = (Xe.T @ Xe) / n
    for lag in range(1, max_lag + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        G = (Xe[lag:].T @ Xe[:-lag]) / n
        S += w * (G + G.T)
    cov_b = n * (XtX_inv @ S @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(cov_b), _NW_EPS))
    tstat = beta / se
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid**2)) / max(ss_tot, _NW_EPS)
    return {"beta": beta, "se": se, "tstat": tstat, "r2": r2}


# --- the leaderboard row (BM:92-219) ---


def _book(W: np.ndarray | pd.DataFrame | None) -> np.ndarray | None:
    # A DataFrame built with copy=False hands back its array in the same memory layout, which decides the bits of
    # the row sums below (notes-p3 §9.2).
    return W.to_numpy() if isinstance(W, pd.DataFrame) else W


def full_metrics_row(
    name: str,
    group: str,
    bt: Mapping[str, pd.Series],
    W: np.ndarray | pd.DataFrame | None,
    sched: pd.DataFrame | None,
    inp: PortfolioInputs,
    best_ind_ret: pd.Series,
    warmup: int = WARMUP,
    ann_days: float = ANN_DAYS,
    cost_bps: float = BASELINE_COST_BPS,
) -> dict[str, Any]:
    """v27's leaderboard row of one sleeve on the OOS rows `[warmup:]` (BM:92-219), before rounding: return, risk,
    tail, turnover and exposure statistics of its simulator series `bt`, weights `W` (v27's memory layout; None for
    the benchmark) and allocation schedule. `best_ind_ret` is the net series of the best individual candidate (the
    IR_vs_BestInd reference). Durations are ints, as v27 writes them; `round_metrics_row` gives v27's rounded row.
    """
    sl = slice(warmup, None)
    r = bt["net"].iloc[sl]
    r_ai = bt["net_allin"].iloc[sl]
    r_g = bt["gross"].iloc[sl]
    tr = bt["traded"].iloc[sl]
    idx = r.index

    ew_b = inp.ew_mkt_1d.reindex(idx).fillna(0.0)
    bi_b = best_ind_ret.reindex(idx).fillna(0.0)

    n_yrs = len(r) / ann_days
    nav = (1.0 + r.clip(lower=_NAV_FLOOR)).cumprod()
    cum_ret = float((nav.iloc[-1] - 1.0) * 100.0)
    cagr = float((nav.iloc[-1] ** (1.0 / n_yrs) - 1.0) * 100.0)
    ann_ret = float(r.mean() * ann_days * 100.0)
    ann_vol = float(r.std(ddof=1) * math.sqrt(ann_days) * 100.0)

    gross_sh = sharpe(r_g, ann_days)
    net_sh = sharpe(r, ann_days)
    allin_sh = sharpe(r_ai, ann_days)
    hac_sh = lo_hac_sharpe(r, ann_days, max_lag=HAC_LAGS)
    ac1 = float(r.autocorr(lag=1))
    down = r[r < 0]
    down_sd_ann = math.sqrt(float((down**2).mean()) * ann_days) if len(down) else 1e-12
    sortino = float((r.mean() * ann_days) / (down_sd_ann + 1e-12))

    dd_info = compounded_dd_episodes(r)
    calmar = float((cagr / 100.0) / max(dd_info["Comp_MaxDD(%)"] / 100.0, _CALMAR_DD_MIN))
    act_ew = r - ew_b
    ir_ew = sharpe(act_ew, ann_days)
    act_bi = r - bi_b
    ir_bi = sharpe(act_bi, ann_days)
    omega = float(r[r > 0].sum() / max(float(-r[r < 0].sum()), 1e-12))

    var95 = float(r.quantile(0.05) * 100.0)
    var99 = float(r.quantile(0.01) * 100.0)
    cvar95 = float(r[r <= r.quantile(0.05)].mean() * 100.0)
    cvar99 = float(r[r <= r.quantile(0.01)].mean() * 100.0)
    roll5 = (1.0 + r).rolling(5).apply(np.prod, raw=True) - 1.0
    roll20 = (1.0 + r).rolling(20).apply(np.prod, raw=True) - 1.0

    avg_gross = float(bt["gross_exp"].iloc[sl].mean())
    avg_net = float(bt["net_exp"].iloc[sl].mean())
    daily_tvr = float(tr.mean() * 100.0)
    ann_tvr_1way = daily_tvr * 0.5 * ann_days
    tc_ann = float(bt["tc"].iloc[sl].mean() * ann_days * 100.0)
    borrow_ann = float(bt["borrow"].iloc[sl].mean() * ann_days * 100.0)

    eff_n = np.nan
    port_beta = np.nan
    W_mat = _book(W)
    if W_mat is not None:
        W_oos = W_mat[sl]
        w_sq = (W_oos**2).sum(axis=1)
        w_abs = np.abs(W_oos).sum(axis=1)
        valid_g = w_sq > _EFFN_EPS
        if valid_g.any():
            eff_n = float(np.mean((w_abs[valid_g] ** 2) / w_sq[valid_g]))
        b_oos = np.nan_to_num(inp.beta_prev.to_numpy(dtype=np.float64)[sl], nan=_BETA_FILL)
        port_beta = float(np.mean(np.einsum("ij,ij->i", W_oos, b_oos)))

    alloc_to_ann = 0.0
    if sched is not None and len(sched) > warmup + 1:
        s_oos = sched.iloc[sl].to_numpy(dtype=np.float64)
        alloc_to_ann = float(np.abs(np.diff(s_oos, axis=0)).sum(axis=1).mean() * 0.5 * ann_days * 100.0)

    legacy = compute_legacy_brain_stats({"gross": r_g, "traded": tr}, cost_bps=cost_bps, ann_days=ann_days)
    return {
        "Strategy": name,
        "Group": group,
        "CumRet(%)": cum_ret,
        "CAGR(%)": cagr,
        "AnnRet(%)": ann_ret,
        "AnnVol(%)": ann_vol,
        "Gross_Sharpe": gross_sh,
        "Net2_Sharpe": net_sh,
        "AllIn_Sharpe": allin_sh,
        "HAC_Sharpe": hac_sh,
        "AC1": ac1,
        "Sortino": sortino,
        "Calmar": calmar,
        "Omega": omega,
        "IR_vs_EW": ir_ew,
        "IR_vs_BestInd": ir_bi,
        "Comp_MaxDD(%)": dd_info["Comp_MaxDD(%)"],
        "MaxDD_Dur(d)": int(dd_info["MaxDD_Dur(d)"]),
        "MaxRecov(d)": int(dd_info["MaxRecov(d)"]),
        "UlcerIdx": dd_info["UlcerIdx"],
        "PosMonths(%)": positive_period_pct(r, "ME"),
        "PosYears(%)": positive_period_pct(r, "YE"),
        "VaR95(%)": var95,
        "VaR99(%)": var99,
        "CVaR95(%)": cvar95,
        "CVaR99(%)": cvar99,
        "Skew": float(r.skew()),
        "ExKurt": float(r.kurt()),
        "Worst5d(%)": float(roll5.min() * 100.0),
        "Worst20d(%)": float(roll20.min() * 100.0),
        "AvgGross": avg_gross,
        "AvgNet": avg_net,
        "DailyTurn(%)": daily_tvr,
        "AnnTurn_1Way(%)": ann_tvr_1way,
        "TC_Ann(%)": tc_ann,
        "Borrow_Ann(%)": borrow_ann,
        "EffN_Stock": eff_n,
        "Port_Beta60": port_beta,
        "Alloc_TO_Ann(%)": alloc_to_ann,
        "Legacy_BRAIN_ArithMaxDD(%)": legacy["Legacy_ArithDD(%)"],
    }


def round_metrics_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """v27's rounding of a `full_metrics_row` (BM:178-219): Python `round` to METRICS_DIGITS, NaN for a non-finite
    EffN_Stock or Port_Beta60; the other columns as they are."""
    out: dict[str, Any] = {}
    for key, value in row.items():
        digits = METRICS_DIGITS.get(key)
        if digits is None:
            out[key] = value
        elif key in _NAN_IF_NOT_FINITE and not np.isfinite(value):
            out[key] = np.nan
        else:
            out[key] = round(value, digits)
    return out


def compute_full_metrics_row(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """v27's `compute_full_metrics_row` (BM:92-219): `full_metrics_row` rounded as v27 rounds it."""
    return round_metrics_row(full_metrics_row(*args, **kwargs))


def leaderboard_frame(rows: list[Mapping[str, Any]]) -> pd.DataFrame:
    """v27's master leaderboard (BS:182-186): the rows sorted by Net2_Sharpe, descending, with pandas' default
    (unstable) sort. v27 sorts its rounded rows, so ties on the rounded Sharpe keep v27's order only when the rows
    passed are rounded."""
    return pd.DataFrame(rows).sort_values("Net2_Sharpe", ascending=False).reset_index(drop=True)


def benchmark_bt(inp: PortfolioInputs) -> dict[str, pd.Series]:
    """The equal-weight market as a sleeve (BS:104-114): gross = net = all-in = `ew_mkt_1d`, no trading or costs,
    gross and net exposure 1. Its leaderboard row has no weights or schedule."""
    zero = pd.Series(0.0, index=inp.dates)
    return {
        "gross": inp.ew_mkt_1d,
        "net": inp.ew_mkt_1d,
        "net_allin": inp.ew_mkt_1d,
        "traded": zero,
        "tc": pd.Series(0.0, index=inp.dates),
        "borrow": pd.Series(0.0, index=inp.dates),
        "impact": pd.Series(0.0, index=inp.dates),
        "gross_exp": pd.Series(1.0, index=inp.dates),
        "net_exp": pd.Series(1.0, index=inp.dates),
    }


def best_individual(
    bts: Mapping[str, Mapping[str, pd.Series]], warmup: int = WARMUP, ann_days: float = ANN_DAYS
) -> tuple[str, pd.Series]:
    """The entry with the highest net Sharpe on `[warmup:]` (first wins a tie) and its full net series (BS:116-125).
    This selects on the OOS period itself (notes-p3 §4.4)."""
    ind_sh = {cid: sharpe(bt["net"].iloc[warmup:], ann_days) for cid, bt in bts.items()}
    best = max(ind_sh, key=ind_sh.get)  # type: ignore[arg-type]
    return best, bts[best]["net"]


# --- the other suite tables (BS:206-348), rounded as v27 writes them ---


def significance_row(
    name: str,
    group: str,
    r: np.ndarray,
    ew24_ret: np.ndarray,
    best_ind_ret: np.ndarray,
    ann_days: float = ANN_DAYS,
) -> dict[str, Any]:
    """One `tab08_top_ensemble_significance` row (BS:207-226): Ledoit-Wolf tests of the OOS net returns `r` against
    the A1 equal-weight ensemble and the best individual candidate, and the block-bootstrap intervals of `r`."""
    d_ew, z_ew, p_ew = ledoit_wolf_sharpe_test(r, ew24_ret, ann_days=ann_days)
    d_bi, z_bi, p_bi = ledoit_wolf_sharpe_test(r, best_ind_ret, ann_days=ann_days)
    boot = circular_block_bootstrap(r, n_boot=BOOT_DRAWS, block_len=BOOT_BLOCK, seed=BOOT_SEED, ann_days=ann_days)
    return {
        "Strategy": name,
        "Group": group,
        "dSh_vs_EW24": round(d_ew, 3),
        "z_vs_EW24": round(z_ew, 2),
        "p_vs_EW24": round(p_ew, 4),
        "dSh_vs_BestInd": round(d_bi, 3),
        "z_vs_BestInd": round(z_bi, 2),
        "p_vs_BestInd": round(p_bi, 4),
        **{k: round(v, 3) for k, v in boot.items()},
    }


ALLIN_BPS = (2, 5)  # parity: BS:256, the grid costs that also get an all-in Sharpe column


def cost_labels(grid_bps: Sequence[float], *, v27_labels: bool) -> list[str]:
    """The tag of each grid cost in the cost tables' columns (`Sh_<tag>bps`). A table that reproduces v27's
    run_portfolio_suite keeps its `int(bps)` (BS:253; 7.5 -> "7"); qam's own tables tag a cost as v27's CR tab04 does
    (CRR:284; 7.5 -> "7.5", 2.0 -> "2")."""
    return [str(int(bps)) if v27_labels else f"{bps:.1f}".rstrip("0").rstrip(".") for bps in grid_bps]


def check_cost_grid(grid_bps: Sequence[float], *, v27_labels: bool) -> None:
    """ValueError when two costs of the grid get one column label: the second would overwrite the first's Sharpe."""
    labels = cost_labels(grid_bps, v27_labels=v27_labels)
    if clashes := sorted({f"Sh_{tag}bps" for tag in labels if labels.count(tag) > 1}):
        style = "v27's int(bps)" if v27_labels else "one decimal"
        raise ValueError(
            f"costs.grid_bps {list(grid_bps)}: two costs share the column {clashes} ({style} labels), so one would "
            "overwrite the other in the cost tables; drop or change one of them"
        )


def cost_sensitivity_row(
    name: str,
    group: str,
    bts: Mapping[float, Mapping[str, pd.Series]],
    warmup: int = WARMUP,
    ann_days: float = ANN_DAYS,
    *,
    v27_labels: bool,
) -> dict[str, Any]:
    """One `tab08_cost_sensitivity` row (BS:236-261): the OOS net Sharpe at each cost of `bts` ({bps: simulator
    series}, in grid order), plus the all-in Sharpe at 2 and 5 bps. `v27_labels` names the columns as v27's tab08
    does (`cost_labels`); a grid whose labels collide is a ValueError."""
    check_cost_grid(tuple(bts), v27_labels=v27_labels)
    row: dict[str, Any] = {"Strategy": name, "Group": group}
    for (bps, btc), tag in zip(bts.items(), cost_labels(tuple(bts), v27_labels=v27_labels), strict=True):
        rc = btc["net"].iloc[warmup:]
        row[f"Sh_{tag}bps"] = round(sharpe(rc, ann_days), 3)
        if (int(bps) if v27_labels else bps) in ALLIN_BPS:
            rai = btc["net_allin"].iloc[warmup:]
            row[f"AllInSh_{tag}bps"] = round(sharpe(rai, ann_days), 3)
    return row


def fold_stability_row(
    name: str, net: pd.Series, folds: pd.Series, warmup: int = WARMUP, ann_days: float = ANN_DAYS
) -> dict[str, Any]:
    """One `tab08_fold_stability` row (BS:265-285): the net Sharpe of each fold's OOS rows (NaN with 10 days or
    fewer), the count of positive folds, and their min and mean. `folds` is the fold of each date."""
    folds_oos = sorted(folds.iloc[warmup:].dropna().unique().tolist())
    row: dict[str, Any] = {"Strategy": name}
    shs = []
    for fd in folds_oos:
        mask = (folds == fd) & (np.arange(len(folds)) >= warmup)
        rf_sub = net.loc[mask]
        sh_f = sharpe(rf_sub, ann_days) if len(rf_sub) > _FOLD_MIN_DAYS else np.nan
        row[str(fd)] = round(sh_f, 3) if np.isfinite(sh_f) else np.nan
        if np.isfinite(sh_f):
            shs.append(sh_f)
    row["PosFolds"] = f"{sum(x > 0 for x in shs)}/{len(shs)}"
    row["MinFold_Sh"] = round(min(shs), 3) if shs else np.nan
    row["MeanFold_Sh"] = round(float(np.mean(shs)), 3) if shs else np.nan
    return row


def ff6_design(ff6_oos: pd.DataFrame) -> np.ndarray:
    """The FF6 regressors [n, 7]: an intercept and FF6_COLUMNS, in v27's column_stack (BS:290-300)."""
    return np.column_stack([np.ones(len(ff6_oos)), *(ff6_oos[c].to_numpy() for c in FF6_COLUMNS)])


def ff6_attribution_row(
    name: str, net: pd.Series, ff6: pd.DataFrame, warmup: int = WARMUP, ann_days: float = ANN_DAYS
) -> dict[str, Any]:
    """One `tab08_factor_attribution_ff6` row (BS:304-319): Newey-West OLS of the OOS net excess return (net - rf)
    on the FF6 factors; R², annualized alpha (%) and the loadings with their t-stats."""
    ff_oos = ff6.iloc[warmup:]
    X_ff = ff6_design(ff_oos)
    r_ex = (net.iloc[warmup:] - ff_oos["rf"]).to_numpy(dtype=np.float64)
    res = newey_west_ols(r_ex, X_ff, max_lag=HAC_LAGS)
    b, t = res["beta"], res["tstat"]
    row: dict[str, Any] = {
        "Strategy": name,
        "R2": round(float(res["r2"]), 3),
        "Alpha_Ann(%)": round(float(b[0] * ann_days * 100.0), 2),
        "Alpha_tstat": round(float(t[0]), 2),
    }
    for j, fn in enumerate(FF6_NAMES[1:], start=1):
        row[fn] = round(float(b[j]), 3)
        row[f"{fn}_t"] = round(float(t[j]), 2)
    return row


def sector_exposure_row(
    name: str, W: np.ndarray | pd.DataFrame, sectors: np.ndarray, warmup: int = WARMUP
) -> dict[str, Any]:
    """One `tab08_sector_exposure` row (BS:320-326): the mean OOS net weight (%) of each sector, sectors sorted."""
    W_oos = _book(W)[warmup:]
    row: dict[str, Any] = {"Strategy": name}
    for sec in sorted(set(sectors.tolist())):
        row[sec] = round(float(W_oos[:, sectors == sec].sum(axis=1).mean() * 100.0), 2)
    return row


def sector_exposure_row_pit(
    name: str, W: np.ndarray | pd.DataFrame, sectors_pit: np.ndarray, warmup: int = WARMUP
) -> dict[str, Any]:
    """`sector_exposure_row` on point-in-time sectors (`PortfolioInputs.sectors_pit`, [T, N] codes; a qam table, no
    notebook counterpart): each row's net weight in the sector of each name on that date. Columns are the names of
    the codes present on any date, sorted as v27 sorts its sector names."""
    from qam.portfolio.inputs import SECTOR12_NAMES

    W_oos, codes = _book(W)[warmup:], np.asarray(sectors_pit)[warmup:]
    names = {SECTOR12_NAMES[c]: c for c in np.unique(sectors_pit).tolist()}
    row: dict[str, Any] = {"Strategy": name}
    for sec in sorted(names):
        row[sec] = round(float(np.where(codes == names[sec], W_oos, 0.0).sum(axis=1).mean() * 100.0), 2)
    return row


def allocation_summary_rows(name: str, sched: pd.DataFrame | None, warmup: int = WARMUP) -> list[dict[str, Any]]:
    """The `tab08_allocation_weights_summary` rows of one ensemble (BS:331-347): mean, min and max OOS weight (%) of
    each constituent whose OOS max exceeds 1e-4; none without a schedule."""
    rows: list[dict[str, Any]] = []
    if sched is None:
        return rows
    s_oos = sched.iloc[warmup:]
    for col in s_oos.columns:
        if s_oos[col].max() > _ALLOC_MIN_W:
            rows.append(
                {
                    "Ensemble": name,
                    "Constituent": col,
                    "Mean_W(%)": round(float(s_oos[col].mean() * 100.0), 2),
                    "Min_W(%)": round(float(s_oos[col].min() * 100.0), 2),
                    "Max_W(%)": round(float(s_oos[col].max() * 100.0), 2),
                }
            )
    return rows


# --- the cost-resilient leaderboard row (CRR:29-179) ---

# GoalPass (CRR:134-136): daily one-way turnover below 30 %, net Sharpe above 1.5 at 2 bps and 1.0 at 5 bps, compounded
# max drawdown at 2 bps of at most 15 %.
CR_GOAL_MAX_DAILY_1WAY = 30.0  # parity
CR_GOAL_MIN_NET2_SHARPE = 1.50  # parity
CR_GOAL_MIN_NET5_SHARPE = 1.00  # parity
CR_GOAL_MAX_DD2 = 15.0  # parity
_CR_BE_SLOPE_MIN = 1e-6  # parity: CRR:132, floor on the Sharpe lost per bp in the break-even cost
_CR_HAC_LAGS = 5  # parity: CRR:109-110, 124-126
# v27's rounding of the row (CRR:142-168): digits per column; Strategy, Group and GoalPass are not rounded.
CR_LEADERBOARD_DIGITS: dict[str, int] = {
    "Gross_Sharpe": 3, "Net2_Sharpe": 3, "Net5_Sharpe": 3, "AllIn2_Sharpe": 3, "AllIn5_Sharpe": 3,
    "HAC2_Sharpe": 3, "HAC5_Sharpe": 3, "CAGR2(%)": 2, "CAGR5(%)": 2, "CumRet2(%)": 1, "AnnVol(%)": 2,
    "Comp_MaxDD2(%)": 2, "Comp_MaxDD5(%)": 2, "Calmar2": 3, "Daily1Way(%)": 2, "Ann1Way(%)": 1,
    "BreakEven_bps": 2, "AvgGross": 3, "Port_Beta60": 3, "PosYears2(%)": 1, "PosYears5(%)": 1, "Net2_H1": 3,
    "Net2_H2": 3, "Net5_H1": 3, "Net5_H2": 3, "FF6_Alpha2(%)": 2, "FF6_Alpha_t": 2,
}  # fmt: skip
CR_LEADERBOARD_SORT = ("GoalPass", "Net5_Sharpe", "Net2_Sharpe")  # CRR:174-176, each descending


def cagr_mdd(s: pd.Series, ann_days: float = ANN_DAYS) -> tuple[float, float, float]:
    """(cumulative return %, CAGR %, compounded max drawdown %) of the daily returns `s`, each day's loss clipped at
    -0.95 before compounding (CRR:33-39)."""
    nav = (1.0 + s.clip(lower=_NAV_FLOOR)).cumprod()
    n_yrs = len(s) / ann_days
    cum_ret = float((nav.iloc[-1] - 1.0) * 100.0)
    cagr = float((nav.iloc[-1] ** (1.0 / n_yrs) - 1.0) * 100.0)
    dd = compounded_dd_episodes(s)["Comp_MaxDD(%)"]
    return cum_ret, cagr, float(dd)


def cr_leaderboard_row(
    name: str,
    group: str,
    bt2: Mapping[str, pd.Series],
    bt5: Mapping[str, pd.Series],
    W: np.ndarray | pd.DataFrame,
    inp: PortfolioInputs,
    warmup: int = WARMUP,
    ann_days: float = ANN_DAYS,
) -> dict[str, Any]:
    """The cost-resilient leaderboard row of one entry on the OOS rows `[warmup:]` (CRR:94-170), before rounding:
    gross, 2 bp and 5 bp net and all-in Sharpes, CAGR and drawdown at both costs, turnover, the linear break-even
    cost, exposures, half-sample Sharpes, the FF6 alpha of the 2 bp net, and GoalPass (computed on the unrounded
    values, as v27 does). `bt2`/`bt5` are the entry's simulator series at 2 and 5 bps; `W` its book in v27's memory
    layout. `round_cr_leaderboard_row` gives v27's rounded row."""
    sl = slice(warmup, None)
    beta_oos = np.nan_to_num(inp.beta_prev.to_numpy(dtype=np.float64)[sl], nan=_BETA_FILL)
    ff_oos = inp.ff6.iloc[sl]
    X_ff = ff6_design(ff_oos)
    ff_rf_oos = ff_oos["rf"].to_numpy(dtype=np.float64)

    rg = bt2["gross"].iloc[sl]
    r2 = bt2["net"].iloc[sl]
    r5 = bt5["net"].iloc[sl]
    ra2 = bt2["net_allin"].iloc[sl]
    ra5 = bt5["net_allin"].iloc[sl]
    tr = bt2["traded"].iloc[sl]

    sh_g = sharpe(rg, ann_days)
    sh_2 = sharpe(r2, ann_days)
    sh_5 = sharpe(r5, ann_days)
    sh_ai2 = sharpe(ra2, ann_days)
    sh_ai5 = sharpe(ra5, ann_days)
    hac_2 = lo_hac_sharpe(r2, ann_days, max_lag=_CR_HAC_LAGS)
    hac_5 = lo_hac_sharpe(r5, ann_days, max_lag=_CR_HAC_LAGS)
    cum2, cagr2, mdd2 = cagr_mdd(r2, ann_days)
    _, cagr5, mdd5 = cagr_mdd(r5, ann_days)
    ann_vol = float(r2.std(ddof=1) * math.sqrt(ann_days) * 100.0)
    calmar2 = float((cagr2 / 100.0) / max(mdd2 / 100.0, _CALMAR_DD_MIN))
    d_1way = float(tr.mean() * 50.0)
    ann_1way = d_1way * ann_days
    avg_gross = float(bt2["gross_exp"].iloc[sl].mean())
    p_beta = float(np.mean(np.einsum("ij,ij->i", _book(W)[sl], beta_oos)))
    mid = len(r2) // 2

    ols2 = newey_west_ols(r2.to_numpy(dtype=np.float64) - ff_rf_oos, X_ff, max_lag=_CR_HAC_LAGS)
    ff6_a = float(ols2["beta"][0] * ann_days * 100.0)
    ff6_t = float(ols2["tstat"][0])

    # The linear break-even cost (bps per side) at which the net Sharpe reaches 0 (CRR:130-132).
    sh_slope = (sh_g - sh_5) / 5.0
    be_bps = sh_g / max(sh_slope, _CR_BE_SLOPE_MIN) if sh_g > 0 else 0.0

    goal_pass = (
        (d_1way < CR_GOAL_MAX_DAILY_1WAY)
        and (sh_2 > CR_GOAL_MIN_NET2_SHARPE)
        and (sh_5 > CR_GOAL_MIN_NET5_SHARPE)
        and (mdd2 <= CR_GOAL_MAX_DD2)
    )
    return {
        "Strategy": name,
        "Group": group,
        "GoalPass": goal_pass,
        "Gross_Sharpe": sh_g,
        "Net2_Sharpe": sh_2,
        "Net5_Sharpe": sh_5,
        "AllIn2_Sharpe": sh_ai2,
        "AllIn5_Sharpe": sh_ai5,
        "HAC2_Sharpe": hac_2,
        "HAC5_Sharpe": hac_5,
        "CAGR2(%)": cagr2,
        "CAGR5(%)": cagr5,
        "CumRet2(%)": cum2,
        "AnnVol(%)": ann_vol,
        "Comp_MaxDD2(%)": mdd2,
        "Comp_MaxDD5(%)": mdd5,
        "Calmar2": calmar2,
        "Daily1Way(%)": d_1way,
        "Ann1Way(%)": ann_1way,
        "BreakEven_bps": be_bps,
        "AvgGross": avg_gross,
        "Port_Beta60": p_beta,
        "PosYears2(%)": positive_period_pct(r2, "YE"),
        "PosYears5(%)": positive_period_pct(r5, "YE"),
        "Net2_H1": sharpe(r2.iloc[:mid], ann_days),
        "Net2_H2": sharpe(r2.iloc[mid:], ann_days),
        "Net5_H1": sharpe(r5.iloc[:mid], ann_days),
        "Net5_H2": sharpe(r5.iloc[mid:], ann_days),
        "FF6_Alpha2(%)": ff6_a,
        "FF6_Alpha_t": ff6_t,
    }


def round_cr_leaderboard_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """v27's rounding of a `cr_leaderboard_row` (CRR:142-168): Python `round` to CR_LEADERBOARD_DIGITS."""
    return {k: (round(v, CR_LEADERBOARD_DIGITS[k]) if k in CR_LEADERBOARD_DIGITS else v) for k, v in row.items()}


def cr_leaderboard_frame(rows: list[Mapping[str, Any]]) -> pd.DataFrame:
    """v27's cost-resilient leaderboard (CRR:172-178): the rows sorted by GoalPass, Net5_Sharpe, Net2_Sharpe, all
    descending. v27 sorts its rounded rows, so ties on the rounded Sharpes keep v27's order only when the rows passed
    are rounded."""
    return (
        pd.DataFrame(rows)
        .sort_values(list(CR_LEADERBOARD_SORT), ascending=[False] * len(CR_LEADERBOARD_SORT))
        .reset_index(drop=True)
    )


# --- Hiếu's notebook stats (notes-p3 §8) ---


def _brain_block_hieu(pnl: pd.Series, traded: pd.Series, nlong: pd.Series, nshort: pd.Series) -> dict[str, float]:
    sh = float(pnl.mean() / (pnl.std() + 1e-12) * np.sqrt(_HIEU_ANN))
    ret = float(pnl.mean() * _HIEU_ANN)
    turn = float(0.5 * traded.mean())
    fit = sh * math.sqrt(abs(ret) / max(turn, _LEGACY_TURN_MIN))
    cum = pnl.cumsum()
    dd = float((np.maximum(cum.cummax(), 0.0) - cum).max())
    mar = float(pnl.sum() / (traded.sum() + 1e-12) * 1e4)
    return {
        "Sharpe": sh,
        "Turnover(%)": turn * 100,
        "Fitness": fit,
        "Returns(%)": ret * 100,
        "Drawdown(%)": dd * 100,
        "Margin(bps)": mar,
        "LongCount": float(nlong.mean()),
        "ShortCount": float(nshort.mean()),
    }


def brain_stats_hieu(w: pd.DataFrame, pnl: pd.Series, traded: pd.Series) -> tuple[dict[str, float], pd.DataFrame]:
    """Hiếu's notebook `brain_stats` (author Phạm Quang Hiếu; notes-p3 §8): BRAIN-style stats of the daily gross
    PnL `pnl` and traded gross `traded` of the book `w` (dates x names), over the whole period and per calendar year.

    The formulas are v27's `compute_legacy_brain_stats` (Sharpe, turnover, Fitness, return, arithmetic drawdown,
    margin), plus the mean count of long and short names (|w| > 1e-12) and the net Sharpe at 2 bps on the traded
    gross. Unlike v27's leaderboard, the headline Sharpe is gross, there is no warmup slice, and the costs are linear
    only. Returns (whole-period stats incl. `NetSharpe@2bps`, per-year frame indexed by `Year`); v27 has no per-year
    table, it is the notebook's.

    `traded` must follow the notebook's convention: sum |w[t] - drift[t]| on the gross-2 book (day 0 charged sum |w0|),
    the drift `w[t-1](1 + r[t-1]) / (1 + gross[t-1])` without the simulator's 1e-6 floor. The simulator's `traded`
    (with `inception_zero_trade=False`) is that series wherever 1 + gross[t-1] > 1e-6, up to the summation order; it
    is what TurnoverControl passes, with the simulator's `gross` as `pnl`.
    """
    nl, ns = (w > _HIEU_LEG_EPS).sum(axis=1), (w < -_HIEU_LEG_EPS).sum(axis=1)
    agg = _brain_block_hieu(pnl, traded, nl, ns)
    net = pnl - traded * _HIEU_COST_BPS / 1e4
    agg[f"NetSharpe@{_HIEU_COST_BPS:g}bps"] = float(net.mean() / (net.std() + 1e-12) * np.sqrt(_HIEU_ANN))
    years = pnl.index.year
    yearly = pd.DataFrame(
        {
            y: _brain_block_hieu(pnl[years == y], traded[years == y], nl[years == y], ns[years == y])
            for y in sorted(set(years))
        }
    ).T
    yearly.index.name = "Year"
    return agg, yearly


# --- the executor's evaluation of a strategy's sleeves (BS:92-365) ---

# v27's tab08 file names (BS:187-348), the tables `evaluate_sleeves` returns. They are v27's tables only for v27_suite
# (Strategy.V27_EVALUATION); for another strategy they are qam's evaluation under v27's names.
TAB_LEADERBOARD = "tab08_master_leaderboard"
TAB_SIGNIFICANCE = "tab08_top_ensemble_significance"
TAB_COST = "tab08_cost_sensitivity"
TAB_FOLDS = "tab08_fold_stability"
TAB_FF6 = "tab08_factor_attribution_ff6"
TAB_SECTORS = "tab08_sector_exposure"
TAB_ALLOCATION = "tab08_allocation_weights_summary"
# The tables whose rows are the top names, which start with the OOS-picked best individual (plan Q2).
TOP_NAME_TABLES = (TAB_SIGNIFICANCE, TAB_COST, TAB_FOLDS, TAB_FF6, TAB_SECTORS)
OOS_RELATIVE_COLUMNS = ("IR_vs_BestInd",)  # leaderboard columns measured against the best individual
TOP_ENSEMBLES = 6  # parity: BS:201, the leaderboard's first ensembles among the top names


@dataclass(frozen=True)
class Evaluation:
    """`evaluate_sleeves`' result: the leaderboard and tab08 tables of a strategy's sleeves (v27's for v27_suite,
    qam's evaluation in v27's shape for any other strategy), and its picks."""

    leaderboard: pd.DataFrame  # unrounded rows in v27's leaderboard order (its sort of the rounded rows)
    tables: dict[str, pd.DataFrame]  # the tab08 tables by v27's file names, rounded as v27 writes them
    best_individual: str  # the IR_vs_BestInd reference, picked on the OOS rows (notes-p3 §4.4)
    reference: str | None  # the significance table's reference sleeve
    top_names: list[str]  # the rows of the significance, cost, fold, FF6 and sector tables (picked on the OOS rows)
    best_overall: str | None  # the first ensemble of the leaderboard
    best_by_group: dict[str, str]  # the first sleeve of each ensemble group in the leaderboard


def evaluate_sleeves(
    sleeves: Mapping[str, Any],
    bts: Mapping[str, Mapping[str, pd.Series]],
    inp: PortfolioInputs,
    *,
    candidate_groups: tuple[str, ...],
    reference: str | None,
    grid_bps: tuple[float, ...],
    warmup: int,
    cost_bps: float,
    v27_labels: bool,
    ann_days: float = ANN_DAYS,
) -> Evaluation:
    """v27's `evaluate_and_export_tables` (BS:92-365) on any strategy's sleeves ({name: Sleeve}, each simulated at
    the baseline cost in `bts`), without the file writes. On v27_suite's sleeves it is v27's evaluation, bit for bit;
    on another strategy's it is qam's evaluation in v27's shape, which v27 never ran:

    - the leaderboard: one row per sleeve plus the equal-weight benchmark, in v27's call order (the sleeves of
      `candidate_groups`, the benchmark, the others), IR_vs_BestInd against the best candidate by OOS net Sharpe (the
      best of every sleeve when there are no candidate groups), sorted on the rounded Net2 Sharpe as v27 sorts;
    - the top names: the best candidate, `reference`, the first sleeve of each ensemble group, the first
      TOP_ENSEMBLES ensembles; the significance table (when `reference` is set), the cost grid `grid_bps` (each top
      name simulated at each cost with `inp.simulate`, its columns labelled per `v27_labels`), the fold, FF6 and
      sector tables on them;
    - the allocation summary of every sleeve with a schedule.
    """
    individual = [n for n, s in sleeves.items() if s.group in candidate_groups]
    others = [n for n in sleeves if n not in set(individual)]
    pool = individual or list(sleeves)
    best_ind_id, best_ind_ret = best_individual({n: bts[n] for n in pool}, warmup, ann_days)
    if reference is not None and reference not in sleeves:
        raise ValueError(f"evaluate_sleeves: the reference sleeve {reference!r} is not among the sleeves")

    def row(name: str) -> dict[str, Any]:
        s = sleeves[name]
        return full_metrics_row(
            name, s.group, bts[name], s.W, s.schedule, inp, best_ind_ret, warmup, ann_days, cost_bps
        )

    bench = full_metrics_row(
        BENCH_NAME, BENCH_GROUP, benchmark_bt(inp), None, None, inp, best_ind_ret, warmup, ann_days, cost_bps
    )
    rows = [*(row(n) for n in individual), bench, *(row(n) for n in others)]
    rounded = pd.DataFrame([round_metrics_row(r) for r in rows]).sort_values("Net2_Sharpe", ascending=False)
    order = rounded.index.to_numpy()
    lb = rounded.reset_index(drop=True)
    unrounded = pd.DataFrame(rows).iloc[order].reset_index(drop=True)

    ens_rows = lb[~lb["Group"].isin([*candidate_groups, BENCH_GROUP])]
    top_names = [best_ind_id, *([reference] if reference is not None else [])]
    for grp in ens_rows["Group"].unique():
        top_names.append(str(ens_rows[ens_rows["Group"] == grp].iloc[0]["Strategy"]))
    for nm in ens_rows["Strategy"].head(TOP_ENSEMBLES):
        if nm not in top_names:
            top_names.append(str(nm))
    top_names = list(dict.fromkeys(top_names))

    def oos_net(name: str) -> np.ndarray:
        return bts[name]["net"].iloc[warmup:].to_numpy(dtype=np.float64)

    tables: dict[str, pd.DataFrame] = {TAB_LEADERBOARD: lb}
    if reference is not None:
        ref_ret, bi_ret = oos_net(reference), best_ind_ret.iloc[warmup:].to_numpy(dtype=np.float64)
        tables[TAB_SIGNIFICANCE] = pd.DataFrame(
            [significance_row(nm, sleeves[nm].group, oos_net(nm), ref_ret, bi_ret, ann_days) for nm in top_names]
        )
    top = [(nm, sleeves[nm], bts[nm]["net"]) for nm in top_names]
    tables[TAB_COST] = pd.DataFrame(
        [cost_grid_row(nm, s, inp, grid_bps, warmup, ann_days, v27_labels=v27_labels) for nm, s, _ in top]
    )
    tables[TAB_FOLDS] = pd.DataFrame([fold_stability_row(nm, r, inp.folds, warmup, ann_days) for nm, _, r in top])
    tables[TAB_FF6] = pd.DataFrame([ff6_attribution_row(nm, r, inp.ff6, warmup, ann_days) for nm, _, r in top])
    if inp.sectors_pit is None:
        sector_rows = [sector_exposure_row(nm, s.W, inp.sectors, warmup) for nm, s, _ in top]
    else:
        sector_rows = [sector_exposure_row_pit(nm, s.W, inp.sectors_pit, warmup) for nm, s, _ in top]
    tables[TAB_SECTORS] = pd.DataFrame(sector_rows)
    tables[TAB_ALLOCATION] = pd.DataFrame(
        [r for nm, s in sleeves.items() for r in allocation_summary_rows(nm, s.schedule, warmup)]
    )

    best_overall = str(ens_rows.iloc[0]["Strategy"]) if len(ens_rows) else None
    best_by_group = {
        str(g): str(ens_rows[ens_rows["Group"] == g].iloc[0]["Strategy"]) for g in ens_rows["Group"].unique()
    }
    return Evaluation(unrounded, tables, best_ind_id, reference, top_names, best_overall, best_by_group)


def cost_grid_row(
    name: str,
    sleeve: Any,
    inp: PortfolioInputs,
    grid_bps: tuple[float, ...],
    warmup: int,
    ann_days: float = ANN_DAYS,
    *,
    v27_labels: bool,
) -> dict[str, Any]:
    """`cost_sensitivity_row` of one sleeve simulated at each cost of `grid_bps` (the bound costs otherwise), as v27
    re-runs its backtest per grid cost (BS:234-261)."""
    check_cost_grid(grid_bps, v27_labels=v27_labels)  # before simulating: a clash would overwrite a column
    bts = {bps: inp.simulate(sleeve.W, inp, cost_bps=bps) for bps in grid_bps}
    return cost_sensitivity_row(name, sleeve.group, bts, warmup, ann_days, v27_labels=v27_labels)
