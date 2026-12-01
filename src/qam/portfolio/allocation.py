"""Sleeve allocation shared by the strategies: ports of v27's optimization/estimators.py (ES), schedule.py (SC) and
solvers.py (SO); notes-p3 §1.3, §4.1, §4.3.

Ported op for op (same numpy/LAPACK calls, same scipy calls with the same argument construction), so the outputs
are bit-equal on CPU. SLSQP and HiGHS are deterministic for identical input bits, but a 1-ulp input difference can
change their iterate path, so callers must hand these functions arrays built exactly as v27 builds them (values and
memory layout, notes-p3 §9.2). Strategy recipes (which estimator feeds which solver, caps, windows) belong to the
strategies, not here.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize
from scipy.sparse import csc_matrix, hstack, vstack
from scipy.sparse import eye as sp_eye

from qam.portfolio.simulator import ANN_DAYS

REBAL_FREQ = 21  # parity: SC:24, re-optimize every 21 rows
WARMUP = 252  # parity: SC:25, rows before the first optimization (EW until then)
PURGE = 6  # parity: SC:26, history ends at t - purge (exclusive)
MIN_HISTORY = 20  # parity: SC:39-42, history end floored at row 20; fewer rows skip the re-optimization
SLSQP_FTOL_RISK = 1e-11  # parity: SO:74, 100 (ERC, MinVar)
SLSQP_FTOL_RETURN = 1e-10  # parity: SO:128, 206 (MaxSharpe, RegRetRisk)
SLSQP_MAXITER = 180  # parity: SO:74, 100, 128, 206
COV_SCALE = 1e4  # parity: SO:57, 82, SLSQP works on cov * 1e4
_EIG_FLOOR = 1e-10  # parity: ES:29
_BS_LAMBDA_MIN, _BS_LAMBDA_MAX = 0.15, 0.92  # parity: ES:57, Bayes-Stein shrinkage intensity clip
_CVAR_FALLBACK_L2 = 0.1  # parity: SO:169, MinVar's l2 when the LP fails


# --- estimators (ES:8-58) ---


def ledoit_wolf_cov(X: np.ndarray) -> np.ndarray:
    """Closed-form Ledoit-Wolf (2004) shrinkage toward a scaled identity (ES:8-30).

    NaN reads as 0. One column: its sample variance (floor 1e-10); fewer than 5 rows: 1e-4 I; a target distance
    below 1e-16: S + 1e-8 I. Otherwise the shrunk matrix is symmetrized and its eigenvalues floored at 1e-10.
    """
    X = np.nan_to_num(X.astype(np.float64), nan=0.0)
    T, N = X.shape
    if N == 1:
        return np.array([[max(float(np.var(X, ddof=1)), 1e-10)]], dtype=np.float64)  # parity
    if T < 5:  # parity
        return np.eye(N, dtype=np.float64) * 1e-4  # parity
    Xc = X - X.mean(axis=0, keepdims=True)
    S = (Xc.T @ Xc) / T
    mu = float(np.trace(S)) / N
    F = mu * np.eye(N)
    delta2 = float(np.sum((S - F) ** 2))
    if delta2 < 1e-16:  # parity
        return S + 1e-8 * np.eye(N)  # parity
    Y2 = Xc**2
    phi = float(np.sum((Y2.T @ Y2) / T - S**2)) / T
    shrink = float(np.clip(phi / delta2, 0.0, 1.0))
    cov = 0.5 * ((1.0 - shrink) * S + shrink * F)
    cov = cov + cov.T
    eig_v, eig_u = np.linalg.eigh(cov)
    eig_v = np.maximum(eig_v, _EIG_FLOOR)
    return (eig_u * eig_v) @ eig_u.T


def cov_corr_shrink(X: np.ndarray, corr_shrink: float = 0.25) -> np.ndarray:
    """Ledoit-Wolf covariance with its correlation (clipped to ±0.99) shrunk toward the identity (ES:33-39)."""
    S = ledoit_wolf_cov(X)
    sd = np.sqrt(np.maximum(np.diag(S), 1e-12))  # parity
    C = np.clip(S / np.outer(sd, sd), -0.99, 0.99)  # parity
    C_s = (1.0 - corr_shrink) * C + corr_shrink * np.eye(len(sd))
    return C_s * np.outer(sd, sd)


def bayes_stein_mu(X: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Jorion (1986) Bayes-Stein shrinkage of the sample mean toward the minimum-variance mean (ES:42-58).

    The raw `nanmean` when N <= 2 or T < 20; the intensity is clipped to [0.15, 0.92].
    """
    T, N = X.shape
    mu_hat = np.nanmean(X, axis=0)
    if N <= 2 or T < 20:  # parity
        return mu_hat
    inv_cov = np.linalg.pinv(cov)
    ones = np.ones(N)
    w_mv = inv_cov @ ones
    denom_mv = float(ones @ w_mv)
    w_mv = w_mv / denom_mv if abs(denom_mv) > 1e-12 else ones / N  # parity
    mu_0 = float(w_mv @ mu_hat)
    diff = mu_hat - mu_0
    quad = float(diff @ inv_cov @ diff)
    lam = (N + 2.0) / max((N + 2.0) + T * max(quad, 1e-12), 1e-12)  # parity
    lam = float(np.clip(lam, _BS_LAMBDA_MIN, _BS_LAMBDA_MAX))
    return (1.0 - lam) * mu_hat + lam * mu_0


# --- schedules (SC:11-61) ---


def static_schedule(dates: pd.DatetimeIndex, weights_map: Mapping[str, float]) -> pd.DataFrame:
    """Constant sleeve weights over `dates`, one column per key (SC:11-18)."""
    df = pd.DataFrame(0.0, index=dates, columns=list(weights_map.keys()))
    for k, v in weights_map.items():
        df[k] = float(v)
    return df


def causal_wf_schedule(
    ret_mat: pd.DataFrame,
    dates: pd.DatetimeIndex,
    solve_fn: Callable[[np.ndarray, np.ndarray, int], np.ndarray],
    rebal_freq: int = REBAL_FREQ,
    warmup: int = WARMUP,
    purge: int = PURGE,
    roll_window: int | None = None,
    ema_alpha: float = 1.0,
    hyst_tau: float = 0.0,
) -> pd.DataFrame:
    """Strictly causal walk-forward sleeve weights (SC:21-61).

    Rows before `warmup` are EW. At `t = warmup + k * rebal_freq`, `solve_fn(history, w_curr, t)` sees rows
    `[start, max(t - purge, 20))` (expanding, or the last `roll_window`) and is skipped below 20 rows; its weights are
    clipped to [0, 1] (NaN → 0) and renormalized. After the first optimization the target is EMA-blended with the
    current weights (`ema_alpha < 1`) and dropped when its L1 move is below `hyst_tau`.
    """
    cols = list(ret_mat.columns)
    R = ret_mat.to_numpy(dtype=np.float64)
    T, N = R.shape
    sched = np.zeros((T, N), dtype=np.float64)
    w_curr = np.ones(N, dtype=np.float64) / N
    sched[:warmup] = w_curr

    for t in range(warmup, T):
        if t == warmup or ((t - warmup) % rebal_freq == 0):
            end_idx = max(t - purge, MIN_HISTORY)
            st_idx = 0 if roll_window is None else max(0, end_idx - roll_window)
            W_hist = R[st_idx:end_idx]
            if len(W_hist) >= MIN_HISTORY:
                w_target = np.asarray(solve_fn(W_hist, w_curr, t), dtype=np.float64)
                w_target = np.clip(np.nan_to_num(w_target, nan=0.0), 0.0, 1.0)
                w_target /= max(float(w_target.sum()), 1e-12)  # parity
                if t > warmup and ema_alpha < 1.0:
                    w_blend = ema_alpha * w_target + (1.0 - ema_alpha) * w_curr
                    w_blend /= max(float(w_blend.sum()), 1e-12)  # parity
                else:
                    w_blend = w_target
                if not (t > warmup and hyst_tau > 0.0 and float(np.abs(w_blend - w_curr).sum()) < hyst_tau):
                    w_curr = w_blend
        sched[t] = w_curr
    return pd.DataFrame(sched, index=dates, columns=cols)


# --- solvers (SO:15-207) ---


def project_simplex_bounded(w: np.ndarray, w_max: float = 1.0, w_min: float = 0.0) -> np.ndarray:
    """Weights summing to 1 within [w_min, w_max]: clip, renormalize, then up to 10 pro-rata redistribution passes
    of the shortfall or excess over the names with room (SO:15-43). A zero sum gives EW."""
    w = np.clip(np.nan_to_num(w, nan=0.0), w_min, w_max)
    s = float(w.sum())
    if s <= 1e-12:  # parity
        return np.ones_like(w) / len(w)
    w /= s
    for _ in range(10):  # parity
        w = np.clip(w, w_min, w_max)
        diff = 1.0 - float(w.sum())
        if abs(diff) < 1e-9:  # parity
            break
        if diff > 0:
            room = w < w_max - 1e-9  # parity
            if not room.any():
                break
            w[room] += diff * ((w_max - w[room]) / max(float((w_max - w[room]).sum()), 1e-12))  # parity
        else:
            room = w > w_min + 1e-9  # parity
            if not room.any():
                break
            w[room] += diff * ((w[room] - w_min) / max(float((w[room] - w_min).sum()), 1e-12))  # parity
    return w / max(float(w.sum()), 1e-12)  # parity


def solve_inv_vol(X: np.ndarray, w_max: float = 0.40) -> np.ndarray:
    """Inverse sample volatility (std floor 1e-5), projected under the cap (SO:46-49)."""
    sd = np.nanstd(X, axis=0, ddof=1)
    iv = 1.0 / np.maximum(sd, 1e-5)  # parity
    return project_simplex_bounded(iv / iv.sum(), w_max=w_max)


def _sum_to_one() -> list[dict]:
    return [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]


def solve_erc(cov: np.ndarray, w_max: float = 0.40) -> np.ndarray:
    """Equal risk contribution by SLSQP on `cov * 1e4`, started at inverse vol; `w0` when SLSQP fails (SO:52-75)."""
    N = cov.shape[0]
    if N == 1:
        return np.array([1.0])
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-12))  # parity
    w0 = project_simplex_bounded((1.0 / sd) / np.sum(1.0 / sd), w_max=w_max)
    cov_s = cov * COV_SCALE

    def obj(w: np.ndarray) -> float:
        Sw = cov_s @ w
        pv = max(float(w @ Sw), 1e-12)  # parity
        rc = (w * Sw) / pv
        return float(np.sum((rc - 1.0 / N) ** 2)) * 1e4  # parity

    res = minimize(
        obj,
        w0,
        method="SLSQP",
        bounds=[(0.0, w_max)] * N,
        constraints=_sum_to_one(),
        options={"ftol": SLSQP_FTOL_RISK, "maxiter": SLSQP_MAXITER},
    )
    return project_simplex_bounded(res.x if res.success else w0, w_max=w_max)


def solve_min_var(cov: np.ndarray, w_max: float = 0.40, l2_reg: float = 0.0) -> np.ndarray:
    """Minimum variance plus `l2_reg * tr/N * Σw²` by SLSQP (analytic gradient), started at EW (SO:78-101)."""
    N = cov.shape[0]
    w0 = np.ones(N) / N
    cov_s = cov * COV_SCALE
    tr_scale = float(np.trace(cov_s)) / N

    def obj(w: np.ndarray) -> float:
        return float(w @ cov_s @ w) + l2_reg * tr_scale * float(np.sum(w**2))

    def jac(w: np.ndarray) -> np.ndarray:
        return 2.0 * (cov_s @ w) + 2.0 * l2_reg * tr_scale * w

    res = minimize(
        obj,
        w0,
        method="SLSQP",
        jac=jac,
        bounds=[(0.0, w_max)] * N,
        constraints=_sum_to_one(),
        options={"ftol": SLSQP_FTOL_RISK, "maxiter": SLSQP_MAXITER},
    )
    return project_simplex_bounded(res.x if res.success else w0, w_max=w_max)


def solve_max_sharpe(
    mu: np.ndarray,
    cov: np.ndarray,
    w_max: float = 0.35,
    rf_daily: float = 0.0,
    ann_days: float = ANN_DAYS,
) -> np.ndarray:
    """Maximum annualized Sharpe by SLSQP, started at ERC (SO:104-129)."""
    N = len(mu)
    ex_mu = (mu - rf_daily) * ann_days
    cov_ann = cov * ann_days
    w0 = solve_erc(cov, w_max=w_max)

    def neg_sh(w: np.ndarray) -> float:
        ret = float(w @ ex_mu)
        vol = math.sqrt(max(float(w @ cov_ann @ w), 1e-10))  # parity
        return -ret / vol

    res = minimize(
        neg_sh,
        w0,
        method="SLSQP",
        bounds=[(0.0, w_max)] * N,
        constraints=_sum_to_one(),
        options={"ftol": SLSQP_FTOL_RETURN, "maxiter": SLSQP_MAXITER},
    )
    return project_simplex_bounded(res.x if res.success else w0, w_max=w_max)


def solve_mean_cvar_lp(
    X: np.ndarray,
    mu: np.ndarray,
    alpha: float = 0.95,
    w_max: float = 0.35,
    min_ret_frac: float = 0.50,
) -> np.ndarray:
    """Rockafellar-Uryasev (2000) Mean-CVaR LP by HiGHS (SO:132-169).

    Return target `min(lo + min_ret_frac * (hi - lo), 0.85 hi + 0.15 mean)` of `mu`; when the LP fails, MinVar on
    the Ledoit-Wolf covariance of the scenarios (l2 0.1).
    """
    T, N = X.shape
    R = np.nan_to_num(X.astype(np.float64), nan=0.0)
    mu_eq, mu_hi, mu_lo = float(np.mean(mu)), float(np.max(mu)), float(np.min(mu))
    mu_target = min(mu_lo + min_ret_frac * max(mu_hi - mu_lo, 0.0), 0.85 * mu_hi + 0.15 * mu_eq)  # parity

    n_vars = N + 1 + T
    c = np.zeros(n_vars, dtype=np.float64)
    c[N] = 1.0
    c[N + 1 :] = 1.0 / ((1.0 - alpha) * T)

    A_tail = hstack([csc_matrix(-R), csc_matrix(-np.ones((T, 1))), -sp_eye(T, format="csc")])
    b_tail = np.zeros(T, dtype=np.float64)
    A_ret = csc_matrix(np.hstack([-mu.reshape(1, N), np.zeros((1, 1 + T))]))
    b_ret = np.array([-mu_target], dtype=np.float64)
    A_ub = vstack([A_tail, A_ret]).tocsc()
    b_ub = np.concatenate([b_tail, b_ret])
    A_eq = csc_matrix(np.hstack([np.ones((1, N)), np.zeros((1, 1 + T))]))
    b_eq = np.array([1.0], dtype=np.float64)

    bounds = [(0.0, w_max)] * N + [(-1.0, 1.0)] + [(0.0, None)] * T  # parity: VaR variable in [-1, 1]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if res.success:
        return project_simplex_bounded(res.x[:N], w_max=w_max)
    return solve_min_var(ledoit_wolf_cov(R), w_max=w_max, l2_reg=_CVAR_FALLBACK_L2)


def solve_regularized_return_risk(
    mu: np.ndarray,
    cov: np.ndarray,
    w_prev: np.ndarray,
    w_max: float = 0.35,
    risk_aversion: float = 2.5,
    l2_div: float = 1.0,
    l1_turn: float = 0.02,
    est_err_pen: float = 0.25,
    ann_days: float = ANN_DAYS,
) -> np.ndarray:
    """Annualized mean-variance with an L2 diversification term, a smoothed L1 turnover penalty against `w_prev` and
    a volatility (estimation-error) penalty, by SLSQP started at `w_prev` projected (SO:172-207)."""
    N = len(mu)
    mu_ann = mu * ann_days
    cov_ann = cov * ann_days
    sd_ann = np.sqrt(np.maximum(np.diag(cov_ann), 1e-8))  # parity
    w0 = project_simplex_bounded(w_prev.copy(), w_max=w_max)
    tr_var = float(np.trace(cov_ann)) / N

    def obj(w: np.ndarray) -> float:
        ret = float(w @ mu_ann)
        var = float(w @ cov_ann @ w)
        pen_l2 = l2_div * tr_var * float(np.sum(w**2))
        pen_l1 = l1_turn * float(np.sum(np.sqrt((w - w_prev) ** 2 + 1e-8)))  # parity
        pen_err = est_err_pen * float(w @ sd_ann)
        return -ret + 0.5 * risk_aversion * var + pen_l2 + pen_l1 + pen_err

    res = minimize(
        obj,
        w0,
        method="SLSQP",
        bounds=[(0.0, w_max)] * N,
        constraints=_sum_to_one(),
        options={"ftol": SLSQP_FTOL_RETURN, "maxiter": SLSQP_MAXITER},
    )
    return project_simplex_bounded(res.x if res.success else w0, w_max=w_max)
