"""Recipes shared by the "v27 fixed" notebook's strategies (v27pit_cost_resilient, v27pit_pca_admm): the portfolio
helpers of its cells 14 and 20 (oracles/nb_v27_fixed_298035e; notes-p5 §6.2, §7.1-7.3) that qam cannot reuse.

Public free functions, no variant here (common.variant.discover imports this module and registers nothing).

Ported op for op from the notebook, its quirks included (a "cleaner" version is a parity bug, notes-p5 §6.2):
- `apply_constraints_pit`: 2-D sectors; the sector net is `np.where(sm, W, 0).sum(axis=1)` over all N columns (qam's
  v27 constraints sum the gathered `W[:, sm]`: other last bits, other weights where the 0.15 cap binds);
- `solve_admm_l1_pit`, `solve_admm_proj_pit`: 2-D sectors with one-hot rows in numeric code order, and a thin day
  (fewer than 20 finite scores, or 15 active names) holds the drifted book where v27's solvers leave it empty;
- `method_g_overlay_pit`: v27's Method G scales on top of `apply_constraints_pit`;
- `solve_erc_nb`, `causal_erc_schedule_nb`: the start and the result are clipped and renormalized (no simplex
  projection, so an infeasible cap N·w_max < 1 is exceeded), SLSQP maxiter 160, history end `max(t - purge, 0)`;
- `ledoit_wolf_cov_nb`: `(Xc ** 2).T @ (Xc ** 2)` on two temporaries, where `al.ledoit_wolf_cov` multiplies one
  array by its own transpose, which numpy hands to a symmetric BLAS kernel: other last bits on about a fifth of
  random histories (notes-p5 §6.2 lists it as reused; it held on the synthetic CTX only), and SLSQP amplifies them;
- `nav_cagr_mdd_nb`, `metrics_row_nb`: `nav ** (252 / n)` and a drawdown clipped below only;
- `lo_hac_sharpe_nb`: the autocorrelation terms added by Python's `sum()`, which on floats is Neumaier-compensated
  since Python 3.12, where `pf.lo_hac_sharpe` adds them one by one as v27 does (notes-p5 §6.2 lists it as reused;
  the last bit differs on some series);
- `consolidate_nb`: `zeros_like` the pool's first book, so the result keeps that book's memory layout (Fortran for
  the 24 bases); `co.consolidate_positions` gives the same values in a C-ordered array, and Method G's einsum on F4
  gives other last bits on it (notes-p5 §6.2 lists it as reused; its values held, its layout did not);
- `precompute_causal_ewma_pca`, `solve_factor_risk_admm` (explicit `inv`), `solve_closed_form_l2_pca`
  (`np.linalg.solve`): new in the notebook.

The package-B book builders (cell 16, NB:2010-2116), used by both strategies: `pit_arrays` (cell 16's arrays),
`build_baselines` (the 24 bases, A1, F4, G5, B5, G1), `build_cr_pool` (the signals, the L1 ADMMs, NTB8, Proj15 and the
pool's 5 bp returns) and `build_p3c` (the four ERC ensembles). Each returns its books and schedules under the notebook's
variable names.

Reused from qam, not copied (notes-p5 §6.2; asserted equal in tests/test_pit_recipes.py, on crafted data and on
the notebook's CTX): `co.build_8_strategies_for_score` (`_build_8_sleeves`, whose arrays are
`.to_numpy(dtype=np.float64)` of its frames), `simulator._backtest` (`backtest_weights_daily_full`, through
`backtest_nb`), `cr.xs_zscore` / `cr.causal_ema_panel` /
`cr.causal_kalman_panel(adaptive_phi=True)` (`_xs_z`, `_causal_ema`, `_causal_kalman`: the notebook's filter is always
adaptive), `co.neutralize_beta`, `co.strat_top10_buf`, `pf.sharpe` (the inline Sharpe and `_sh_ann`),
`pf.newey_west_ols`, `pf.ledoit_wolf_sharpe_test`, `pf.ff6_design`.

The notebook's globals (`BOOK_SIZE`, `ANN_DAYS`, `WARMUP_DAYS`, `PURGE_DAYS`, NB:163-166) are keyword parameters
defaulting to the module constants below. Every sector argument is the 2-D point-in-time panel
(`PortfolioInputs.sectors_pit`); a 1-D vector, such as `PortfolioInputs.sectors` (each id's last-date code), would be
look-ahead, and the ports refuse it. Frames built from dicts (the R2 / R5 return panels, the group returns) must be
built as the notebook builds them, `pd.DataFrame({...}, index=dates)`: their block layout decides the bits of the
Ledoit-Wolf covariance the schedules solve on (notes-p3 §9.2).
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from qam.common.types import PortfolioInputs
from qam.portfolio import construction as co
from qam.portfolio import performance as pf
from qam.portfolio.simulator import _backtest
from qam.portfolio.strategies import cost_resilient as cr

BOOK_SIZE = 20_000_000.0  # parity: NB:163
ANN_DAYS = 252.0  # parity: NB:164
WARMUP_DAYS = 252  # parity: NB:165, rows before the first ERC solve and the start of the OOS slice
PURGE_DAYS = 6  # parity: NB:166, the ERC history ends at t - purge
BORROW_ANN = 0.0050  # parity: NB:1951, short borrow in every backtest
IMPACT_ETA = 0.10  # parity: NB:1957, square-root impact coefficient

ADV_FALLBACK, ADV_MIN = 50e6, 1e6  # parity: NB:1649, 1723, 1787, 2383, ADV of a NaN cell and its floor
DRIFT_FLOOR = 0.25  # parity: NB:1654, 1728, 1791, 1856, 2396, 2544, floor on 1 + gross in the drifts
SIGMA_FALLBACK, SIGMA_CLIP = 0.02, (0.005, 0.20)  # parity: NB:1749, 2429, 2559, the ADMMs' sigma
BETA_FALLBACK = 1.0  # parity: NB:1625, 1752, 1797, 1853, 2431, 2561, a NaN beta counts as 1
IC_DAILY = 0.025  # parity: NB:1750-1751, alpha = ic · sigma · score (cell 20 takes it as `ic_daily`)
MIN_GAMMA_GROSS = 0.15  # parity: NB:1751, 2463, 2583, floor on the target gross in gamma
ADMM_MIN_NAMES = 20  # parity: NB:1734, 2412, 2550, fewer finite scores hold the drift
PROJ_MIN_NAMES = 15  # parity: NB:1795, fewer active names hold the drift
FLAT_SD = 1e-12  # parity: NB:1739, 1746, 2418, 2425, 2555
RIDGE = 1e-10  # parity: NB:1763, 1802, 2476, 2481, 2595, 2601
VZ_SD_MIN = 1e-6  # parity: NB:1756, 2439, 2568
ACTIVE_EPS = 1e-10  # parity: NB:1628, 1793, 1861
EXTRA_SD_MIN = 1e-8  # parity: NB:2445, an extra neutral matrix with a smaller std that day is skipped
ADV_BAND = 0.05  # parity: NB:1723, 1787, the cost-resilient ADMMs' per-day trade limit, as a fraction of ADV
PROJ_RHO, PROJ_BOX, PROJ_GROSS = 1.5, 0.025, 1.80  # parity: NB:1789, 1804-1805, 1814

# Method G (NB:1819-1870): v27's MG constants with the notebook's own fallback and NTB limits.
G_VOL_FALLBACK = 0.10  # parity: NB:1828
G_VOL_TARGET, G_VOL_FLOOR, G_SCALE_BOUNDS = 0.09, 0.025, (0.35, 1.35)  # parity: NB:1829
G_START = 25  # parity: NB:1829, 1842, rows held at scale 1
G_DD_FREE, G_DD_SPAN, G_DD_MIN = 0.035, 0.085, 0.45  # parity: NB:1834
G_CVAR_INIT, G_CVAR_START, G_CVAR_WINDOW = 0.01, 65, 63  # parity: NB:1835-1837
G_CVAR_TARGET, G_CVAR_FLOOR, G_CVAR_MIN = 0.0125, 0.005, 0.50  # parity: NB:1839
G1_CLIP = 0.035  # parity: NB:1850, the VT-only overlay's single-name clip
NTB_BETA_TRIGGER, NTB_BETA_TARGET, NTB_GROSS = 0.10, 0.08, 1.80  # parity: NB:1860, 1865, 1867

# Ledoit-Wolf (NB:1872-1886) and ERC (NB:1888-1918)
LW_MIN_ROWS = 5  # parity: NB:1876, fewer rows give 1e-4 I
LW_VAR_FLOOR, LW_EIG_FLOOR = 1e-10, 1e-10  # parity: NB:1875, 1886
LW_D2_MIN, LW_D2_RIDGE, LW_FEW_ROWS = 1e-16, 1e-8, 1e-4  # parity: NB:1881, 1876
ERC_COV_SCALE = 1e4  # parity: NB:1893
ERC_FTOL, ERC_MAXITER = 1e-11, 160  # parity: NB:1898 (v27's al.solve_erc runs 180)
ERC_REBAL = 21  # parity: NB:1909
ERC_MIN_HISTORY = 20  # parity: NB:1911

# The factor-risk ADMM's vol target (NB:2400-2406)
FVT_START, FVT_LONG = 30, 63  # parity: NB:2400, 2402
FVT_VOL_FLOOR = 0.012  # parity: NB:2403
FVT_GROSS_SLACK, FVT_GROSS_FLOOR = 1.25, 2.00  # parity: NB:2493, the ADMM's gross cap under the vol target

HAC_LAGS, HAC_MIN_OBS, HAC_SD_MIN, HAC_VAR_MIN, HAC_DENOM_MIN = 5, 20, 1e-12, 1e-16, 0.25  # parity: NB:1968-1974
NAV_FLOOR = -0.95  # parity: NB:2129-2130, a day's loss is clipped here before compounding
TURNOVER_TO_1WAY = 50.0  # parity: NB:2134, mean daily traded · 50 = one-way turnover (%/day)


def _check_2d(sectors: np.ndarray, shape: tuple[int, int], name: str) -> None:
    if np.ndim(sectors) != 2 or np.shape(sectors) != shape:
        raise ValueError(
            f"{name} must be the 2-D point-in-time sector panel {shape} (PortfolioInputs.sectors_pit), got shape "
            f"{np.shape(sectors)}: a 1-D vector (PortfolioInputs.sectors) is each id's last-date code, look-ahead"
        )


# --- backtest and metrics (NB:1933-1966, 2123-2144) ---


def backtest_nb(
    W: np.ndarray,
    r1_np: np.ndarray,
    dates: pd.DatetimeIndex,
    cost_bps: float = 2.0,
    adv20_np: np.ndarray | None = None,
    sigma_np: np.ndarray | None = None,
    rf_np: np.ndarray | None = None,
    book_size: float = BOOK_SIZE,
) -> dict[str, pd.Series]:
    """backtest_weights_daily_full (NB:1933-1966) through qam's own `simulator._backtest`, with the notebook's
    borrow and impact (its first five series, `gross` to `gross_exp`, are the notebook's). Without ADV and sigma there
    is no impact; without rf, financing is the spread alone."""
    return _backtest(
        W,
        r1_np,
        dates,
        cost_bps=cost_bps,
        adv20_np=adv20_np,
        sigma_np=sigma_np,
        rf_np=rf_np,
        book_size=book_size,
        short_borrow_ann=BORROW_ANN,
        impact_eta=IMPACT_ETA,
        inception_zero_trade=False,
    )


def lo_hac_sharpe_nb(r: pd.Series, max_lag: int = HAC_LAGS, *, ann_days: float = ANN_DAYS) -> float:
    """_lo_hac_sharpe (NB:1968-1974): Lo's autocorrelation-adjusted annualized Sharpe of the non-NaN values, 0 on
    fewer than 20 values or a flat series. The lag terms go through the built-in `sum` (compensated on floats), as in
    the notebook."""
    x = r.dropna().to_numpy(dtype=np.float64)
    sd = float(x.std(ddof=1))
    if len(x) < HAC_MIN_OBS or sd < HAC_SD_MIN:
        return 0.0
    xc = x - float(x.mean())
    var = float(np.dot(xc, xc))
    rho_sum = (
        sum((1.0 - k / (max_lag + 1.0)) * float(np.dot(xc[k:], xc[:-k]) / var) for k in range(1, max_lag + 1))
        if var > HAC_VAR_MIN
        else 0.0
    )
    return float((x.mean() / sd * math.sqrt(ann_days)) / math.sqrt(max(1.0 + 2.0 * rho_sum, HAC_DENOM_MIN)))


def nav_cagr_mdd_nb(r: pd.Series, ann_days: float = ANN_DAYS) -> tuple[pd.Series, float, float]:
    """(NAV, CAGR %, compounded max drawdown %) as the notebook's metric rows compute them (NB:2129-2133, 2750-2752):
    each loss clipped at -0.95 (no cap above), CAGR as `nav ** (ann / n)`, the high-water mark floored at 1."""
    nav = (1.0 + r.clip(lower=NAV_FLOOR)).cumprod()
    cagr = float((nav.iloc[-1] ** (ann_days / len(r)) - 1.0) * 100.0)
    mdd = float(-(nav / np.maximum.accumulate(np.maximum(nav, 1.0)) - 1.0).min() * 100.0)
    return nav, cagr, mdd


def metrics_row_nb(
    name: str,
    group: str,
    W: np.ndarray,
    *,
    r1_np: np.ndarray,
    dates: pd.DatetimeIndex,
    adv_np: np.ndarray,
    sig_np: np.ndarray,
    rf_np: np.ndarray,
    X_ff: np.ndarray,
    rf_oos: np.ndarray,
    sl_oos: slice,
    book_size: float = BOOK_SIZE,
    ann_days: float = ANN_DAYS,
    rnd: Callable[..., Any] = round,
) -> tuple[dict[str, Any], dict[str, pd.Series], dict[str, pd.Series]]:
    """Cell 16's `_metrics_row(name, group, W)` (NB:2123-2144) with its globals as arguments: the row and the full
    2 bp and 5 bp backtests. `X_ff` is `pf.ff6_design` of the OOS FF6 rows, `rf_oos` their rf, `sl_oos` the OOS
    slice `slice(WARMUP_DAYS, None)`. `rnd` rounds each value (`round`; `cost_resilient.keep` for the unrounded
    table)."""
    bt2 = backtest_nb(W, r1_np, dates, cost_bps=2.0, adv20_np=adv_np, sigma_np=sig_np, rf_np=rf_np, book_size=book_size)
    bt5 = backtest_nb(W, r1_np, dates, cost_bps=5.0, adv20_np=adv_np, sigma_np=sig_np, rf_np=rf_np, book_size=book_size)
    rg, r2, r5 = bt2["gross"].iloc[sl_oos], bt2["net"].iloc[sl_oos], bt5["net"].iloc[sl_oos]
    ra2, ra5 = bt2["net_allin"].iloc[sl_oos], bt5["net_allin"].iloc[sl_oos]
    _nav2, cagr2, mdd2 = nav_cagr_mdd_nb(r2, ann_days)
    _nav5, _cagr5, mdd5 = nav_cagr_mdd_nb(r5, ann_days)
    d1w = float(bt2["traded"].iloc[sl_oos].mean() * TURNOVER_TO_1WAY)
    ff = pf.newey_west_ols(r2.to_numpy(dtype=np.float64) - rf_oos, X_ff, max_lag=5)
    b_ff, t_ff = ff["beta"], ff["tstat"]
    row = {
        "Strategy": name, "Group": group,
        "Gross_Sh": rnd(pf.sharpe(rg, ann_days), 3), "Net2_Sh": rnd(pf.sharpe(r2, ann_days), 3),
        "Net5_Sh": rnd(pf.sharpe(r5, ann_days), 3), "AllIn2_Sh": rnd(pf.sharpe(ra2, ann_days), 3),
        "AllIn5_Sh": rnd(pf.sharpe(ra5, ann_days), 3), "HAC2_Sh": rnd(lo_hac_sharpe_nb(r2, ann_days=ann_days), 3),
        "CAGR2(%)": rnd(cagr2, 2), "CompMDD2(%)": rnd(mdd2, 2), "CompMDD5(%)": rnd(mdd5, 2),
        "1Way(%/d)": rnd(d1w, 2), "FF6_Alpha2(%)": rnd(float(b_ff[0] * ann_days * 100.0), 2),
        "FF6_t": rnd(float(t_ff[0]), 2),
    }  # fmt: skip
    return row, bt2, bt5


# --- constraints and overlays (NB:1603-1656, 1819-1870) ---


def apply_constraints_pit(
    W_in: np.ndarray,
    beta_np: np.ndarray | None = None,
    sectors_2d: np.ndarray | None = None,
    adv_np: np.ndarray | None = None,
    r1d_np: np.ndarray | None = None,
    max_single_w: float | None = 0.025,
    max_gross: float | None = 1.80,
    max_abs_beta: float | None = 0.08,
    max_sector_net: float | None = 0.15,
    max_adv_frac: float | None = 0.05,
    *,
    book_size: float = BOOK_SIZE,
) -> np.ndarray:
    """_apply_constraints_pit (NB:1603-1656): clip, per-sector net cap on the 2-D sectors (codes in numeric order,
    pro rata on the offending leg), beta cap (rows with >= 10 active names), clip again, gross cap, then the ADV band
    against the drifted previous row. A None limit (or input) skips its step."""
    W = np.nan_to_num(W_in.astype(np.float64), nan=0.0)
    T, _N = W.shape
    if max_single_w is not None:
        W = np.clip(W, -max_single_w, max_single_w)
    if max_sector_net is not None and sectors_2d is not None:
        _check_2d(sectors_2d, W.shape, "sectors_2d")
        uniq_s = np.unique(sectors_2d)
        for sec in uniq_s:
            sm = sectors_2d == sec
            sec_net = np.where(sm, W, 0.0).sum(axis=1)
            for t in np.nonzero(sec_net > max_sector_net)[0]:
                m = sm[t]
                pos = np.maximum(W[t, m], 0.0)
                W[t, m] -= (pos / max(float(pos.sum()), 1e-12)) * (sec_net[t] - max_sector_net)
            for t in np.nonzero(sec_net < -max_sector_net)[0]:
                m = sm[t]
                neg = np.maximum(-W[t, m], 0.0)
                W[t, m] += (neg / max(float(neg.sum()), 1e-12)) * (-sec_net[t] - max_sector_net)
    if max_abs_beta is not None and beta_np is not None:
        B = np.nan_to_num(beta_np, nan=BETA_FALLBACK)
        for t in range(T):
            w_t = W[t]
            act = np.abs(w_t) > ACTIVE_EPS
            if act.sum() < 10:  # parity: NB:1629
                continue
            pb = float(np.dot(w_t, B[t]))
            if abs(pb) > max_abs_beta:
                ba = B[t, act]
                bc = ba - ba.mean()
                den = float(np.dot(bc, bc))
                if den > 1e-10:  # parity: NB:1636
                    w_new = w_t.copy()
                    w_new[act] -= ((pb - math.copysign(max_abs_beta, pb)) / den) * bc
                    g_old, g_new = float(np.abs(w_t).sum()), float(np.abs(w_new).sum())
                    if g_new > 1e-12:  # parity: NB:1640
                        w_new *= g_old / g_new
                    W[t] = w_new
    if max_single_w is not None:
        W = np.clip(W, -max_single_w, max_single_w)
    if max_gross is not None:
        g = np.abs(W).sum(axis=1)
        W = W * np.where(g > max_gross, max_gross / np.maximum(g, 1e-12), 1.0)[:, None]
    if max_adv_frac is not None and adv_np is not None and r1d_np is not None:
        ADV = np.maximum(np.nan_to_num(adv_np, nan=ADV_FALLBACK), ADV_MIN)
        R = np.nan_to_num(r1d_np, nan=0.0)
        max_dw = (max_adv_frac * ADV) / book_size
        for t in range(1, T):
            gp = float(np.dot(W[t - 1], R[t - 1]))
            dr = W[t - 1] * (1.0 + R[t - 1]) / max(1.0 + gp, DRIFT_FLOOR)
            W[t] = dr + np.clip(W[t] - dr, -max_dw[t], max_dw[t])
    return W


def method_g_overlay_pit(
    W0: np.ndarray,
    sectors_2d: np.ndarray,
    r1_np: np.ndarray,
    adv_np: np.ndarray,
    beta_np: np.ndarray,
    smooth_deadband: float = 0.0,
    smooth_ema: float = 1.0,
    post_ntb: float = 0.0,
    full_constraints: bool = True,
    *,
    ann_days: float = ANN_DAYS,
    book_size: float = BOOK_SIZE,
) -> np.ndarray:
    """_apply_method_g_overlay (NB:1819-1870), with `sectors_2d` in place of the notebook's `ctx` (it reads only
    `ctx.sectors`, the 2-D panel). Vol-target scale (from row 25), times the drawdown and CVaR scales when
    `full_constraints`; optional deadband / EMA smoothing; then the PIT constraints (full: their defaults; else the
    0.035 clip only); then an optional no-trade band with a beta and gross repair."""
    T = W0.shape[0]
    pr_ = np.einsum("ij,ij->i", W0, r1_np)
    rs = pd.Series(pr_)
    v20 = rs.rolling(20, min_periods=10).std().shift(1).to_numpy() * math.sqrt(ann_days)  # parity: NB:1826
    v63 = rs.rolling(63, min_periods=20).std().shift(1).to_numpy() * math.sqrt(ann_days)  # parity: NB:1827
    vh = np.where(np.isfinite(v20) & np.isfinite(v63), np.maximum(v20, 0.5 * v20 + 0.5 * v63), G_VOL_FALLBACK)
    sc = np.clip(G_VOL_TARGET / np.maximum(vh, G_VOL_FLOOR), *G_SCALE_BOUNDS)
    sc[:G_START] = 1.0
    if full_constraints:
        nav = np.cumprod(1.0 + np.clip(pr_, -0.5, 1.0))  # parity: NB:1831
        hwm = np.maximum.accumulate(np.maximum(nav, 1.0))
        dd_lag = np.zeros(T)
        dd_lag[1:] = -(nav[:-1] / hwm[:-1] - 1.0)
        sc *= np.clip(1.0 - np.maximum(dd_lag - G_DD_FREE, 0.0) / G_DD_SPAN, G_DD_MIN, 1.0)
        cv = np.full(T, G_CVAR_INIT)
        for t in range(G_CVAR_START, T):
            win = pr_[t - G_CVAR_WINDOW : t]
            q05 = np.percentile(win, 5.0)
            cv[t] = max(-float(win[win <= q05].mean()), 1e-4)  # parity: NB:1838
        sc *= np.clip(G_CVAR_TARGET / np.maximum(cv, G_CVAR_FLOOR), G_CVAR_MIN, 1.0)
    if smooth_deadband > 0.0 or smooth_ema < 1.0:
        sc_sm = np.ones(T)
        cur = 1.0
        for t in range(G_START, T):
            if abs(sc[t] - cur) / max(cur, 1e-6) > smooth_deadband:  # parity: NB:1843
                cur = smooth_ema * sc[t] + (1.0 - smooth_ema) * cur
            sc_sm[t] = cur
        sc = sc_sm
    if full_constraints:
        W = apply_constraints_pit(
            W0 * sc[:, None], beta_np=beta_np, sectors_2d=sectors_2d, adv_np=adv_np, r1d_np=r1_np, book_size=book_size
        )
    else:
        W = apply_constraints_pit(
            W0 * sc[:, None], max_single_w=G1_CLIP, max_gross=None, max_abs_beta=None, max_sector_net=None,
            max_adv_frac=None, book_size=book_size,
        )  # fmt: skip
    if post_ntb > 0.0:
        W_out = np.zeros_like(W)
        W_out[0] = W[0]
        B = np.nan_to_num(beta_np, nan=BETA_FALLBACK)
        for t in range(1, T):
            gp = float(np.dot(W_out[t - 1], r1_np[t - 1]))
            dr = W_out[t - 1] * (1.0 + r1_np[t - 1]) / max(1.0 + gp, DRIFT_FLOOR)
            diff = W[t] - dr
            w = dr + np.sign(diff) * np.maximum(np.abs(diff) - post_ntb, 0.0)
            pb = float(np.dot(w, B[t]))
            if abs(pb) > NTB_BETA_TRIGGER:
                act = np.abs(w) > ACTIVE_EPS
                if act.sum() >= 10:  # parity: NB:1862
                    bc = B[t, act] - B[t, act].mean()
                    den = float(np.dot(bc, bc))
                    if den > 1e-10:  # parity: NB:1865
                        w[act] -= ((pb - math.copysign(NTB_BETA_TARGET, pb)) / den) * bc
            g = float(np.abs(w).sum())
            if g > NTB_GROSS:
                w *= NTB_GROSS / g
            W_out[t] = w
        W = W_out
    return W


# --- the cost-resilient ADMMs (NB:1712-1817) ---


def solve_admm_l1_pit(
    score_df: pd.DataFrame,
    sigma_np: np.ndarray,
    beta_np: np.ndarray,
    sec_2d: np.ndarray,
    r1_np: np.ndarray,
    adv_np: np.ndarray,
    tail_deadzone: float = 0.80,
    base_gross: float = 1.80,
    l1_cost_bps: float = 4.0,
    max_single_w: float = 0.025,
    max_gross: float = 2.00,
    n_iter: int = 35,
    *,
    book_size: float = BOOK_SIZE,
) -> np.ndarray:
    """_solve_admm_l1 (NB:1712-1780): each day, the tail-deadzone z-scores as alpha, a diagonal risk with
    gamma from `base_gross`, exact sector (2-D, numeric code order), beta and vol neutrality through a Cholesky KKT
    solve, an L1 trade penalty around the drifted book, the box and ADV band, the gross cap; `n_iter` fixed ADMM
    iterations. A thin (< 20 finite scores) or flat day holds the drifted book."""
    S_raw = score_df.to_numpy(dtype=np.float64)
    T, N = S_raw.shape
    _check_2d(sec_2d, (T, N), "sec_2d")
    uniq_s = np.unique(sec_2d)
    K_sec = len(uniq_s)
    sec_idx = np.searchsorted(uniq_s, sec_2d)
    l1_cost = l1_cost_bps / 1e4
    max_dw = (ADV_BAND * np.maximum(np.nan_to_num(adv_np, nan=ADV_FALLBACK), ADV_MIN)) / book_size
    W = np.zeros((T, N), dtype=np.float64)
    for t in range(T):
        if t > 0:
            gp = float(np.dot(W[t - 1], r1_np[t - 1]))
            w_dr = W[t - 1] * (1.0 + r1_np[t - 1]) / max(1.0 + gp, DRIFT_FLOOR)
        else:
            w_dr = np.zeros(N, dtype=np.float64)
        sc_t = S_raw[t]
        act = np.isfinite(sc_t)
        n_act = int(act.sum())
        if n_act < ADMM_MIN_NAMES:
            W[t] = w_dr
            continue
        z_sc = sc_t[act]
        sd_z = float(np.std(z_sc))
        if sd_z < FLAT_SD:
            W[t] = w_dr
            continue
        z_sc = (z_sc - float(np.mean(z_sc))) / sd_z
        if tail_deadzone > 0.0:
            ts = np.sign(z_sc) * np.maximum(np.abs(z_sc) - tail_deadzone, 0.0)
            ts_sd = float(np.std(ts))
            if ts_sd > FLAT_SD:
                ts = (ts - float(np.mean(ts))) / ts_sd
        else:
            ts = z_sc
        sig = np.clip(np.nan_to_num(sigma_np[t, act], nan=SIGMA_FALLBACK), *SIGMA_CLIP)
        alpha = IC_DAILY * sig * ts
        gam_t = max(IC_DAILY * float(np.sum(np.abs(ts) / sig)) / max(base_gross, MIN_GAMMA_GROSS), 1.0)
        beta = np.nan_to_num(beta_np[t, act], nan=BETA_FALLBACK)
        w0 = w_dr[act]
        Sa = np.zeros((K_sec, n_act), dtype=np.float64)
        Sa[sec_idx[t, act], np.arange(n_act)] = 1.0
        vz = (sig - sig.mean()) / max(float(sig.std()), VZ_SD_MIN)
        C = np.vstack([Sa[Sa.sum(axis=1) > 0], (beta - beta.mean()).reshape(1, -1), vz.reshape(1, -1)])
        K_c = C.shape[0]
        diag_q = gam_t * (sig**2)
        rho = max(float(np.median(diag_q)) * 1.5, 1e-3)  # parity: NB:1760
        inv_D = 1.0 / (diag_q + rho)
        M = (C * inv_D[None, :]) @ C.T
        M[np.arange(K_c), np.arange(K_c)] += RIDGE
        L_chol = np.linalg.cholesky(M)
        lo = np.maximum(-max_single_w, w0 - max_dw[t, act]) if t > 0 else np.full(n_act, -max_single_w)
        hi = np.minimum(max_single_w, w0 + max_dw[t, act]) if t > 0 else np.full(n_act, max_single_w)
        z_cur, u_cur = w0.copy(), np.zeros(n_act, dtype=np.float64)
        tau = l1_cost / rho
        for _ in range(n_iter):
            d_rhs = inv_D * (alpha + rho * (z_cur - u_cur))
            nu = np.linalg.solve(L_chol.T, np.linalg.solve(L_chol, C @ d_rhs))
            w_cur = d_rhs - inv_D * (C.T @ nu)
            v = w_cur + u_cur - w0
            z_next = np.clip(w0 + np.sign(v) * np.maximum(np.abs(v) - tau, 0.0), lo, hi)
            gr = float(np.abs(z_next).sum())
            if gr > max_gross:
                z_next *= max_gross / gr
            u_cur = u_cur + (w_cur - z_next)
            z_cur = z_next
        W[t, act] = z_cur
    return W


def solve_admm_proj_pit(
    W_tar: np.ndarray,
    beta_np: np.ndarray,
    sec_2d: np.ndarray,
    r1_np: np.ndarray,
    adv_np: np.ndarray,
    l1_weight: float = 0.0015,
    n_iter: int = 25,
    *,
    book_size: float = BOOK_SIZE,
) -> np.ndarray:
    """_solve_admm_proj (NB:1782-1817): each day, the nearest book to the target under exact sector (2-D) and beta
    neutrality, an L1 trade penalty around the drifted book, the 0.025 box, the ADV band and the 1.80 gross cap
    (rho 1.5, `n_iter` iterations). Fewer than 15 active names (target or drift) hold the drifted book."""
    T, N = W_tar.shape
    _check_2d(sec_2d, (T, N), "sec_2d")
    uniq_s = np.unique(sec_2d)
    K_sec = len(uniq_s)
    sec_idx = np.searchsorted(uniq_s, sec_2d)
    max_dw = (ADV_BAND * np.maximum(np.nan_to_num(adv_np, nan=ADV_FALLBACK), ADV_MIN)) / book_size
    W = np.zeros((T, N), dtype=np.float64)
    rho = PROJ_RHO
    inv_d = 1.0 / (1.0 + rho)
    tau = l1_weight / rho
    for t in range(T):
        w_dr = (
            W[t - 1] * (1.0 + r1_np[t - 1]) / max(1.0 + float(np.dot(W[t - 1], r1_np[t - 1])), DRIFT_FLOOR)
            if t > 0
            else np.zeros(N)
        )
        wt_full = np.nan_to_num(W_tar[t], nan=0.0)
        act = (np.abs(wt_full) > ACTIVE_EPS) | (np.abs(w_dr) > ACTIVE_EPS)
        n_act = int(act.sum())
        if n_act < PROJ_MIN_NAMES:
            W[t] = w_dr
            continue
        wt, w0 = wt_full[act], w_dr[act]
        beta = np.nan_to_num(beta_np[t, act], nan=BETA_FALLBACK)
        Sa = np.zeros((K_sec, n_act), dtype=np.float64)
        Sa[sec_idx[t, act], np.arange(n_act)] = 1.0
        C = np.vstack([Sa[Sa.sum(axis=1) > 0], (beta - beta.mean()).reshape(1, -1)])
        K_c = C.shape[0]
        M = (C @ C.T) * inv_d
        M[np.arange(K_c), np.arange(K_c)] += RIDGE
        L_chol = np.linalg.cholesky(M)
        lo = np.maximum(-PROJ_BOX, w0 - max_dw[t, act]) if t > 0 else np.full(n_act, -PROJ_BOX)
        hi = np.minimum(PROJ_BOX, w0 + max_dw[t, act]) if t > 0 else np.full(n_act, PROJ_BOX)
        z_cur, u_cur = w0.copy(), np.zeros(n_act)
        for _ in range(n_iter):
            d_rhs = inv_d * (wt + rho * (z_cur - u_cur))
            nu = np.linalg.solve(L_chol.T, np.linalg.solve(L_chol, C @ d_rhs))
            w_cur = d_rhs - inv_d * (C.T @ nu)
            v = w_cur + u_cur - w0
            z_next = np.clip(w0 + np.sign(v) * np.maximum(np.abs(v) - tau, 0.0), lo, hi)
            gr = float(np.abs(z_next).sum())
            if gr > PROJ_GROSS:
                z_next *= PROJ_GROSS / gr
            u_cur = u_cur + (w_cur - z_next)
            z_cur = z_next
        W[t, act] = z_cur
    return W


# --- ERC (NB:1872-1918) ---


def ledoit_wolf_cov_nb(X: np.ndarray) -> np.ndarray:
    """_ledoit_wolf_cov (NB:1872-1886): Ledoit-Wolf shrinkage toward a scaled identity, NaN as 0. One column: its
    sample variance (floor 1e-10); fewer than 5 rows: 1e-4 I; a target distance below 1e-16: S + 1e-8 I; else the
    symmetrized shrunk matrix with its eigenvalues floored at 1e-10. v27's formula, with the notebook's ops."""
    X = np.nan_to_num(X.astype(np.float64), nan=0.0)
    T, N = X.shape
    if N == 1:
        return np.array([[max(float(np.var(X, ddof=1)), LW_VAR_FLOOR)]])
    if T < LW_MIN_ROWS:
        return np.eye(N) * LW_FEW_ROWS
    Xc = X - X.mean(axis=0, keepdims=True)
    S = (Xc.T @ Xc) / T
    F = (float(np.trace(S)) / N) * np.eye(N)
    d2 = float(np.sum((S - F) ** 2))
    if d2 < LW_D2_MIN:
        return S + LW_D2_RIDGE * np.eye(N)
    # Two temporaries, not one array and its transpose: the product goes to the general BLAS kernel, as in the
    # notebook (one buffer would take the symmetric kernel, with other last bits).
    phi = float(np.sum(((Xc**2).T @ (Xc**2)) / T - S**2)) / T
    sh = float(np.clip(phi / d2, 0.0, 1.0))
    cov = 0.5 * ((1.0 - sh) * S + sh * F)
    cov = cov + cov.T
    ev, eu = np.linalg.eigh(cov)
    return (eu * np.maximum(ev, LW_EIG_FLOOR)) @ eu.T


def solve_erc_nb(cov: np.ndarray, w_max: float = 0.45) -> np.ndarray:
    """_solve_erc (NB:1888-1900): equal risk contribution by SLSQP on `cov * 1e4` (maxiter 160) from the clipped,
    renormalized inverse vol; the result (or the start, when SLSQP fails) clipped to [0, w_max] and renormalized,
    so an infeasible cap (N·w_max < 1) is exceeded."""
    N = cov.shape[0]
    if N == 1:
        return np.array([1.0])
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-12))  # parity: NB:1891
    w0 = np.clip((1.0 / sd) / np.sum(1.0 / sd), 0.0, w_max)
    w0 /= w0.sum()
    cs = cov * ERC_COV_SCALE

    def obj(w: np.ndarray) -> float:
        Sw = cs @ w
        pv = max(float(w @ Sw), 1e-12)  # parity: NB:1895
        return float(np.sum(((w * Sw) / pv - 1.0 / N) ** 2)) * 1e4  # parity: NB:1896

    res = minimize(
        obj,
        w0,
        method="SLSQP",
        bounds=[(0.0, w_max)] * N,
        constraints=[{"type": "eq", "fun": lambda w: float(w.sum() - 1.0)}],
        options={"ftol": ERC_FTOL, "maxiter": ERC_MAXITER},
    )
    w = np.clip(res.x if res.success else w0, 0.0, w_max)
    return w / max(float(w.sum()), 1e-12)


def causal_erc_schedule_nb(
    ret_df: pd.DataFrame,
    dates: pd.DatetimeIndex | np.ndarray,
    w_max: float = 0.45,
    ema_alpha: float = 0.40,
    hyst_tau: float = 0.02,
    *,
    warmup: int = WARMUP_DAYS,
    purge: int = PURGE_DAYS,
) -> pd.DataFrame:
    """_causal_erc_schedule (NB:1902-1918): equal weights before `warmup`; at `warmup` and every 21 rows after, the
    ERC of the Ledoit-Wolf covariance of rows `[0, max(t - purge, 0))` (skipped below 20 rows), EMA-blended with the
    current weights after the first solve and renormalized (also without an EMA), kept unless its L1 move is below
    `hyst_tau`."""
    R = ret_df.to_numpy(dtype=np.float64)
    T, N = R.shape
    sched = np.zeros((T, N), dtype=np.float64)
    w_cur = np.ones(N, dtype=np.float64) / N
    sched[:warmup] = w_cur
    for t in range(warmup, T):
        if t == warmup or ((t - warmup) % ERC_REBAL == 0):
            end_i = max(t - purge, 0)
            if end_i >= ERC_MIN_HISTORY:
                wt = solve_erc_nb(ledoit_wolf_cov_nb(R[:end_i]), w_max=w_max)
                wb = ema_alpha * wt + (1.0 - ema_alpha) * w_cur if (t > warmup and ema_alpha < 1.0) else wt
                wb /= max(float(wb.sum()), 1e-12)
                if not (t > warmup and hyst_tau > 0.0 and float(np.abs(wb - w_cur).sum()) < hyst_tau):
                    w_cur = wb
        sched[t] = w_cur
    return pd.DataFrame(sched, index=dates, columns=ret_df.columns)


# --- the PCA-ADMM frontier (NB:2316-2608) ---


def precompute_causal_ewma_pca(
    r1_mat: np.ndarray,
    n_pca: int = 40,
    window: int = 252,
    rebal: int = 21,
    halflife: float = 126.0,
) -> tuple[list[np.ndarray | None], list[np.ndarray | None]]:
    """precompute_causal_ewma_pca (NB:2316-2344): from row `window` on, every `rebal` rows, the top `n_pca` factors
    (loadings V [N, k], eigenvalues lam [k], k = min(n_pca, rank)) of the EWMA-weighted (half-life `halflife`) and
    demeaned returns of rows `[t - window, t)`, NaN as 0 and clipped to +-0.25; held until the next refresh. Rows
    before `window` (or every row, for n_pca <= 0) hold None: a diagonal risk model."""
    T, _N = r1_mat.shape
    V_list: list[np.ndarray | None] = [None] * T
    lam_list: list[np.ndarray | None] = [None] * T
    if n_pca <= 0:
        return V_list, lam_list
    V_cur, lam_cur, last_t = None, None, -999  # parity: NB:2329
    ages = np.arange(window - 1, -1, -1, dtype=np.float64)
    w = np.exp(-math.log(2.0) * ages / max(halflife, 1.0))
    w /= float(w.sum())
    w_col, sqrt_w = w[:, None], np.sqrt(w)[:, None]
    for t in range(T):
        if t >= window and (t - last_t >= rebal or V_cur is None):
            R_win = np.clip(np.nan_to_num(r1_mat[t - window : t], nan=0.0), -0.25, 0.25)  # parity: NB:2336
            mu = (R_win * w_col).sum(axis=0, keepdims=True)
            _u, s_vals, vt = np.linalg.svd((R_win - mu) * sqrt_w, full_matrices=False)
            k_eff = min(n_pca, len(s_vals))
            lam_cur = (s_vals[:k_eff] ** 2).copy()
            V_cur = vt[:k_eff].T.copy()
            last_t = t
        V_list[t], lam_list[t] = V_cur, lam_cur
    return V_list, lam_list


def _sector_rows(sec_2d: np.ndarray, T: int, N: int) -> tuple[int, np.ndarray]:
    _check_2d(sec_2d, (T, N), "sec_2d")
    sec_arr = np.asarray(sec_2d)
    uniq_secs = np.unique(sec_arr)
    return len(uniq_secs), np.searchsorted(uniq_secs, sec_arr)


def solve_factor_risk_admm(
    score_df: pd.DataFrame,
    sigma_mat: np.ndarray,
    beta_mat: np.ndarray,
    sec_2d: np.ndarray,
    r1_mat: np.ndarray,
    adv_mat: np.ndarray | None = None,
    pca_cache: tuple[list[np.ndarray | None], list[np.ndarray | None]] | None = None,
    n_pca: int = 0,
    pca_risk_mult: float = 0.0,
    idio_var_frac: float = 1.0,
    extra_neutral_mats: list[np.ndarray] | None = None,
    tail_deadzone: float = 0.0,
    base_gross: float = 1.80,
    l1_cost_bps: float = 5.0,
    ic_daily: float = 0.025,
    vol_target_ann: float | None = None,
    vol_deadband: float = 0.12,
    vol_ema: float = 0.25,
    vol_scale_bounds: tuple[float, float] = (0.50, 1.80),
    max_single_w: float = 0.025,
    max_gross: float = 2.40,
    max_adv_frac: float = 0.05,
    n_iter: int = 35,
    *,
    ann_days: float = ANN_DAYS,
    book_size: float = BOOK_SIZE,
) -> np.ndarray:
    """solve_factor_risk_admm (NB:2347-2509), notes-p5 §7.2: the L1 ADMM with a factor risk model
    `idio_var_frac·diag(σ²) + U Uᵀ` (PCA cache, Woodbury with explicit `inv`), exact neutrality to the 2-D sectors,
    beta, vol and each `extra_neutral_mats` panel, and a causal vol target updated before the thin-day check. A thin
    (< 20 finite scores) or flat day holds the drifted book. Only the notebook's 2-D sector branch is ported."""
    S_raw = score_df.to_numpy(dtype=np.float64)
    T, N = S_raw.shape
    K_sec, sec_idx = _sector_rows(sec_2d, T, N)

    l1_cost = l1_cost_bps / 1e4
    max_dw_mat = (
        None
        if adv_mat is None
        else (max_adv_frac * np.maximum(np.nan_to_num(adv_mat, nan=ADV_FALLBACK), ADV_MIN)) / book_size
    )
    W = np.zeros((T, N), dtype=np.float64)
    port_rets = np.zeros(T, dtype=np.float64)
    g_scale = 1.0

    use_pca_cfg = (pca_cache is not None) and (n_pca > 0) and (pca_risk_mult > 0.0)
    V_list = pca_cache[0] if use_pca_cfg else None
    lam_list = pca_cache[1] if use_pca_cfg else None

    for t in range(T):
        if t > 0:
            gp = float(np.dot(W[t - 1], r1_mat[t - 1]))
            port_rets[t - 1] = gp
            w_dr = W[t - 1] * (1.0 + r1_mat[t - 1]) / max(1.0 + gp, DRIFT_FLOOR)
        else:
            w_dr = np.zeros(N, dtype=np.float64)

        if vol_target_ann is not None and t >= FVT_START:
            v20 = float(np.std(port_rets[max(0, t - 20) : t], ddof=1)) * math.sqrt(ann_days)  # parity: NB:2401
            v63 = (
                float(np.std(port_rets[max(0, t - FVT_LONG) : t], ddof=1)) * math.sqrt(ann_days)
                if t >= FVT_LONG
                else v20
            )
            vhat = max(0.5 * v20 + 0.5 * v63, FVT_VOL_FLOOR)
            raw_sc = float(np.clip(vol_target_ann / vhat, vol_scale_bounds[0], vol_scale_bounds[1]))
            if abs(raw_sc - g_scale) / max(g_scale, 1e-6) > vol_deadband:  # parity: NB:2405
                g_scale = vol_ema * raw_sc + (1.0 - vol_ema) * g_scale

        tgt_gross_t = base_gross * g_scale
        sc_t = S_raw[t]
        act = np.isfinite(sc_t)
        n_act = int(act.sum())
        if n_act < ADMM_MIN_NAMES:
            W[t] = w_dr
            continue

        z_sc = sc_t[act]
        sd_z = float(np.std(z_sc))
        if sd_z < FLAT_SD:
            W[t] = w_dr
            continue
        z_sc = (z_sc - float(np.mean(z_sc))) / sd_z
        if tail_deadzone > 0.0:
            ts = np.sign(z_sc) * np.maximum(np.abs(z_sc) - tail_deadzone, 0.0)
            ts_sd = float(np.std(ts))
            ts = (ts - float(np.mean(ts))) / ts_sd if ts_sd > FLAT_SD else ts
        else:
            ts = z_sc

        sig = np.clip(np.nan_to_num(sigma_mat[t, act], nan=SIGMA_FALLBACK), *SIGMA_CLIP)
        alpha = ic_daily * sig * ts
        beta = np.nan_to_num(beta_mat[t, act], nan=BETA_FALLBACK)
        w0 = w_dr[act]

        Sa = np.zeros((K_sec, n_act), dtype=np.float64)
        Sa[sec_idx[t, act], np.arange(n_act)] = 1.0
        vz = (sig - float(sig.mean())) / max(float(sig.std()), VZ_SD_MIN)
        c_rows = [Sa[Sa.sum(axis=1) > 0], (beta - float(beta.mean())).reshape(1, -1), vz.reshape(1, -1)]
        if extra_neutral_mats:
            for em in extra_neutral_mats:
                ev = np.nan_to_num(em[t, act], nan=0.0)
                esd = float(np.std(ev))
                if esd > EXTRA_SD_MIN:
                    c_rows.append(((ev - float(np.mean(ev))) / esd).reshape(1, -1))
        C = np.vstack(c_rows)
        K_c = C.shape[0]

        d_base = idio_var_frac * (sig**2)
        inv_d0 = 1.0 / d_base
        use_pca = (V_list is not None) and (V_list[t] is not None)
        if use_pca:
            k_eff = min(n_pca, V_list[t].shape[1])
            U0 = V_list[t][act, :k_eff] * np.sqrt(pca_risk_mult * lam_list[t][:k_eff])[None, :]
            AU0 = inv_d0[:, None] * U0
            S0 = np.eye(k_eff) + U0.T @ AU0
            d0_a = inv_d0 * alpha
            sig_inv_a = d0_a - AU0 @ np.linalg.solve(S0, U0.T @ d0_a)
            raw_g = float(np.abs(sig_inv_a).sum())
        else:
            raw_g = float(np.sum(np.abs(alpha) * inv_d0))
        gam_t = max(raw_g / max(tgt_gross_t, MIN_GAMMA_GROSS), 1.0)

        diag_q = gam_t * d_base
        rho = max(float(np.median(diag_q)) * 1.5, 1e-3)  # parity: NB:2466
        inv_D = 1.0 / (diag_q + rho)

        if use_pca:
            U = U0 * math.sqrt(gam_t)
            AU = inv_D[:, None] * U
            AU_Pinv = AU @ np.linalg.inv(np.eye(U.shape[1]) + U.T @ AU)
            ACt = inv_D[:, None] * C.T
            Hinv_Ct = ACt - AU_Pinv @ (U.T @ ACt)
            M = C @ Hinv_Ct
            M[np.arange(K_c), np.arange(K_c)] += RIDGE
            Hinv_Ct_Minv = Hinv_Ct @ np.linalg.inv(M)
        else:
            ACt = inv_D[:, None] * C.T
            M = C @ ACt
            M[np.arange(K_c), np.arange(K_c)] += RIDGE
            ACt_Minv = ACt @ np.linalg.inv(M)

        lo = np.full(n_act, -max_single_w, dtype=np.float64)
        hi = np.full(n_act, max_single_w, dtype=np.float64)
        if max_dw_mat is not None and t > 0:
            lo = np.maximum(lo, w0 - max_dw_mat[t, act])
            hi = np.minimum(hi, w0 + max_dw_mat[t, act])

        z_cur = w0.copy()
        u_cur = np.zeros(n_act, dtype=np.float64)
        tau = l1_cost / rho
        eff_max_g = (
            min(max_gross, max(tgt_gross_t * FVT_GROSS_SLACK, FVT_GROSS_FLOOR))
            if vol_target_ann is not None
            else max_gross
        )
        for _ in range(n_iter):
            d_rhs = inv_D * (alpha + rho * (z_cur - u_cur))
            if use_pca:
                h_rhs = d_rhs - AU_Pinv @ (U.T @ d_rhs)
                w_cur = h_rhs - Hinv_Ct_Minv @ (C @ h_rhs)
            else:
                w_cur = d_rhs - ACt_Minv @ (C @ d_rhs)
            v = w_cur + u_cur - w0
            z_next = np.clip(w0 + np.sign(v) * np.maximum(np.abs(v) - tau, 0.0), lo, hi)
            gr = float(np.abs(z_next).sum())
            if gr > eff_max_g:
                z_next *= eff_max_g / gr
            u_cur = u_cur + (w_cur - z_next)
            z_cur = z_next
        W[t, act] = z_cur
    return W


def solve_closed_form_l2_pca(
    score_df: pd.DataFrame,
    sigma_mat: np.ndarray,
    beta_mat: np.ndarray,
    sec_2d: np.ndarray,
    r1_mat: np.ndarray,
    pca_cache: tuple[list[np.ndarray | None], list[np.ndarray | None]] | None = None,
    n_pca: int = 40,
    pca_risk_mult: float = 1.0,
    idio_var_frac: float = 0.35,
    l2_mult: float = 0.0,
    base_gross: float = 1.80,
    ic_daily: float = 0.025,
    max_single_w: float = 0.025,
    max_gross: float = 2.00,
) -> np.ndarray:
    """solve_closed_form_l2_pca (NB:2512-2608), notes-p5 §7.3: one KKT solve (`np.linalg.solve`) per day of the
    mean-variance problem under the factor risk model and the same neutralities, with an L2 trade penalty
    `l2_mult·γ·f·σ²` toward the drifted book (none at 0), then the box and the gross cap. No ADV band, no L1. A
    thin or flat day holds the drifted book. Only the notebook's 2-D sector branch is ported."""
    S_raw = score_df.to_numpy(dtype=np.float64)
    T, N = S_raw.shape
    K_sec, sec_idx = _sector_rows(sec_2d, T, N)
    W = np.zeros((T, N), dtype=np.float64)
    V_list = pca_cache[0] if (pca_cache is not None and n_pca > 0 and pca_risk_mult > 0.0) else None
    lam_list = pca_cache[1] if (pca_cache is not None and n_pca > 0 and pca_risk_mult > 0.0) else None

    for t in range(T):
        if t > 0:
            gp = float(np.dot(W[t - 1], r1_mat[t - 1]))
            w_dr = W[t - 1] * (1.0 + r1_mat[t - 1]) / max(1.0 + gp, DRIFT_FLOOR)
        else:
            w_dr = np.zeros(N, dtype=np.float64)
        sc_t = S_raw[t]
        act = np.isfinite(sc_t)
        n_act = int(act.sum())
        if n_act < ADMM_MIN_NAMES:
            W[t] = w_dr
            continue
        z_sc = sc_t[act]
        sd_z = float(np.std(z_sc))
        if sd_z < FLAT_SD:
            W[t] = w_dr
            continue
        ts = (z_sc - float(np.mean(z_sc))) / sd_z
        sig = np.clip(np.nan_to_num(sigma_mat[t, act], nan=SIGMA_FALLBACK), *SIGMA_CLIP)
        alpha = ic_daily * sig * ts
        beta = np.nan_to_num(beta_mat[t, act], nan=BETA_FALLBACK)
        w0 = w_dr[act]
        Sa = np.zeros((K_sec, n_act), dtype=np.float64)
        Sa[sec_idx[t, act], np.arange(n_act)] = 1.0
        vz = (sig - float(sig.mean())) / max(float(sig.std()), VZ_SD_MIN)
        C = np.vstack([Sa[Sa.sum(axis=1) > 0], (beta - float(beta.mean())).reshape(1, -1), vz.reshape(1, -1)])
        K_c = C.shape[0]
        d_base = idio_var_frac * (sig**2)
        inv_d0 = 1.0 / d_base
        use_pca = (V_list is not None) and (V_list[t] is not None)
        if use_pca:
            k_eff = min(n_pca, V_list[t].shape[1])
            U0 = V_list[t][act, :k_eff] * np.sqrt(pca_risk_mult * lam_list[t][:k_eff])[None, :]
            AU0 = inv_d0[:, None] * U0
            S0 = np.eye(k_eff) + U0.T @ AU0
            d0_a = inv_d0 * alpha
            raw_g = float(np.abs(d0_a - AU0 @ np.linalg.solve(S0, U0.T @ d0_a)).sum())
        else:
            raw_g = float(np.sum(np.abs(alpha) * inv_d0))
        gam_t = max(raw_g / max(base_gross, MIN_GAMMA_GROSS), 1.0)
        diag_q = gam_t * d_base
        lam_l2 = l2_mult * diag_q if l2_mult > 0.0 else 0.0
        inv_D = 1.0 / (diag_q + lam_l2)
        d_rhs = inv_D * (alpha + (lam_l2 * w0 if l2_mult > 0.0 else 0.0))
        if use_pca:
            U = U0 * math.sqrt(gam_t)
            AU = inv_D[:, None] * U
            AU_Pinv = AU @ np.linalg.inv(np.eye(U.shape[1]) + U.T @ AU)
            ACt = inv_D[:, None] * C.T
            Hinv_Ct = ACt - AU_Pinv @ (U.T @ ACt)
            M = C @ Hinv_Ct
            M[np.arange(K_c), np.arange(K_c)] += RIDGE
            h_rhs = d_rhs - AU_Pinv @ (U.T @ d_rhs)
            w_cur = h_rhs - Hinv_Ct @ np.linalg.solve(M, C @ h_rhs)
        else:
            ACt = inv_D[:, None] * C.T
            M = C @ ACt
            M[np.arange(K_c), np.arange(K_c)] += RIDGE
            w_cur = d_rhs - ACt @ np.linalg.solve(M, C @ d_rhs)
        w_cur = np.clip(w_cur, -max_single_w, max_single_w)
        gr = float(np.abs(w_cur).sum())
        if gr > max_gross:
            w_cur *= max_gross / gr
        W[t, act] = w_cur
    return W


# --- the package-B book builders (NB:2010-2116), shared by both strategies ---
#
# Cell 16 as three builders, each returning its books and schedules under the notebook's variable names (Task 10
# reads G5 and the dual-paradigm flagship back as REF_G5 and REF_P3C, NB:2699-2700). Every constant is the notebook's
# literal; `# oos_tuned` marks those fixed after reading 2011-2024 results (notes-p5 §6.5): F4 and B5 are v27's OOS
# HierBest / ScoreBest picks, the P3A L1 costs, deadzone and blends, the P3B overlay limits, the P3C pools and caps.
# The builders take `book_size` and, where a schedule is solved, `warmup` / `purge` as keywords (the strategies pass
# their walk_forward); ANN_DAYS is the module constant in all three, as no strategy varies it.

ROLES_B = ("raw_t1", "risk_t1", "risk_t5")  # parity: NB:2023, 2053, the roles of the bases and of B5's blend
HOLD_DAYS = 5  # parity: NB:1599-1600, the HOLD5 constructions
R2_BPS, R5_BPS = 2.0, 5.0  # parity: NB:2030, 2092, the return panels the schedules allocate on
A1_CLIP = 0.05  # parity: NB:2034, 2049, the single-name clip of A1 and F4
F4_ROLES_1D, F4_ROLES_5D = ("raw_t1", "risk_t1"), ("risk_t5",)  # parity; oos_tuned: NB:2037-2038
F4_L2_WMAX, F4_L1_WMAX = 0.45, 0.60  # parity; oos_tuned: NB:2039-2040, 2045
F4_EMA, F4_HYST = 0.50, 0.0  # parity; oos_tuned: NB:2039-2045
NTB8_DEADBAND, NTB8_EMA, NTB8_POST = 0.10, 0.30, 0.0008  # parity; oos_tuned: NB:2071
KALMAN_Q, KALMAN_PHI = 0.30, 0.88  # parity: NB:1680, `_causal_kalman`'s defaults (always adaptive)
SIGNAL_EMA_SPAN = 3.0  # parity; oos_tuned: NB:2060, 2062
ALL3_W = (0.50, 0.35, 0.15)  # parity; oos_tuned: NB:2060-2061, z_r5 / filtered z_r1 / filtered z_raw
R5R1_W = (0.60, 0.40)  # parity; oos_tuned: NB:2062
DEADZONE = 0.80  # parity; oos_tuned: NB:1712, _solve_admm_l1's default tail deadzone
# (pool name, book attribute, signal, L1 cost bps, deadzone), in the notebook's call order (NB:2064-2069).
P3A_SPECS = (
    ("P3A_ADMM_Kal3_L1_4bp", "W_admm_kal3", "z_all3_kal", 4.0, DEADZONE),
    ("P3A_ADMM_All3Sm_L1_3bp", "W_admm_all3", "z_all3_ema3", 3.0, DEADZONE),
    ("P3A_SLV_r5_L1_5bp", "W_admm_r5", "z_r5", 5.0, DEADZONE),
    ("P3A_ADMM_EW3_L1_4bp", "W_admm_ew3", "z_ew3", 4.0, DEADZONE),
    ("P3A_ADMM_R5R1_L1_4bp", "W_admm_r5r1", "z_r5r1_ema3", 4.0, DEADZONE),
    ("P3A_Abl_NoDeadzone_dz0_L1_4bp", "W_admm_dz0", "z_all3_ema3", 4.0, 0.0),
)  # parity; oos_tuned
# P3B's projection target: F4 under its own smoothed vol-target scale (NB:2072-2079).
PROJ_VOL_TARGET, PROJ_VOL_FALLBACK, PROJ_VOL_FLOOR = 0.09, 0.12, 0.025  # parity; oos_tuned: NB:2075
PROJ_SCALE_BOUNDS = (0.35, 1.35)  # parity; oos_tuned: NB:2075
PROJ_SCALE_START, PROJ_DEADBAND = 25, 0.10  # parity; oos_tuned: NB:2077
PROJ_EMA_NEW, PROJ_EMA_OLD = 0.35, 0.65  # parity; oos_tuned: NB:2077, two literals in the notebook
PROJ_L1 = 0.0015  # parity; oos_tuned: NB:2080
# P3C (NB:2094-2116): the pools, their ERC caps (ema 0.40 and hysteresis 0.02, the schedule's defaults), x1.5.
P3C_CROSS = (
    "P3A_ADMM_Kal3_L1_4bp", "P3A_ADMM_All3Sm_L1_3bp", "P3A_SLV_r5_L1_5bp", "P3A_ADMM_EW3_L1_4bp",
    "P3B_F4_G5_Sm_NTB8bp",
)  # fmt: skip  # parity; oos_tuned: NB:2095
# parity; oos_tuned: NB:2099, NB:2114
P3C_L2_ADMM = ("P3A_ADMM_Kal3_L1_4bp", "P3A_ADMM_All3Sm_L1_3bp", "P3A_SLV_r5_L1_5bp", "P3A_ADMM_EW3_L1_4bp")
P3C_L2_F4 = ("P3B_F4_G5_Sm_NTB8bp", "P3B_F4_ADMM_Proj_L1_15")  # parity; oos_tuned: NB:2100
P3C_SUB10 = ("P3A_SLV_r5_L1_5bp", "P3A_ADMM_Kal3_L1_4bp", "P3A_ADMM_R5R1_L1_4bp", "P3B_F4_ADMM_Proj_L1_15")
# parity; oos_tuned: NB:2096, 2103-2104, 2109, 2115, the ERC caps
P3C_CROSS_WMAX, P3C_ADMM_WMAX, P3C_F4_WMAX, P3C_TOP_WMAX, P3C_SUB10_WMAX = 0.40, 0.45, 0.65, 0.65, 0.45
P3C_RET_MULT, P3C_RET_CLIP, P3C_RET_GROSS = 1.50, 0.030, 2.40  # parity; oos_tuned: NB:2116
P3C_RET_ADV = 0.05  # parity: NB:2116
P3C_ERC_EMA, P3C_ERC_HYST = 0.40, 0.02  # parity: NB:1902, _causal_erc_schedule's defaults


@dataclass(frozen=True, eq=False)
class PitArrays:
    """Cell 16's arrays (NB:2015-2019): returns with NaN as 0, ADV, sigma, beta and rf as float64, and the 2-D
    point-in-time sectors (`CTX.sectors`)."""

    dates: pd.DatetimeIndex
    r1_np: np.ndarray
    adv_np: np.ndarray
    sig_np: np.ndarray
    bet_np: np.ndarray
    rf_np: np.ndarray
    sectors: np.ndarray


def pit_arrays(inp: PortfolioInputs) -> PitArrays:
    """Cell 16's arrays from the PIT inputs. ValueError without `sectors_pit` (the v27 panel's 1-D last-date sectors
    would be look-ahead)."""
    if inp.sectors_pit is None:
        raise ValueError(
            "the notebook's recipes need inp.sectors_pit (load_inputs_pit, Strategy.INPUTS = 'pit_nb298'); the v27 "
            "panel's 1-D sectors are each id's last-date code, look-ahead"
        )
    return PitArrays(
        dates=inp.dates,
        r1_np=inp.ret1d.fillna(0.0).to_numpy(dtype=np.float64),
        adv_np=inp.adv20.to_numpy(dtype=np.float64),
        sig_np=inp.sigma_prev.to_numpy(dtype=np.float64),
        bet_np=inp.beta_prev.to_numpy(dtype=np.float64),
        rf_np=inp.ff6["rf"].to_numpy(dtype=np.float64),
        sectors=inp.sectors_pit,
    )


def consolidate_nb(sched: pd.DataFrame, w_pool: dict[str, np.ndarray]) -> np.ndarray:
    """_consolidate (NB:1920-1928): `W[t] = Σ_k a[t,k]·W_k[t]` over the schedule's columns (NaN as 0), skipping a
    column whose allocations stay within 1e-12 of 0. `co.consolidate_positions` gives the same values in a new
    C-ordered array; this one is `zeros_like` the pool's first book, so it keeps that book's layout (F for the 24
    bases, which pandas hands over transposed), and later reductions (Method G's einsum) depend on it."""
    A = np.nan_to_num(sched.to_numpy(dtype=np.float64), nan=0.0)
    W0 = next(iter(w_pool.values()))
    W_out = np.zeros_like(W0)
    for j, col in enumerate(sched.columns):
        aj = A[:, j]
        if float(np.abs(aj).max()) > 1e-12:  # parity: NB:1926
            W_out += aj[:, None] * w_pool[col]
    return W_out


def _net(W: np.ndarray, a: PitArrays, bps: float, book_size: float) -> pd.Series:
    # backtest_weights_daily_full(W, r1_np, dates, cost_bps)["net"]: no ADV / sigma (no impact), no rf.
    return backtest_nb(W, a.r1_np, a.dates, cost_bps=bps, book_size=book_size)["net"]


def _erc(R: pd.DataFrame, a: PitArrays, w_max: float, warmup: int, purge: int, **kw: float) -> pd.DataFrame:
    return causal_erc_schedule_nb(R, a.dates, w_max=w_max, warmup=warmup, purge=purge, **kw)


@dataclass(frozen=True, eq=False)
class Baselines:
    """The 24 bases and the v27 baselines of cell 16 (NB:2021-2055), under the notebook's names."""

    W_24: dict[str, np.ndarray]  # "<role>__<rule>" -> book, roles then rules in the notebook's order
    R2_24_df: pd.DataFrame  # their 2 bp net returns (no impact, no rf)
    W_ew24: np.ndarray  # v27_A1_EW_All24
    sch_1d: pd.DataFrame
    sch_5d: pd.DataFrame
    grp_f4: pd.DataFrame
    sch_f4_l1: pd.DataFrame
    sch_f4: pd.DataFrame  # F4's full schedule over the 24 bases (L1 x L2)
    W_f4: np.ndarray
    W_g5_base: np.ndarray  # v27_G_HierBest_G5
    rk3: pd.DataFrame
    W_b5: np.ndarray
    W_g1_score: np.ndarray  # v27_G_ScoreBest_G1


def build_baselines(
    inp: PortfolioInputs,
    arrays: PitArrays,
    *,
    warmup: int = WARMUP_DAYS,
    purge: int = PURGE_DAYS,
    book_size: float = BOOK_SIZE,
) -> Baselines:
    """Cell 16's steps 1-2 (NB:2021-2055): the 8 constructions of each role, their 2 bp net returns, A1 (the clipped
    mean book), F4 (two-level dual-horizon ERC on R2, consolidated and clipped), G5 (Method G on F4, full limits),
    B5 (the rank blend's beta-neutral buffer) and G1 (Method G's vol target on B5)."""
    a = arrays
    W_24: dict[str, np.ndarray] = {}
    R2_24: dict[str, pd.Series] = {}
    for role in ROLES_B:
        w8 = co.build_8_strategies_for_score(inp.scores[role], inp.ret1d, inp.sigma_prev, inp.beta_prev, HOLD_DAYS)
        for rule, frame in w8.items():
            cid = f"{role}__{rule}"
            W_24[cid] = frame.to_numpy(dtype=np.float64)
            R2_24[cid] = _net(W_24[cid], a, R2_BPS, book_size)
    R2_24_df = pd.DataFrame(R2_24, index=a.dates)

    clip_only = {"max_gross": None, "max_abs_beta": None, "max_sector_net": None, "max_adv_frac": None}
    W_ew24 = apply_constraints_pit(sum(W_24.values()) / len(W_24), max_single_w=A1_CLIP, book_size=book_size,
                                   **clip_only)  # fmt: skip

    c_1d = [f"{e}__{s}" for e in F4_ROLES_1D for s in co.RULES]
    c_5d = [f"{e}__{s}" for e in F4_ROLES_5D for s in co.RULES]
    f4 = {"ema_alpha": F4_EMA, "hyst_tau": F4_HYST}
    sch_1d = _erc(R2_24_df[c_1d], a, F4_L2_WMAX, warmup, purge, **f4)
    sch_5d = _erc(R2_24_df[c_5d], a, F4_L2_WMAX, warmup, purge, **f4)
    grp_f4 = pd.DataFrame(
        {
            "H1d": (R2_24_df[c_1d].to_numpy() * sch_1d.to_numpy()).sum(axis=1),
            "H5d": (R2_24_df[c_5d].to_numpy() * sch_5d.to_numpy()).sum(axis=1),
        },
        index=a.dates,
    )
    sch_f4_l1 = _erc(grp_f4, a, F4_L1_WMAX, warmup, purge, **f4)
    sch_f4 = pd.DataFrame(0.0, index=a.dates, columns=list(W_24.keys()))
    sch_f4[c_1d] = sch_f4_l1["H1d"].to_numpy()[:, None] * sch_1d.to_numpy()
    sch_f4[c_5d] = sch_f4_l1["H5d"].to_numpy()[:, None] * sch_5d.to_numpy()
    W_f4 = apply_constraints_pit(consolidate_nb(sch_f4, W_24), max_single_w=A1_CLIP, book_size=book_size,
                                 **clip_only)  # fmt: skip
    W_g5_base = method_g_overlay_pit(
        W_f4, a.sectors, a.r1_np, a.adv_np, a.bet_np, smooth_deadband=0.0, smooth_ema=1.0, post_ntb=0.0,
        full_constraints=True, book_size=book_size,
    )  # fmt: skip

    # Python's sum adds the first frame to 0 (NB:2053), as written.
    rk3 = sum(inp.scores[e].rank(axis=1, pct=True) - 0.5 for e in ROLES_B) / 3.0
    inv_vol = (1.0 / inp.sigma_prev).where(rk3.notna()).fillna(0.0)
    W_b5 = co.strat_top10_buf(co.neutralize_beta(rk3, inp.beta_prev), inv_vol).to_numpy(dtype=np.float64)
    W_g1_score = method_g_overlay_pit(
        W_b5, a.sectors, a.r1_np, a.adv_np, a.bet_np, full_constraints=False, book_size=book_size
    )
    return Baselines(W_24, R2_24_df, W_ew24, sch_1d, sch_5d, grp_f4, sch_f4_l1, sch_f4, W_f4, W_g5_base, rk3, W_b5,
                     W_g1_score)  # fmt: skip


@dataclass(frozen=True, eq=False)
class CRPool:
    """Cell 16's step 3 (NB:2057-2092): the signals, the six L1 ADMMs, F4's NTB overlay and projection, the pool of
    seven books (dz0 is outside it) and their 5 bp net returns."""

    signals: dict[str, pd.DataFrame]  # z_raw, z_r1, z_r5, z_ew3, z_all3_ema3, z_all3_kal, z_r5r1_ema3
    W_admm_kal3: np.ndarray
    W_admm_all3: np.ndarray
    W_admm_r5: np.ndarray
    W_admm_ew3: np.ndarray
    W_admm_r5r1: np.ndarray
    W_admm_dz0: np.ndarray
    W_f4_ntb8: np.ndarray
    pr_f4: np.ndarray
    v20: np.ndarray
    v63: np.ndarray
    sc_vt: np.ndarray
    sc_sm: np.ndarray
    W_f4_proj15: np.ndarray
    cr_pool: dict[str, np.ndarray]
    R5_cr: pd.DataFrame


def build_cr_pool(
    inp: PortfolioInputs,
    arrays: PitArrays,
    W_f4: np.ndarray,
    *,
    book_size: float = BOOK_SIZE,
) -> CRPool:
    """The cost-resilient pool (NB:2057-2092): z-scores, EMA and Kalman blends; the tail-deadzone L1 ADMMs on them;
    F4 under Method G with smoothing and an 8 bp no-trade band; F4 under a smoothed vol-target scale projected by the
    L1 ADMM; the pool's 5 bp net returns."""
    a = arrays
    z_raw, z_r1, z_r5 = (cr.xs_zscore(inp.scores[r]) for r in ("raw_t1", "risk_t1", "risk_t5"))
    ema_r1, ema_raw = cr.causal_ema_panel(z_r1, SIGNAL_EMA_SPAN), cr.causal_ema_panel(z_raw, SIGNAL_EMA_SPAN)
    kal = {"q_ratio": KALMAN_Q, "phi": KALMAN_PHI, "adaptive_phi": True}
    signals = {
        "z_raw": z_raw,
        "z_r1": z_r1,
        "z_r5": z_r5,
        "z_ew3": (z_raw + z_r1 + z_r5) / 3.0,
        "z_all3_ema3": ALL3_W[0] * z_r5 + ALL3_W[1] * ema_r1 + ALL3_W[2] * ema_raw,
        "z_all3_kal": ALL3_W[0] * z_r5 + ALL3_W[1] * cr.causal_kalman_panel(z_r1, **kal)
        + ALL3_W[2] * cr.causal_kalman_panel(z_raw, **kal),
        "z_r5r1_ema3": R5R1_W[0] * z_r5 + R5R1_W[1] * ema_r1,
    }
    admm = {
        attr: solve_admm_l1_pit(signals[sig], a.sig_np, a.bet_np, a.sectors, a.r1_np, a.adv_np, tail_deadzone=dz,
                                l1_cost_bps=bps, book_size=book_size)
        for _, attr, sig, bps, dz in P3A_SPECS
    }  # fmt: skip

    W_f4_ntb8 = method_g_overlay_pit(
        W_f4, a.sectors, a.r1_np, a.adv_np, a.bet_np, smooth_deadband=NTB8_DEADBAND, smooth_ema=NTB8_EMA,
        post_ntb=NTB8_POST, full_constraints=True, book_size=book_size,
    )  # fmt: skip
    pr_f4 = np.einsum("ij,ij->i", W_f4, a.r1_np)
    # parity: NB:2073-2074, the windows of v27 Method G
    v20 = pd.Series(pr_f4).rolling(20, min_periods=10).std().shift(1).to_numpy() * math.sqrt(ANN_DAYS)
    v63 = pd.Series(pr_f4).rolling(63, min_periods=20).std().shift(1).to_numpy() * math.sqrt(ANN_DAYS)
    vh = np.where(np.isfinite(v20) & np.isfinite(v63), np.maximum(v20, 0.5 * v20 + 0.5 * v63), PROJ_VOL_FALLBACK)
    sc_vt = np.clip(PROJ_VOL_TARGET / np.maximum(vh, PROJ_VOL_FLOOR), *PROJ_SCALE_BOUNDS)
    sc_sm = np.ones_like(sc_vt)
    cur = 1.0
    for t in range(PROJ_SCALE_START, len(sc_vt)):
        if abs(sc_vt[t] - cur) / cur > PROJ_DEADBAND:
            cur = PROJ_EMA_NEW * sc_vt[t] + PROJ_EMA_OLD * cur
        sc_sm[t] = cur
    W_f4_proj15 = solve_admm_proj_pit(W_f4 * sc_sm[:, None], a.bet_np, a.sectors, a.r1_np, a.adv_np,
                                      l1_weight=PROJ_L1, book_size=book_size)  # fmt: skip

    cr_pool = {name: admm[attr] for name, attr, *_ in P3A_SPECS if attr != "W_admm_dz0"}
    cr_pool["P3B_F4_G5_Sm_NTB8bp"] = W_f4_ntb8
    cr_pool["P3B_F4_ADMM_Proj_L1_15"] = W_f4_proj15
    R5_cr = pd.DataFrame({k: _net(W, a, R5_BPS, book_size) for k, W in cr_pool.items()}, index=a.dates)
    return CRPool(signals, **admm, W_f4_ntb8=W_f4_ntb8, pr_f4=pr_f4, v20=v20, v63=v63, sc_vt=sc_vt, sc_sm=sc_sm,
                  W_f4_proj15=W_f4_proj15, cr_pool=cr_pool, R5_cr=R5_cr)  # fmt: skip


@dataclass(frozen=True, eq=False)
class P3C:
    """Cell 16's step 4 (NB:2094-2116): the four ERC ensembles of the pool on its 5 bp net returns."""

    sch_cross: pd.DataFrame
    W_cross_erc: np.ndarray  # P3C_ENS_Cross_ERC_ADMM_F4
    s_admm: pd.DataFrame
    s_f4: pd.DataFrame
    grp_dp: pd.DataFrame
    s_l1: pd.DataFrame
    s_hier: pd.DataFrame  # the dual-paradigm schedule over l2_admm + l2_f4 (L1 x L2)
    W_hier_dp: np.ndarray  # P3C_ENS_Cross_Hier_DualParadigm
    sch_sub10: pd.DataFrame
    W_sub10: np.ndarray  # P3C_ENS_UltraLowTurn_Sub10
    W_ret150: np.ndarray  # P3C_ENS_ReturnOriented_150x


def build_p3c(
    pool: CRPool,
    arrays: PitArrays,
    *,
    warmup: int = WARMUP_DAYS,
    purge: int = PURGE_DAYS,
    book_size: float = BOOK_SIZE,
) -> P3C:
    """The P3C ensembles (NB:2094-2116): flat ERC on the cross-paradigm five, the two-level dual-paradigm ERC (ADMM
    core vs F4 overlays), flat ERC on the low-turnover four, and the dual-paradigm book x1.5 under looser limits."""
    a, R5 = arrays, pool.R5_cr
    erc = {"ema_alpha": P3C_ERC_EMA, "hyst_tau": P3C_ERC_HYST}
    sch_cross = _erc(R5[list(P3C_CROSS)], a, P3C_CROSS_WMAX, warmup, purge, **erc)
    W_cross_erc = consolidate_nb(sch_cross, pool.cr_pool)

    l2_admm, l2_f4 = list(P3C_L2_ADMM), list(P3C_L2_F4)
    s_admm = _erc(R5[l2_admm], a, P3C_ADMM_WMAX, warmup, purge, **erc)
    s_f4 = _erc(R5[l2_f4], a, P3C_F4_WMAX, warmup, purge, **erc)
    grp_dp = pd.DataFrame(
        {
            "ADMM_Core": (R5[l2_admm].to_numpy() * s_admm.to_numpy()).sum(axis=1),
            "F4_CostRes": (R5[l2_f4].to_numpy() * s_f4.to_numpy()).sum(axis=1),
        },
        index=a.dates,
    )
    s_l1 = _erc(grp_dp, a, P3C_TOP_WMAX, warmup, purge, **erc)
    s_hier = pd.DataFrame(0.0, index=a.dates, columns=l2_admm + l2_f4)
    s_hier[l2_admm] = s_l1["ADMM_Core"].to_numpy()[:, None] * s_admm.to_numpy()
    s_hier[l2_f4] = s_l1["F4_CostRes"].to_numpy()[:, None] * s_f4.to_numpy()
    W_hier_dp = consolidate_nb(s_hier, pool.cr_pool)

    sch_sub10 = _erc(R5[list(P3C_SUB10)], a, P3C_SUB10_WMAX, warmup, purge, **erc)
    W_sub10 = consolidate_nb(sch_sub10, pool.cr_pool)
    W_ret150 = apply_constraints_pit(
        P3C_RET_MULT * W_hier_dp, max_single_w=P3C_RET_CLIP, max_gross=P3C_RET_GROSS, max_abs_beta=None,
        max_sector_net=None, adv_np=a.adv_np, r1d_np=a.r1_np, max_adv_frac=P3C_RET_ADV, book_size=book_size,
    )  # fmt: skip
    return P3C(sch_cross, W_cross_erc, s_admm, s_f4, grp_dp, s_l1, s_hier, W_hier_dp, sch_sub10, W_sub10, W_ret150)
