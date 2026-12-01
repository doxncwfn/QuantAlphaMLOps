"""cost_resilient: v27's turnover-reduction and cost-resilient suite (pipelines/run_cost_resilient.py, RCR:15-53;
cost_resilient/{signals,optimizers,pipeline,reporting}.py, CRS/CRO/CRP/CRR; notes-p3 §1.2, §7).

Three model roles, as v27_suite: raw_t1 (base: dates, ids, folds, returns), risk_t1 and risk_t5. Steps, in v27's order:

1. the signal library (CRS:124-170): cross-sectional z-scores and ranks of each role, causal EMAs and adaptive Kalman
   filters, and eight multi-horizon blends (22 panels), plus the persistence and decay table (CRS:173-228);
2. six v27 baselines (CRP:91-226): the 24 candidates again (their net returns), A1, F4 (from all four F) and its G5,
   B5's rank blend and its G1, risk_t5's BetaNeu buffer;
3. the pillars (CRP:260-743): P1 signal smoothing (7), P2 rebalancing mechanics (10), P3A the tail-alpha L1 ADMM
   (23), P3B smooth Method G overlays and the turnover projection on F4 (6), P3C cost-aware ensembles allocated on
   the entries' 5 bp net returns (7);
4. v27's tables tab01-tab07 (CRR:56-382), in `extras` with the finalists v27 exports.

Every entry is evaluated at 2 and 5 bps (`_eval_entry`, CRP:50-88). Like v27, this strategy ignores the experiment
for nearly everything (plan Q9): it takes no params; the 2 / 5 bp costs, the cost grid COST_GRID_EXT, the simulator's
own defaults for book size, borrow and impact in every CR backtest, hold_days 5, the overlay limits of the G
baselines (v27.yaml's `risk:` values), P3C's 252 / 6 walk-forward and every pillar constant are hard-coded
(`# parity`). From the experiment it takes what v27 reads from its YAML here: the walk-forward `warmup` and `purge`
(F's schedules and the OOS slice of the tables), the baseline cost of the candidates' net returns and the book size
of G5's and the ADMM's ADV limits (both through the bound costs, `inp.simulate` and `inp.costs`).

Ported op for op: v27 holds every book as a numpy array; a sleeve's W wraps it with `copy=False` (its memory layout
decides later bits, notes-p3 §9.2). The candidates, F and G baselines call the shared recipes (recipes.py), the same
v27 functions v27_suite runs.

Look-ahead (notes-p3 §9.4): every entry is causal from row `warmup` on. All bases are named, none picked on the OOS
period; each W[t] reads returns up to t - 1 (the drifts, the ADMM's running vol and drawdown, the overlays' lagged
scales) and each schedule returns up to t - purge.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from qam.common.errors import ConfigError
from qam.common.types import PortfolioInputs, Sleeve, StrategyResult
from qam.portfolio import allocation as al
from qam.portfolio import construction as co
from qam.portfolio import performance as pf
from qam.portfolio.simulator import ANN_DAYS
from qam.portfolio.strategies import recipes as rc
from qam.portfolio.strategies.base import KNOWN_ROLE_TARGETS, Strategy
from qam.portfolio.strategies.recipes import CANDIDATES_24, V27_ROLES, Overlay, as_frame, bound_cost

# --- constants (CRS, CRO, CRP, CRR) ---

EVAL_BPS = (2.0, 5.0)  # parity: CRP:65, 75, every entry's two backtests (ignores the experiment's costs)
# backtest_weights_daily's own defaults (SI:9-21): every CR backtest leaves them so (CRP:61-80, CRR:275-283).
CR_SIM = {"book_size": 20_000_000.0, "borrow_ann": 0.0050, "impact_eta": 0.10}  # parity
COST_GRID_EXT = (0.0, 2.0, 5.0, 7.5, 10.0, 15.0)  # parity: CRR:26
CR_HOLD_DAYS = 5  # parity: CRP:105, build_8_strategies_for_score's default
# The G baselines' limits: v27.yaml's `risk:` section (RiskOverlayConfig, CFG:154-164), read by MG on its own.
CR_OVERLAY = Overlay(
    target_vol=0.09,
    vol_scale_min=0.35,
    vol_scale_max=1.35,
    max_gross=1.80,
    max_single_w=0.025,
    max_abs_beta=0.08,
    max_sector_net=0.15,
    max_adv_frac=0.05,
)  # parity
P3C_WARMUP, P3C_PURGE = al.WARMUP, al.PURGE  # parity: CRP:578-718 leave causal_wf_schedule's defaults (252, 6)

BASELINE_GROUP = "v27_Baseline"  # parity
P1_GROUP = "Pillar1_SignalSmoothing"  # parity
P2_GROUP = "Pillar2_RebalMechanics"  # parity
P3A_GROUP, P3A_ABL_GROUP, P3A_SLV_GROUP = "Pillar3A_ADMM_L1_QP", "Pillar3A_Ablation", "Pillar3A_ADMM_Sleeve"  # parity
P3B_GROUP = "Pillar3B_MethodG_Overlay"  # parity
P3C_GROUP = "Pillar3C_CostAware_Ensemble"  # parity

# Signals (CRS:16-121)
Z_CLIP = 3.0  # parity: CRS:16
Z_SD_FLOOR = 1e-8  # parity: CRS:19
KALMAN_R = 1.0  # parity: CRS:110, the observation noise variance
KALMAN_P0 = 0.50  # parity: CRS:116, a new name's state variance
KALMAN_MIN_COMMON = 30  # parity: CRS:96, names finite on both t-2 and t-1 needed to update phi
KALMAN_SD_MIN = 1e-8  # parity: CRS:99
KALMAN_AC_CLIP = (0.25, 0.96)  # parity: CRS:101
KALMAN_AC_WINDOW = 63  # parity: CRS:102
KALMAN_PHI_CLIP = (0.50, 0.95)  # parity: CRS:104

# ADMM (CRO:127-404)
ADMM_MIN_NAMES = 20  # parity: CRO:223, fewer finite scores give an empty book that day
PROJ_MIN_NAMES = 15  # parity: CRO:358, fewer active names give an empty book that day
ADMM_FLAT_SD = 1e-12  # parity: CRO:228, 236
ADMM_SIGMA_FALLBACK, ADMM_SIGMA_CLIP = 0.02, (0.005, 0.20)  # parity: CRO:241
ADMM_MIN_TGT_GROSS = 0.15  # parity: CRO:245
ADMM_RHO_SCALE, ADMM_RHO_MIN = 1.5, 1e-3  # parity: CRO:269
ADMM_RIDGE = 1e-10  # parity: CRO:273, 372
ADMM_VZ_SD_MIN = 1e-6  # parity: CRO:259, 263
ADMM_ADV_FALLBACK, ADMM_ADV_MIN = 50e6, 1e6  # parity: CRO:178, 340
ADMM_VT_START = 25  # parity: CRO:197
ADMM_NAV_FLOOR = 0.05  # parity: CRO:191
ADMM_GROSS_SLACK = 1.15  # parity: CRO:290
PROJ_RHO = 1.5  # parity: CRO:344
ACTIVE_EPS = 1e-10  # parity: CRO:356, 496
BOOK_SIZE = 20_000_000.0  # parity: v27's portfolio.book_size, the ADMMs' default (CRO:18)

# Smooth Method G (CRO:407-511; P3B's own scale, CRP:526-545)
SG_VOL_FALLBACK = 0.10  # parity: CRO:438
P3B_VOL_FALLBACK = 0.12  # parity: CRP:536
SCALE_START = 25  # parity: CRO:441, 463, CRP:541, rows held at scale 1
# tab07's columns, read off the leaderboard (CRR:364-379).
ABLATION_COLUMNS = (
    "Gross_Sharpe", "Net2_Sharpe", "Net5_Sharpe", "AllIn5_Sharpe", "CAGR2(%)", "Comp_MaxDD2(%)", "Daily1Way(%)",
    "FF6_Alpha_t", "Net5_H1", "Net5_H2",
)  # fmt: skip


def keep(x: Any, ndigits: int | None = None) -> Any:
    """`round` that keeps its value: the tables before v27 rounds them (what the oracle reads by shadowing `round`)."""
    return x


# --- signals (CRS:16-228) ---


def xs_zscore(df: pd.DataFrame, clip: float = Z_CLIP) -> pd.DataFrame:
    """Cross-sectional z-score per date (pandas std, ddof 1, floored at 1e-8), clipped to ±clip (CRS:16-20)."""
    mu = df.mean(axis=1)
    sd = df.std(axis=1).clip(lower=Z_SD_FLOOR)
    return df.sub(mu, axis=0).div(sd, axis=0).clip(-clip, clip)


def xs_rank(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional percentile rank minus 0.5 (CRS:23-25)."""
    return df.rank(axis=1, pct=True) - 0.5


def causal_ema_panel(df: pd.DataFrame, span: float) -> pd.DataFrame:
    """Per-name EMA with alpha 2 / (span + 1) over the dates the name is finite; it restarts at the raw value after
    any NaN day (CRS:37-59). A span <= 1 returns a copy."""
    if span <= 1.0:
        return df.copy()
    alpha = 2.0 / (span + 1.0)
    X = df.to_numpy(dtype=np.float64)
    T, N = X.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    state = np.zeros(N, dtype=np.float64)
    has_state = np.zeros(N, dtype=bool)
    for t in range(T):
        x = X[t]
        ok = np.isfinite(x)
        upd = ok & has_state
        new = ok & (~has_state)
        if upd.any():
            state[upd] = alpha * x[upd] + (1.0 - alpha) * state[upd]
        if new.any():
            state[new] = x[new]
        has_state = ok.copy()
        state[~ok] = 0.0
        out[t, ok] = state[ok]
    return pd.DataFrame(out, index=df.index, columns=df.columns)


def causal_kalman_panel(
    df: pd.DataFrame, q_ratio: float = 0.30, phi: float = 0.88, adaptive_phi: bool = False
) -> pd.DataFrame:
    """Per-name scalar Kalman filter of an AR(1) latent alpha observed with unit noise (CRS:62-121): a new (or
    returning) name starts at its value with variance 0.5; otherwise predict with phi and q_ratio, then update.
    With `adaptive_phi`, from t = 2 phi is the mean of the last 63 clipped lag-1 cross-sectional autocorrelations
    between rows t-2 and t-1 (updated only with >= 30 common names), clipped to [0.50, 0.95]."""
    X = df.to_numpy(dtype=np.float64)
    T, N = X.shape
    out = np.full((T, N), np.nan, dtype=np.float64)
    x_hat = np.zeros(N, dtype=np.float64)
    P = np.ones(N, dtype=np.float64)
    active = np.zeros(N, dtype=bool)

    phi_t = float(phi)
    ac_hist: list[float] = []

    for t in range(T):
        z = X[t]
        ok = np.isfinite(z)

        if adaptive_phi and t >= 2:
            prev1 = X[t - 1]
            prev2 = X[t - 2]
            both = np.isfinite(prev1) & np.isfinite(prev2)
            if both.sum() >= KALMAN_MIN_COMMON:
                a, b = prev1[both], prev2[both]
                sa, sb = float(np.std(a)), float(np.std(b))
                if sa > KALMAN_SD_MIN and sb > KALMAN_SD_MIN:
                    ac = float(np.dot(a - a.mean(), b - b.mean()) / (len(a) * sa * sb))
                    ac_hist.append(float(np.clip(ac, *KALMAN_AC_CLIP)))
                    if len(ac_hist) > KALMAN_AC_WINDOW:
                        ac_hist.pop(0)
                    phi_t = float(np.clip(np.mean(ac_hist), *KALMAN_PHI_CLIP))

        upd = ok & active
        new = ok & (~active)
        if upd.any():
            x_pred = phi_t * x_hat[upd]
            P_pred = (phi_t * phi_t) * P[upd] + q_ratio
            K = P_pred / (P_pred + KALMAN_R)
            x_hat[upd] = x_pred + K * (z[upd] - x_pred)
            P[upd] = (1.0 - K) * P_pred
        if new.any():
            x_hat[new] = z[new]
            P[new] = KALMAN_P0
        active = ok.copy()
        x_hat[~ok] = 0.0
        P[~ok] = 1.0
        out[t, ok] = x_hat[ok]
    return pd.DataFrame(out, index=df.index, columns=df.columns)


def build_signal_library(inp: PortfolioInputs) -> dict[str, pd.DataFrame]:
    """The 22 signal panels of CRS:124-170, in v27's order, from the three roles' scores."""
    z_raw = xs_zscore(inp.scores["raw_t1"])
    z_r1 = xs_zscore(inp.scores["risk_t1"])
    z_r5 = xs_zscore(inp.scores["risk_t5"])

    rk_raw = xs_rank(inp.scores["raw_t1"])
    rk_r1 = xs_rank(inp.scores["risk_t1"])
    rk_r5 = xs_rank(inp.scores["risk_t5"])

    z_r1_ema3 = causal_ema_panel(z_r1, span=3.0)
    z_r1_ema5 = causal_ema_panel(z_r1, span=5.0)
    z_raw_ema3 = causal_ema_panel(z_raw, span=3.0)
    z_raw_ema5 = causal_ema_panel(z_raw, span=5.0)
    z_r5_ema3 = causal_ema_panel(z_r5, span=3.0)

    z_r1_kal = causal_kalman_panel(z_r1, q_ratio=0.30, phi=0.88, adaptive_phi=True)
    z_raw_kal = causal_kalman_panel(z_raw, q_ratio=0.30, phi=0.88, adaptive_phi=True)
    z_r5_kal = causal_kalman_panel(z_r5, q_ratio=0.25, phi=0.92, adaptive_phi=True)

    # The blend weights are v27's recipe (CRS:160-169).
    return {
        "z_raw": z_raw,
        "z_r1": z_r1,
        "z_r5": z_r5,
        "rk_raw": rk_raw,
        "rk_r1": rk_r1,
        "rk_r5": rk_r5,
        "z_r1_ema3": z_r1_ema3,
        "z_r1_ema5": z_r1_ema5,
        "z_raw_ema3": z_raw_ema3,
        "z_raw_ema5": z_raw_ema5,
        "z_r5_ema3": z_r5_ema3,
        "z_r1_kal": z_r1_kal,
        "z_raw_kal": z_raw_kal,
        "z_r5_kal": z_r5_kal,
        "z_ew3": (z_raw + z_r1 + z_r5) / 3.0,
        "rk_ew3": (rk_raw + rk_r1 + rk_r5) / 3.0,
        "z_r5r1_ema3": 0.60 * z_r5 + 0.40 * z_r1_ema3,
        "z_all3_ema3": 0.50 * z_r5 + 0.35 * z_r1_ema3 + 0.15 * z_raw_ema3,
        "z_all3_ema5": 0.50 * z_r5 + 0.30 * z_r1_ema5 + 0.20 * z_raw_ema5,
        "z_all3_kal": 0.50 * z_r5 + 0.35 * z_r1_kal + 0.15 * z_raw_kal,
        "z_slow70_ema3": 0.70 * z_r5 + 0.20 * z_r1_ema3 + 0.10 * z_raw_ema3,
        "rk_all3_ema5": 0.50 * rk_r5
        + 0.30 * causal_ema_panel(rk_r1, span=5.0)
        + 0.20 * causal_ema_panel(rk_raw, span=5.0),
    }


def signal_decay_table(inp: PortfolioInputs, signals: Mapping[str, pd.DataFrame], warmup: int) -> pd.DataFrame:
    """v27's tab01_signal_persistence_and_decay (CRS:173-228): on rows from `warmup` on, the mean cross-sectional
    rank autocorrelation at lags 1, 2, 5 and the mean Spearman IC of the rank k days back against the day's return
    (k = 0..5, 9). A diagnostic: it reads realized returns by design. Rounded, as v27 always writes it."""
    r1 = inp.ret1d
    eval_keys = [
        ("raw_t1 (raw)", inp.scores["raw_t1"]),
        ("raw_t1 (BetaNeu)", co.neutralize_beta(inp.scores["raw_t1"], inp.beta_prev)),
        ("risk_t1 (raw)", inp.scores["risk_t1"]),
        ("risk_t1 (BetaNeu)", co.neutralize_beta(inp.scores["risk_t1"], inp.beta_prev)),
        ("risk_t5 (raw)", inp.scores["risk_t5"]),
        ("risk_t5 (BetaNeu)", co.neutralize_beta(inp.scores["risk_t5"], inp.beta_prev)),
        *((k, signals[k]) for k in ("z_r1_ema3", "z_r1_kal", "z_ew3", "z_all3_ema3", "z_all3_kal", "z_r5r1_ema3")),
    ]  # parity: CRS:180-202
    rows = []
    for name, df in eval_keys:
        rk = df.rank(axis=1, pct=True)
        ac1 = float(rk.iloc[warmup:].corrwith(rk.shift(1).iloc[warmup:], axis=1).mean())
        ac2 = float(rk.iloc[warmup:].corrwith(rk.shift(2).iloc[warmup:], axis=1).mean())
        ac5 = float(rk.iloc[warmup:].corrwith(rk.shift(5).iloc[warmup:], axis=1).mean())
        row: dict[str, object] = {
            "Signal": name,
            "RankAC_1d": round(ac1, 4),
            "RankAC_2d": round(ac2, 4),
            "RankAC_5d": round(ac5, 4),
        }
        ic_vals = []
        for k in (0, 1, 2, 3, 4, 5, 9):  # parity: CRS:216
            ic_k = float(rk.shift(k).iloc[warmup:].corrwith(r1.iloc[warmup:], axis=1, method="spearman").mean())
            row[f"IC_t+{k}"] = round(ic_k, 4)
            if k <= 4:
                ic_vals.append(ic_k)
        row["Mean_IC_t0_t4"] = round(float(np.mean(ic_vals)), 4)
        rows.append(row)
    return pd.DataFrame(rows)


# --- optimizers (CRO:127-511) ---


def _sector_onehot(sectors: np.ndarray) -> np.ndarray:
    uniq_secs = np.unique(sectors)
    sec_idx = np.searchsorted(uniq_secs, sectors)
    S_onehot = np.zeros((len(uniq_secs), len(sectors)), dtype=np.float64)
    S_onehot[sec_idx, np.arange(len(sectors))] = 1.0
    return S_onehot


def _drift_full(W: np.ndarray, r1_np: np.ndarray, t: int) -> tuple[float, np.ndarray]:
    # CRO:189-193, 352-353: the book of row t - 1 carried through that day's returns, 1 + gross floored at 0.25.
    gp = float(np.dot(W[t - 1], r1_np[t - 1]))
    return gp, W[t - 1] * (1.0 + r1_np[t - 1]) / max(1.0 + gp, co.DRIFT_FLOOR)


def solve_admm_tail_l1(
    score_df: pd.DataFrame,
    sigma_np: np.ndarray,
    beta_np: np.ndarray,
    sectors: np.ndarray,
    r1_np: np.ndarray,
    mom_np: np.ndarray | None = None,
    adv_np: np.ndarray | None = None,
    tail_deadzone: float = 0.80,
    base_gross: float = 1.80,
    l1_cost_bps: float = 4.0,
    l2_cost: float = 0.0,
    ic_daily: float = 0.025,
    neutralize_sectors: bool = True,
    neutralize_vol: bool = True,
    neutralize_mom: bool = False,
    vol_target_ann: float | None = None,
    vol_deadband: float = 0.10,
    dd_brake: bool = False,
    max_single_w: float = 0.025,
    max_gross: float = 2.00,
    max_adv_frac: float = 0.05,
    n_iter: int = 35,
    book_size: float = BOOK_SIZE,
) -> np.ndarray:
    """v27's tail-alpha L1 ADMM (CRO:127-314). Each day t solves

        min  -alpha'w + 1/2 gamma Σ sigma_i² w_i² + l1·||z - w_drift||_1 + 1/2 l2·||z - w_drift||²
        s.t. C w = 0 (sector one-hots or a ones row, centered beta, optional vol z, mom z), w = z,
             |z_i| <= max_single_w, |z_i - w_drift_i| <= max_adv_frac·ADV/book_size, ||z||_1 <= gross,

    with alpha = ic_daily·sigma·ts on the tail-deadzoned z-score `ts` of the day's finite scores, gamma calibrated to
    the target gross, by `n_iter` fixed ADMM iterations (Cholesky of C D⁻¹ C' and general solves on it); W[t] is z.
    Fewer than 20 finite scores leave W[t] = 0 (an empty book; the next day drifts from 0); a flat score holds the
    drift. With `vol_target_ann`, from t = 25 the target gross follows the running book's vol (and an optional
    drawdown brake), moved only past a relative deadband. `r1_np` must be NaN-free.
    """
    S_raw = score_df.to_numpy(dtype=np.float64)
    T, N = S_raw.shape
    S_onehot = _sector_onehot(sectors)

    l1_cost = l1_cost_bps / 1e4
    max_dw_mat = None
    if adv_np is not None:
        ADV = np.maximum(np.nan_to_num(adv_np, nan=ADMM_ADV_FALLBACK), ADMM_ADV_MIN)
        max_dw_mat = (max_adv_frac * ADV) / book_size

    W = np.zeros((T, N), dtype=np.float64)
    port_rets = np.zeros(T, dtype=np.float64)
    nav_run = 1.0
    hwm_run = 1.0
    gross_scale_state = 1.0

    for t in range(T):
        if t > 0:
            gp, w_dr_full = _drift_full(W, r1_np, t)
            port_rets[t - 1] = gp
            nav_run *= max(1.0 + gp, ADMM_NAV_FLOOR)
            hwm_run = max(hwm_run, nav_run)
        else:
            w_dr_full = np.zeros(N, dtype=np.float64)

        if vol_target_ann is not None and t >= ADMM_VT_START:
            v20 = float(np.std(port_rets[max(0, t - 20) : t], ddof=1)) * math.sqrt(ANN_DAYS)
            v63 = float(np.std(port_rets[max(0, t - 63) : t], ddof=1)) * math.sqrt(ANN_DAYS) if t >= 63 else v20
            vhat = max(v20, 0.5 * v20 + 0.5 * v63, 0.02)  # parity: CRO:207
            raw_scale = float(np.clip(vol_target_ann / vhat, 0.45, 1.35))  # parity: CRO:208
            if dd_brake:
                cur_dd = -(nav_run / hwm_run - 1.0)
                dd_s = float(np.clip(1.0 - max(cur_dd - 0.035, 0.0) / 0.085, 0.50, 1.0))  # parity: CRO:211
                raw_scale *= dd_s
            if abs(raw_scale - gross_scale_state) / max(gross_scale_state, 1e-6) > vol_deadband:
                gross_scale_state = 0.35 * raw_scale + 0.65 * gross_scale_state  # parity: CRO:217

        tgt_gross_t = base_gross * gross_scale_state
        sc_t = S_raw[t]
        act = np.isfinite(sc_t)
        n_act = int(act.sum())
        if n_act < ADMM_MIN_NAMES:
            continue

        z_sc = sc_t[act]
        sd_z = float(np.std(z_sc))
        if sd_z < ADMM_FLAT_SD:
            W[t] = w_dr_full
            continue
        z_sc = (z_sc - float(np.mean(z_sc))) / sd_z

        if tail_deadzone > 0.0:
            ts = np.sign(z_sc) * np.maximum(np.abs(z_sc) - tail_deadzone, 0.0)
            ts_sd = float(np.std(ts))
            if ts_sd > ADMM_FLAT_SD:
                ts = (ts - float(np.mean(ts))) / ts_sd
        else:
            ts = z_sc

        sig = np.clip(np.nan_to_num(sigma_np[t, act], nan=ADMM_SIGMA_FALLBACK), *ADMM_SIGMA_CLIP)
        alpha = ic_daily * sig * ts

        raw_invvol_sum = float(np.sum(np.abs(ts) / sig))
        gam_t = max(ic_daily * raw_invvol_sum / max(tgt_gross_t, ADMM_MIN_TGT_GROSS), 1.0)

        beta = np.nan_to_num(beta_np[t, act], nan=1.0)
        w0 = w_dr_full[act]

        c_rows = []
        if neutralize_sectors:
            Sa = S_onehot[:, act]
            non_empty = Sa.sum(axis=1) > 0
            c_rows.append(Sa[non_empty])
        else:
            c_rows.append(np.ones((1, n_act), dtype=np.float64))
        c_rows.append((beta - beta.mean()).reshape(1, -1))
        if neutralize_vol:
            vz = (sig - sig.mean()) / max(float(sig.std()), ADMM_VZ_SD_MIN)
            c_rows.append(vz.reshape(1, -1))
        if neutralize_mom and mom_np is not None:
            m_a = np.nan_to_num(mom_np[t, act], nan=0.0)
            mz = (m_a - m_a.mean()) / max(float(m_a.std()), ADMM_VZ_SD_MIN)
            c_rows.append(mz.reshape(1, -1))
        C = np.vstack(c_rows)
        K = C.shape[0]

        diag_q = gam_t * (sig**2)
        rho = max(float(np.median(diag_q)) * ADMM_RHO_SCALE, ADMM_RHO_MIN)
        inv_D = 1.0 / (diag_q + rho)
        CDinv = C * inv_D[None, :]
        M = CDinv @ C.T
        M[np.arange(K), np.arange(K)] += ADMM_RIDGE
        L_chol = np.linalg.cholesky(M)

        lo = np.full(n_act, -max_single_w, dtype=np.float64)
        hi = np.full(n_act, max_single_w, dtype=np.float64)
        if max_dw_mat is not None and t > 0:
            mdw = max_dw_mat[t, act]
            lo = np.maximum(lo, w0 - mdw)
            hi = np.minimum(hi, w0 + mdw)

        w = w0.copy()
        z = w0.copy()
        u = np.zeros(n_act, dtype=np.float64)
        denom_z = l2_cost + rho
        tau = l1_cost / denom_z
        rho_frac = rho / denom_z
        eff_max_gross = min(max_gross, tgt_gross_t * ADMM_GROSS_SLACK) if vol_target_ann is not None else max_gross

        for _ in range(n_iter):
            rhs = alpha + rho * (z - u)
            d_rhs = inv_D * rhs
            # v27 solves on the triangular factor with the general solver; kept for the bits.
            y_sol = np.linalg.solve(L_chol, C @ d_rhs)
            nu = np.linalg.solve(L_chol.T, y_sol)
            w = d_rhs - inv_D * (C.T @ nu)

            v = rho_frac * (w + u - w0)
            z_next = w0 + np.sign(v) * np.maximum(np.abs(v) - tau, 0.0)
            z_next = np.clip(z_next, lo, hi)
            gr = float(np.abs(z_next).sum())
            if gr > eff_max_gross:
                z_next *= eff_max_gross / gr
            u = u + (w - z_next)
            z = z_next

        w_full = np.zeros(N, dtype=np.float64)
        w_full[act] = z
        W[t] = w_full
    return W


def solve_admm_turnover_projection(
    W_tar: np.ndarray,
    beta_np: np.ndarray,
    sectors: np.ndarray,
    r1_np: np.ndarray,
    adv_np: np.ndarray | None = None,
    l1_weight: float = 0.0012,
    max_single_w: float = 0.025,
    max_gross: float = 1.80,
    max_adv_frac: float = 0.05,
    neutralize_sectors: bool = True,
    n_iter: int = 25,
    book_size: float = BOOK_SIZE,
) -> np.ndarray:
    """v27's turnover-penalized projection (CRO:317-404): each day `min 1/2 ||w - W_tar||² + l1·||w - w_drift||_1`
    s.t. sector (or dollar) and centered-beta neutrality, the single-name box, the ADV band and gross <= max_gross, by
    `n_iter` fixed ADMM iterations (rho 1.5). Fewer than 15 names with a target or a drifted weight leave W[t] = 0.
    `r1_np` must be NaN-free."""
    T, N = W_tar.shape
    S_onehot = _sector_onehot(sectors)

    max_dw_mat = None
    if adv_np is not None:
        ADV = np.maximum(np.nan_to_num(adv_np, nan=ADMM_ADV_FALLBACK), ADMM_ADV_MIN)
        max_dw_mat = (max_adv_frac * ADV) / book_size

    W = np.zeros((T, N), dtype=np.float64)
    rho = PROJ_RHO
    inv_d = 1.0 / (1.0 + rho)
    tau = l1_weight / rho

    for t in range(T):
        if t == 0:
            w_dr_full = np.zeros(N, dtype=np.float64)
        else:
            _, w_dr_full = _drift_full(W, r1_np, t)

        wt_full = np.nan_to_num(W_tar[t], nan=0.0)
        act = (np.abs(wt_full) > ACTIVE_EPS) | (np.abs(w_dr_full) > ACTIVE_EPS)
        n_act = int(act.sum())
        if n_act < PROJ_MIN_NAMES:
            continue

        wt = wt_full[act]
        w0 = w_dr_full[act]
        beta = np.nan_to_num(beta_np[t, act], nan=1.0)
        if neutralize_sectors:
            Sa = S_onehot[:, act]
            non_empty = Sa.sum(axis=1) > 0
            C = np.vstack([Sa[non_empty], (beta - beta.mean()).reshape(1, -1)])
        else:
            C = np.vstack([np.ones((1, n_act)), (beta - beta.mean()).reshape(1, -1)])
        K = C.shape[0]
        M = (C @ C.T) * inv_d
        M[np.arange(K), np.arange(K)] += ADMM_RIDGE
        L_chol = np.linalg.cholesky(M)

        lo = np.full(n_act, -max_single_w, dtype=np.float64)
        hi = np.full(n_act, max_single_w, dtype=np.float64)
        if max_dw_mat is not None and t > 0:
            mdw = max_dw_mat[t, act]
            lo = np.maximum(lo, w0 - mdw)
            hi = np.minimum(hi, w0 + mdw)

        w = w0.copy()
        z = w0.copy()
        u = np.zeros(n_act, dtype=np.float64)
        for _ in range(n_iter):
            rhs = wt + rho * (z - u)
            d_rhs = inv_d * rhs
            y_sol = np.linalg.solve(L_chol, C @ d_rhs)
            nu = np.linalg.solve(L_chol.T, y_sol)
            w = d_rhs - inv_d * (C.T @ nu)

            v = w + u - w0
            z_next = w0 + np.sign(v) * np.maximum(np.abs(v) - tau, 0.0)
            z_next = np.clip(z_next, lo, hi)
            gr = float(np.abs(z_next).sum())
            if gr > max_gross:
                z_next *= max_gross / gr
            u = u + (w - z_next)
            z = z_next

        w_full = np.zeros(N, dtype=np.float64)
        w_full[act] = z
        W[t] = w_full
    return W


def _smoothed_scale(sc_raw: np.ndarray, deadband: float, ema: float) -> np.ndarray:
    # CRO:460-466 and CRP:539-544: from row 25 the scale moves to ema·raw + (1 - ema)·current only when the raw scale
    # is more than `deadband` (relative) away; rows before 25 stay 1.
    sc_sm = np.ones(len(sc_raw), dtype=np.float64)
    cur = 1.0
    for t in range(SCALE_START, len(sc_raw)):
        if abs(sc_raw[t] - cur) / max(cur, 1e-6) > deadband:
            cur = ema * sc_raw[t] + (1.0 - ema) * cur
        sc_sm[t] = cur
    return sc_sm


def _lagged_vol(port_r: np.ndarray, fallback: float) -> np.ndarray:
    # CRO:428-439, CRP:527-537: the 20/63-row vol of the book's return, lagged one row; `fallback` until both fill.
    r_ser = pd.Series(port_r)
    v20 = r_ser.rolling(20, min_periods=10).std().shift(1).to_numpy(dtype=np.float64) * math.sqrt(ANN_DAYS)
    v63 = r_ser.rolling(63, min_periods=20).std().shift(1).to_numpy(dtype=np.float64) * math.sqrt(ANN_DAYS)
    return np.where(np.isfinite(v20) & np.isfinite(v63), np.maximum(v20, 0.5 * v20 + 0.5 * v63), fallback)


def apply_smooth_method_g_overlay(
    W0: np.ndarray,
    sectors: np.ndarray,
    r1_np: np.ndarray,
    adv_np: np.ndarray,
    beta_np: np.ndarray,
    vol_target: float = 0.09,
    scale_deadband: float = 0.10,
    scale_ema: float = 0.30,
    use_dd: bool = True,
    use_cvar: bool = True,
    max_single_w: float = 0.025,
    max_gross: float = 1.80,
    max_abs_beta: float | None = 0.08,
    max_sector_net: float | None = 0.15,
    max_adv_frac: float | None = 0.05,
    post_ntb: float = 0.0,
) -> np.ndarray:
    """v27's smooth Method G (CRO:407-511): G's vol-target, drawdown and CVaR scales of the base book's cost-free
    return (each read up to t - 1), their product smoothed from row 25 with a relative deadband and an EMA, then the
    portfolio constraints (book size: apply_portfolio_constraints' default, as v27 passes none), then an optional
    no-trade band of `post_ntb` around the drifted book with a beta re-fix above 1.25·max_abs_beta and the gross cap.
    v27's bundle argument is replaced by the `sectors` it reads. `r1_np` must be NaN-free."""
    T, _N = W0.shape
    port_r = np.einsum("ij,ij->i", W0, r1_np)
    vol_hat = _lagged_vol(port_r, SG_VOL_FALLBACK)
    sc_raw = np.clip(vol_target / np.maximum(vol_hat, 0.025), 0.35, 1.35)  # parity: CRO:440
    sc_raw[:SCALE_START] = 1.0

    if use_dd:
        nav = np.cumprod(1.0 + np.clip(port_r, -0.5, 1.0))  # parity: CRO:444
        hwm = np.maximum.accumulate(np.maximum(nav, 1.0))
        dd_lag = np.zeros(T, dtype=np.float64)
        dd_lag[1:] = -(nav[:-1] / hwm[:-1] - 1.0)
        sc_dd = np.clip(1.0 - np.maximum(dd_lag - 0.035, 0.0) / 0.085, 0.45, 1.0)  # parity: CRO:448
        sc_raw *= sc_dd

    if use_cvar:
        cvar_lag = np.full(T, 0.01, dtype=np.float64)  # parity: CRO:452
        for t in range(65, T):  # parity: CRO:453-456
            win = port_r[t - 63 : t]
            q05 = np.percentile(win, 5.0)
            cvar_lag[t] = max(-float(win[win <= q05].mean()), 1e-4)
        sc_cvar = np.clip(0.0125 / np.maximum(cvar_lag, 0.005), 0.50, 1.0)  # parity: CRO:457
        sc_raw *= sc_cvar

    if scale_deadband > 0.0 or scale_ema < 1.0:
        sc_sm = _smoothed_scale(sc_raw, scale_deadband, scale_ema)
    else:
        sc_sm = sc_raw

    W = co.apply_portfolio_constraints(
        W0 * sc_sm[:, None],
        beta60_np=beta_np if max_abs_beta is not None else None,
        sectors=sectors if max_sector_net is not None else None,
        adv20_np=adv_np if max_adv_frac is not None else None,
        r1d_np=r1_np if max_adv_frac is not None else None,
        max_single_w=max_single_w,
        max_gross=max_gross,
        max_abs_beta=max_abs_beta,
        max_sector_net=max_sector_net,
        max_adv_frac=max_adv_frac,
    )

    if post_ntb > 0.0:
        W_out = np.zeros_like(W)
        W_out[0] = W[0]
        for t in range(1, T):
            _, dr = _drift_full(W_out, r1_np, t)
            diff = W[t] - dr
            dw = np.sign(diff) * np.maximum(np.abs(diff) - post_ntb, 0.0)
            w = dr + dw
            if max_abs_beta is not None:
                b_t = np.nan_to_num(beta_np[t], nan=1.0)
                pb = float(np.dot(w, b_t))
                if abs(pb) > max_abs_beta * 1.25:  # parity: CRO:495
                    act = np.abs(w) > ACTIVE_EPS
                    if act.sum() >= 10:  # parity: CRO:497
                        ba = b_t[act]
                        bc = ba - ba.mean()
                        den = float(np.dot(bc, bc))
                        if den > 1e-10:  # parity: CRO:501
                            w[act] -= ((pb - math.copysign(max_abs_beta, pb)) / den) * bc
            if max_gross is not None:
                g = float(np.abs(w).sum())
                if g > max_gross:
                    w *= max_gross / g
            W_out[t] = w
        W = W_out
    return W


# --- the strategy (CRP:50-778) ---


class CREntry(NamedTuple):
    """One cost-resilient entry: its sleeve and its backtests at 2 and 5 bps (`_eval_entry`, CRP:50-88)."""

    sleeve: Sleeve
    bt2: dict[str, pd.Series]
    bt5: dict[str, pd.Series]


# CRP:746-777: the ablation table's (step, entry, block), in v27's order.
ABLATION_SPECS: tuple[tuple[str, str, str], ...] = (
    ("01_v27_Base_F4_Hier_Raw", "v27_F4_Hier_Dual1d5d", "Overlay_Ladder"),
    ("02_v27_Base_G_HierBest_G5", "v27_G_HierBest_G5", "Overlay_Ladder"),
    ("03_+SmoothScale_Hysteresis", "P3B_F4_G5_SmoothScale", "Overlay_Ladder"),
    ("04_+PostNTB_8bp", "P3B_F4_G5_Sm_NTB8bp", "Overlay_Ladder"),
    ("05_+CrossParadigm_Hier_ERC", "P3C_ENS_Cross_Hier_DualParadigm", "Overlay_Ladder"),
    ("06_ADMM_BetaOnly_L1_3bp", "P3A_Abl_BetaOnly_L1_3bp", "ADMM_Factors"),
    ("07_ADMM_+SectorNeutral", "P3A_Abl_BetaSec_L1_3bp", "ADMM_Factors"),
    ("08_ADMM_+Sector+VolNeutral", "P3A_ADMM_All3Sm_L1_3bp", "ADMM_Factors"),
    ("09_ADMM_+Sector+Vol+MomNeutral", "P3A_Abl_BetaSecVolMom_L1_3bp", "ADMM_Factors"),
    ("10_ADMM_NoDeadzone_dz0_L1_4bp", "P3A_Abl_NoDeadzone_dz0_L1_4bp", "ADMM_Design"),
    ("11_ADMM_TailDeadzone_dz08_L1_4bp", "P3A_ADMM_All3Sm_L1_4bp", "ADMM_Design"),
    ("12_ADMM_InsideVolTgt8_L1_3bp", "P3A_Abl_InsideVolTgt8_L1_3bp", "ADMM_Design"),
    ("13_L1_Sweep_0bp", "P3A_ADMM_All3Sm_L1_0bp", "L1_Pareto"),
    ("14_L1_Sweep_2bp", "P3A_ADMM_All3Sm_L1_2bp", "L1_Pareto"),
    ("15_L1_Sweep_3bp", "P3A_ADMM_All3Sm_L1_3bp", "L1_Pareto"),
    ("16_L1_Sweep_4bp", "P3A_ADMM_All3Sm_L1_4bp", "L1_Pareto"),
    ("17_L1_Sweep_5bp", "P3A_ADMM_All3Sm_L1_5bp", "L1_Pareto"),
    ("18_L1_Sweep_8bp", "P3A_ADMM_All3Sm_L1_8bp", "L1_Pareto"),
)
# CRR:182-197: the entries of tab03-tab06; CRR:385-392: the finalists whose weights v27 exports.
FOCUS_NAMES = (
    "P3C_ENS_Cross_Hier_DualParadigm",
    "P3C_ENS_Cross_ERC_ADMM_F4",
    "P3C_ENS_ReturnOriented_150x",
    "P3C_ENS_UltraLowTurn_Sub10",
    "P3A_ADMM_Kal3_L1_4bp",
    "P3A_ADMM_All3Sm_L1_3bp",
    "P3A_SLV_r5_L1_5bp",
    "P3A_ADMM_EW3_L1_4bp",
    "P3B_F4_G5_Sm_NTB8bp",
    "P2_Buf10_25_SmoothG5_NTB10bp",
    "v27_G_HierBest_G5",
    "v27_G_ScoreBest_G1",
    "v27_risk_t5_BetaNeu_Buf",
    "v27_A1_EW_All24",
)
FINALIST_NAMES = FOCUS_NAMES[:6]

TABLE_SIG_DECAY = "tab01_signal_persistence_and_decay"  # v27's file names (CRR:70-382)
TABLE_LEADERBOARD = "tab02_master_leaderboard"
TABLE_SIGNIFICANCE = "tab03_significance_vs_v27_baselines"
TABLE_COST_GRID = "tab04_cost_sensitivity_grid"
TABLE_FOLDS = "tab05_fold_stability_net2_and_net5"
TABLE_FF6 = "tab06_ff6_attribution_and_sectors"
TABLE_ABLATION = "tab07_ablation_and_pareto_frontier"


@dataclass(frozen=True)
class CostResilientRun:
    """Everything `CostResilient.run` builds: the signal panels, the 59 entries in v27's order, the decay table
    (tab01) and the OOS start of the tables."""

    signals: dict[str, pd.DataFrame]
    entries: dict[str, CREntry]
    sig_decay: pd.DataFrame
    warmup: int

    def tables(self, inp: PortfolioInputs, rnd: Callable[..., Any] = round) -> dict[str, pd.DataFrame]:
        """tab01-tab07 by v27's file name; `rnd=keep` gives them before v27's rounding (tab01 is always rounded)."""
        return {TABLE_SIG_DECAY: self.sig_decay, **cr_tables(self.entries, inp, self.warmup, rnd)}


class CostResilient(Strategy):
    name = "cost_resilient"
    ROLES = V27_ROLES
    BASE_ROLE = "raw_t1"
    ROLE_TARGETS = KNOWN_ROLE_TARGETS
    # The executor's own evaluation (leaderboard, tab08 tables) has no v27 counterpart for this strategy: v27's CR
    # tables are tab01-tab07, in the extras. Its significance reference is CR's equal-weight baseline (CRR:208).
    EVAL_REFERENCE = "v27_A1_EW_All24"
    # Every CR backtest runs at 2 / 5 bps and the simulator's defaults (CRP:61-80, CRR:275-283) and its grid is
    # COST_GRID_EXT: the experiment's costs must be v27's, or the Simulator's re-simulation (at the baseline cost)
    # and its cost grid would differ from the strategy's own tables (plan Q9).
    FROZEN = MappingProxyType(
        {
            "costs.baseline_bps": EVAL_BPS[0],
            "costs.grid_bps": COST_GRID_EXT,
            **{f"costs.{k}": v for k, v in CR_SIM.items()},
        }
    )
    FROZEN_NOTE = (
        f"it takes no params, and P3C walks forward {P3C_WARMUP} / {P3C_PURGE} rows whatever walk_forward says "
        "(walk_forward reaches F's schedules and the tables' OOS rows, as v27's YAML does)"
    )

    def __init__(self, warmup: int, purge: int):
        if warmup < 1 or purge < 0:
            raise ConfigError(f"cost_resilient: walk-forward warmup must be >= 1 and purge >= 0, got {warmup}, {purge}")
        self.warmup, self.purge = int(warmup), int(purge)

    def build(self, inp: PortfolioInputs) -> StrategyResult:
        return self.result(self.run(inp), inp)

    def result(self, run: CostResilientRun, inp: PortfolioInputs) -> StrategyResult:
        """The sleeves (the 59 entries) and the extras: v27's tables (rounded, as it writes them) and its finalists."""
        sleeves = {name: e.sleeve for name, e in run.entries.items()}
        extras: dict[str, Any] = dict(run.tables(inp))
        extras["finalists"] = [n for n in FINALIST_NAMES if n in run.entries]
        return StrategyResult(sleeves, extras)

    def run(self, inp: PortfolioInputs) -> CostResilientRun:
        """run_cost_resilient_experiments (CRP:229-778): signals, baselines, pillars 1-3C."""
        if inp.simulate is None:
            raise ValueError("cost_resilient: inp.simulate is not set (the Simulator binds it)")
        r1_np = inp.ret1d.fillna(0.0).to_numpy(dtype=np.float64)
        adv_np = inp.adv20.to_numpy(dtype=np.float64)
        beta_np = inp.beta_prev.to_numpy(dtype=np.float64)
        sig_np = inp.sigma_prev.to_numpy(dtype=np.float64)
        mom_np = inp.mom252.to_numpy(dtype=np.float64)
        inv_vol_full = (1.0 / inp.sigma_prev).fillna(0.0)
        book_size = bound_cost(inp, "book_size")

        signals = build_signal_library(inp)
        sig_decay = signal_decay_table(inp, signals, self.warmup)
        entries, W_f4 = self._baselines(inp, signals)

        def add(name: str, group: str, W: np.ndarray, sched: pd.DataFrame | None = None) -> None:
            if name in entries:
                raise RuntimeError(f"cost_resilient: entry {name} built twice")
            entries[name] = _eval_entry(inp, W, group, sched)

        # Pillar 1: each smoothed signal through the same BetaNeu InvVol 10/20 buffer (CRP:260-275).
        for nm, key in (
            ("P1_Sig_risk_t5_EMA3", "z_r5_ema3"),
            ("P1_Sig_EW3_Z_Raw", "z_ew3"),
            ("P1_Sig_All3_EMA3", "z_all3_ema3"),
            ("P1_Sig_All3_EMA5", "z_all3_ema5"),
            ("P1_Sig_All3_Kalman", "z_all3_kal"),
            ("P1_Sig_R5R1_EMA3", "z_r5r1_ema3"),
            ("P1_Sig_Slow70_EMA3", "z_slow70_ema3"),
        ):
            sc = signals[key]
            sc_bn = co.neutralize_beta(sc, inp.beta_prev)
            iv = inv_vol_full.where(sc.notna()).fillna(0.0)
            add(nm, P1_GROUP, co.strat_top10_buf(sc_bn, iv, q_in=0.10, q_out=0.20).to_numpy(dtype=np.float64))

        # Pillar 2: rebalancing mechanics on z_all3_ema3 (CRP:280-342).
        sc_p2 = signals["z_all3_ema3"]
        sc_p2_bn = co.neutralize_beta(sc_p2, inp.beta_prev)
        iv_p2 = inv_vol_full.where(sc_p2.notna()).fillna(0.0)
        W_buf_10_25 = co.strat_top10_buf(sc_p2_bn, iv_p2, q_in=0.10, q_out=0.25).to_numpy(dtype=np.float64)
        W_buf_10_30 = co.strat_top10_buf(sc_p2_bn, iv_p2, q_in=0.10, q_out=0.30).to_numpy(dtype=np.float64)
        W_buf_15_30 = co.strat_top10_buf(sc_p2_bn, iv_p2, q_in=0.15, q_out=0.30).to_numpy(dtype=np.float64)
        add("P2_Buf_10_25", P2_GROUP, W_buf_10_25)
        add("P2_Buf_10_30", P2_GROUP, W_buf_10_30)
        add("P2_Buf_15_30", P2_GROUP, W_buf_15_30)
        for hold in (3, 5):
            W_hold = co.build_betaneu_invvol_hold(sc_p2, inp.beta_prev, inp.sigma_prev, inp.ret1d, hold_days=hold)
            add(f"P2_BetaNeu_InvVol_HOLD{hold}", P2_GROUP, W_hold)
        add("P2_Buf10_25_NTB10bp", P2_GROUP, co.apply_l1_no_trade_band(W_buf_10_25, r1_np, band=0.0010))
        add("P2_Buf10_25_NTB20bp", P2_GROUP, co.apply_l1_no_trade_band(W_buf_10_25, r1_np, band=0.0020))
        add("P2_Buf10_25_GP_g40", P2_GROUP, co.apply_partial_rebalance(W_buf_10_25, r1_np, gamma=0.40))
        add("P2_Buf10_25_Throttle20pct", P2_GROUP, co.apply_turnover_throttle(W_buf_10_25, r1_np, max_daily_1way=0.20))
        W_sg = apply_smooth_method_g_overlay(
            W_buf_10_25, inp.sectors, r1_np, adv_np, beta_np, vol_target=0.09, scale_deadband=0.10, scale_ema=0.30,
            post_ntb=0.0010,
        )  # fmt: skip
        add("P2_Buf10_25_SmoothG5_NTB10bp", P2_GROUP, W_sg)

        # Pillar 3A: the tail-alpha L1 ADMM (CRP:347-476).
        def admm(
            sc_df: pd.DataFrame,
            l1_bps: float = 4.0,
            dz: float = 0.80,
            sec: bool = True,
            vol: bool = True,
            mom: bool = False,
            vt: float | None = None,
            ddb: bool = False,
        ) -> np.ndarray:
            return solve_admm_tail_l1(
                sc_df, sig_np, beta_np, inp.sectors, r1_np, mom_np=mom_np, adv_np=adv_np, tail_deadzone=dz,
                base_gross=1.80, l1_cost_bps=l1_bps, neutralize_sectors=sec, neutralize_vol=vol, neutralize_mom=mom,
                vol_target_ann=vt, dd_brake=ddb, max_single_w=0.025, max_gross=2.00, book_size=book_size,
            )  # fmt: skip

        z_all3 = signals["z_all3_ema3"]
        for l1bp in (0.0, 2.0, 3.0, 4.0, 5.0, 8.0):
            add(f"P3A_ADMM_All3Sm_L1_{int(l1bp)}bp", P3A_GROUP, admm(z_all3, l1_bps=l1bp))
        add("P3A_Abl_BetaOnly_L1_3bp", P3A_ABL_GROUP, admm(z_all3, l1_bps=3.0, sec=False, vol=False))
        add("P3A_Abl_BetaSec_L1_3bp", P3A_ABL_GROUP, admm(z_all3, l1_bps=3.0, sec=True, vol=False))
        add("P3A_Abl_BetaSecVolMom_L1_3bp", P3A_ABL_GROUP, admm(z_all3, l1_bps=3.0, sec=True, vol=True, mom=True))
        add("P3A_Abl_NoDeadzone_dz0_L1_4bp", P3A_ABL_GROUP, admm(z_all3, l1_bps=4.0, dz=0.0))
        add("P3A_Abl_InsideVolTgt8_L1_3bp", P3A_ABL_GROUP, admm(z_all3, l1_bps=3.0, vt=0.08, ddb=True))
        for nm, key, l1bp in (
            ("P3A_ADMM_EW3_L1_4bp", "z_ew3", 4.0),
            ("P3A_ADMM_EW3_L1_5bp", "z_ew3", 5.0),
            ("P3A_ADMM_Kal3_L1_3bp", "z_all3_kal", 3.0),
            ("P3A_ADMM_Kal3_L1_4bp", "z_all3_kal", 4.0),
            ("P3A_ADMM_R5R1_L1_3bp", "z_r5r1_ema3", 3.0),
            ("P3A_ADMM_R5R1_L1_4bp", "z_r5r1_ema3", 4.0),
        ):
            add(nm, P3A_GROUP, admm(signals[key], l1_bps=l1bp))
        for nm, key, l1bp in (
            ("P3A_SLV_r5_L1_3bp", "z_r5", 3.0),
            ("P3A_SLV_r5_L1_5bp", "z_r5", 5.0),
            ("P3A_SLV_r1EMA3_L1_4bp", "z_r1_ema3", 4.0),
            ("P3A_SLV_rawEMA3_L1_4bp", "z_raw_ema3", 4.0),
            ("P3A_SLV_r1_L1_5bp", "z_r1", 5.0),
            ("P3A_SLV_raw_L1_5bp", "z_raw", 5.0),
        ):
            add(nm, P3A_SLV_GROUP, admm(signals[key], l1_bps=l1bp))

        # Pillar 3B: smooth G overlays and the turnover projection on F4 (CRP:481-559).
        smooth = {
            ntb: apply_smooth_method_g_overlay(
                W_f4, inp.sectors, r1_np, adv_np, beta_np, vol_target=0.09, scale_deadband=0.10, scale_ema=0.30,
                post_ntb=ntb,
            )
            for ntb in (0.0, 0.0004, 0.0008, 0.0012)
        }  # fmt: skip
        pr_f4 = np.einsum("ij,ij->i", W_f4, r1_np)
        vh = _lagged_vol(pr_f4, P3B_VOL_FALLBACK)
        sc_raw = np.clip(0.09 / np.maximum(vh, 0.025), 0.35, 1.35)  # parity: CRP:538
        sc_sm = np.ones_like(sc_raw)
        cur = 1.0
        for t in range(SCALE_START, len(sc_raw)):  # parity: CRP:541-544 (no 1e-6 floor on cur, unlike CRO:464)
            if abs(sc_raw[t] - cur) / cur > 0.10:
                cur = 0.35 * sc_raw[t] + 0.65 * cur  # parity: CRP:543
            sc_sm[t] = cur
        W_f4_vt_sm = W_f4 * sc_sm[:, None]
        proj = {
            l1: solve_admm_turnover_projection(
                W_f4_vt_sm, beta_np, inp.sectors, r1_np, adv_np=adv_np, l1_weight=l1, book_size=book_size
            )
            for l1 in (0.0010, 0.0015)
        }
        add("P3B_F4_G5_SmoothScale", P3B_GROUP, smooth[0.0])
        add("P3B_F4_G5_Sm_NTB4bp", P3B_GROUP, smooth[0.0004])
        add("P3B_F4_G5_Sm_NTB8bp", P3B_GROUP, smooth[0.0008])
        add("P3B_F4_G5_Sm_NTB12bp", P3B_GROUP, smooth[0.0012])
        add("P3B_F4_ADMM_Proj_L1_10", P3B_GROUP, proj[0.0010])
        add("P3B_F4_ADMM_Proj_L1_15", P3B_GROUP, proj[0.0015])

        self._pillar_3c(inp, entries, add, adv_np, r1_np)
        return CostResilientRun(signals, entries, sig_decay, self.warmup)

    def _baselines(
        self, inp: PortfolioInputs, signals: Mapping[str, pd.DataFrame]
    ) -> tuple[dict[str, CREntry], np.ndarray]:
        """build_v27_baselines (CRP:91-226): the six v27 baselines and F4's book. The 24 candidates, F and G are the
        shared recipes (v27's own functions, as v27_suite runs them), with hold_days 5 and v27.yaml's overlay limits."""
        dates = inp.dates
        # Only the candidates' net returns are read here (CRP:112-115): gross minus linear cost at the baseline bps.
        cand_weights, cand_bts = rc.candidates(inp, self.ROLES, CR_HOLD_DAYS)
        ret_net_df = pd.DataFrame({c: cand_bts[c]["net"] for c in CANDIDATES_24}, index=dates)

        sch_ew24 = al.static_schedule(dates, {c: 1.0 / len(CANDIDATES_24) for c in CANDIDATES_24})
        a1, _ = co.run_consolidated_strategy(BASELINE_GROUP, sch_ew24, cand_weights, inp)

        f4 = rc.method_f(inp, cand_weights, ret_net_df, self.ROLES, self.warmup, self.purge)["F4_Hier_Dual1d5d_ERC"]
        W_f4 = f4.sleeve.W.to_numpy(dtype=np.float64)
        g_f4 = rc.method_g(W_f4, f4.sleeve.schedule, "G_HierBest", inp, CR_OVERLAY)
        g5 = g_f4["G_HierBest_G5_FullConstrainedOverlay"]

        sc_b5 = signals["rk_ew3"]
        inv_vol_b5 = (1.0 / inp.sigma_prev).where(sc_b5.notna()).fillna(0.0)
        W_b5 = co.strat_top10_buf(co.neutralize_beta(sc_b5, inp.beta_prev), inv_vol_b5).to_numpy(dtype=np.float64)
        # G reads the base's book and schedule only, so v27's backtest of B5 at the baseline bps (CRP:141-149, read
        # by nothing) is not run.
        g1 = rc.method_g(W_b5, None, "G_ScoreBest", inp, CR_OVERLAY)["G_ScoreBest_G1_VolTgt09"]

        entries = {
            "v27_G_HierBest_G5": (g5.sleeve.W.to_numpy(dtype=np.float64), g5.sleeve.schedule),
            "v27_G_ScoreBest_G1": (g1.sleeve.W.to_numpy(dtype=np.float64), None),
            "v27_risk_t5_BetaNeu_Buf": (cand_weights["risk_t5__top10_BetaNeu_InvVol_Buf"], None),
            "v27_A1_EW_All24": (a1.W.to_numpy(dtype=np.float64), a1.schedule),
            "v27_F4_Hier_Dual1d5d": (W_f4, f4.sleeve.schedule),
            "v27_B5_ScoreEW3": (W_b5, None),
        }
        return {n: _eval_entry(inp, W, BASELINE_GROUP, s) for n, (W, s) in entries.items()}, W_f4

    def _pillar_3c(
        self,
        inp: PortfolioInputs,
        entries: dict[str, CREntry],
        add: Callable[..., None],
        adv_np: np.ndarray,
        r1_np: np.ndarray,
    ) -> None:
        """Pillar 3C (CRP:564-743): ensembles of entries allocated on their 5 bp net returns, with
        causal_wf_schedule's own 252 / 6 walk-forward (v27 passes neither), consolidated without the 0.05 clip."""
        dates = inp.dates
        w_pool = {k: v.sleeve.W.to_numpy(dtype=np.float64) for k, v in entries.items()}
        r5_pool = pd.DataFrame({k: v.bt5["net"] for k, v in entries.items()}, index=dates)

        def schedule(cols: list[str] | pd.DataFrame, solve: Callable, **kw: Any) -> pd.DataFrame:
            R = cols if isinstance(cols, pd.DataFrame) else r5_pool[cols]
            return al.causal_wf_schedule(R, dates, solve, warmup=P3C_WARMUP, purge=P3C_PURGE, **kw)

        def erc(cap: float) -> Callable:
            return lambda X, wp, t: al.solve_erc(al.ledoit_wolf_cov(X), w_max=cap)

        ind6 = [
            "P3A_SLV_r5_L1_3bp",
            "P3A_SLV_r5_L1_5bp",
            "P3A_SLV_r1EMA3_L1_4bp",
            "P3A_SLV_rawEMA3_L1_4bp",
            "P3A_SLV_r1_L1_5bp",
            "P3A_SLV_raw_L1_5bp",
        ]
        sch = schedule(ind6, erc(0.35), ema_alpha=0.40, hyst_tau=0.02)
        add("P3C_ENS_ExpERC_Net5_ADMM6", P3C_GROUP, co.consolidate_positions(sch, w_pool), sch)

        admm8 = ind6 + ["P3A_ADMM_Kal3_L1_4bp", "P3A_ADMM_All3Sm_L1_3bp"]
        sch = schedule(
            admm8,
            lambda X, wp, t: al.solve_regularized_return_risk(
                al.bayes_stein_mu(X, al.ledoit_wolf_cov(X)), al.ledoit_wolf_cov(X), wp, w_max=0.35
            ),
            ema_alpha=0.35,
            hyst_tau=0.02,
        )
        add("P3C_ENS_ExpRegMV_Net5_ADMM8", P3C_GROUP, co.consolidate_positions(sch, w_pool), sch)

        sch = schedule(
            admm8,
            lambda X, wp, t: al.solve_min_var(al.ledoit_wolf_cov(X), w_max=0.35, l2_reg=0.15),
            roll_window=126,
            ema_alpha=0.30,
            hyst_tau=0.02,
        )
        add("P3C_ENS_DynRollMinVar_Net5_ADMM8", P3C_GROUP, co.consolidate_positions(sch, w_pool), sch)

        sub10 = ["P3A_SLV_r5_L1_5bp", "P3A_ADMM_Kal3_L1_4bp", "P3A_ADMM_R5R1_L1_4bp", "P3B_F4_ADMM_Proj_L1_15"]
        sch = schedule(sub10, erc(0.45), ema_alpha=0.40, hyst_tau=0.02)
        add("P3C_ENS_UltraLowTurn_Sub10", P3C_GROUP, co.consolidate_positions(sch, w_pool), sch)

        cross = [
            "P3A_ADMM_Kal3_L1_4bp",
            "P3A_ADMM_All3Sm_L1_3bp",
            "P3A_SLV_r5_L1_5bp",
            "P3A_ADMM_EW3_L1_4bp",
            "P3B_F4_G5_Sm_NTB8bp",
        ]
        sch = schedule(cross, erc(0.40), ema_alpha=0.40, hyst_tau=0.02)
        add("P3C_ENS_Cross_ERC_ADMM_F4", P3C_GROUP, co.consolidate_positions(sch, w_pool), sch)

        # Two-level: ERC inside the ADMM sleeves and inside the F4 overlays, then ERC across the two (CRP:670-724).
        l2_admm = ["P3A_ADMM_Kal3_L1_4bp", "P3A_ADMM_All3Sm_L1_3bp", "P3A_SLV_r5_L1_5bp", "P3A_ADMM_EW3_L1_4bp"]
        l2_f4 = ["P3B_F4_G5_Sm_NTB8bp", "P3B_F4_ADMM_Proj_L1_15"]
        sch_l2_admm = schedule(l2_admm, erc(0.45), ema_alpha=0.40, hyst_tau=0.02)
        sch_l2_f4 = schedule(l2_f4, erc(0.65), ema_alpha=0.40, hyst_tau=0.02)
        grp_r5 = pd.DataFrame(
            {
                "ADMM_Core": (r5_pool[l2_admm].to_numpy() * sch_l2_admm.to_numpy()).sum(axis=1),
                "F4_Hier_CostRes": (r5_pool[l2_f4].to_numpy() * sch_l2_f4.to_numpy()).sum(axis=1),
            },
            index=dates,
        )
        sch_l1 = schedule(grp_r5, erc(0.65), ema_alpha=0.40, hyst_tau=0.02)
        sch_hier = pd.DataFrame(0.0, index=dates, columns=l2_admm + l2_f4)
        sch_hier[l2_admm] = sch_l1["ADMM_Core"].to_numpy()[:, None] * sch_l2_admm.to_numpy()
        sch_hier[l2_f4] = sch_l1["F4_Hier_CostRes"].to_numpy()[:, None] * sch_l2_f4.to_numpy()
        W_hier_dp = co.consolidate_positions(sch_hier, w_pool)
        add("P3C_ENS_Cross_Hier_DualParadigm", P3C_GROUP, W_hier_dp, sch_hier)

        # 1.5x the dual-paradigm book under looser limits (CRP:727-740); the book size is the constraints' default.
        W_ret = co.apply_portfolio_constraints(
            1.50 * W_hier_dp, max_single_w=0.030, max_gross=2.40, adv20_np=adv_np, r1d_np=r1_np, max_adv_frac=0.05
        )
        add("P3C_ENS_ReturnOriented_150x", P3C_GROUP, W_ret, sch_hier)


def _eval_entry(inp: PortfolioInputs, W: np.ndarray, group: str, sched: pd.DataFrame | None) -> CREntry:
    """`_eval_entry` (CRP:50-88): the book backtested at 2 and 5 bps with full costs at the simulator's defaults."""
    W_df = as_frame(W, inp)
    bt2, bt5 = (inp.simulate(W_df, inp, cost_bps=bps, **CR_SIM, inception_zero_trade=False) for bps in EVAL_BPS)
    return CREntry(Sleeve(W_df, group, sched), bt2, bt5)


# --- the tables (CRR:56-382) ---


def cr_tables(
    entries: Mapping[str, CREntry], inp: PortfolioInputs, warmup: int, rnd: Callable[..., Any] = round
) -> dict[str, pd.DataFrame]:
    """evaluate_and_save_all's tables tab02-tab07 (CRR:93-382), keyed by v27's file names. `rnd` is the builtin
    `round` (v27's tables) or `keep` (v27's values before rounding; the leaderboard is then sorted on them, as the
    oracle's second call with `round` shadowed sorts it)."""
    sl = slice(warmup, None)
    if rnd is not round and rnd is not keep:
        raise ValueError("cr_tables: rnd must be the builtin round or keep")
    rows = [pf.cr_leaderboard_row(n, e.sleeve.group, e.bt2, e.bt5, e.sleeve.W, inp, warmup) for n, e in entries.items()]
    if rnd is round:
        rows = [pf.round_cr_leaderboard_row(r) for r in rows]
    lb_df = pf.cr_leaderboard_frame(rows)
    focus = [n for n in FOCUS_NAMES if n in entries]

    def oos_net(name: str, key: str) -> np.ndarray:
        return getattr(entries[name], key)["net"].iloc[sl].to_numpy(dtype=np.float64)

    # tab03: Ledoit-Wolf tests vs the v27 baselines and block-bootstrap intervals (CRR:200-267).
    b_g5_r2, b_g5_r5 = oos_net("v27_G_HierBest_G5", "bt2"), oos_net("v27_G_HierBest_G5", "bt5")
    b_g1_r5 = oos_net("v27_G_ScoreBest_G1", "bt5")
    b_r5_r2, b_r5_r5 = oos_net("v27_risk_t5_BetaNeu_Buf", "bt2"), oos_net("v27_risk_t5_BetaNeu_Buf", "bt5")
    b_ew_r2, b_ew_r5 = oos_net("v27_A1_EW_All24", "bt2"), oos_net("v27_A1_EW_All24", "bt5")
    sig_rows = []
    for nm in focus:
        r2_arr, r5_arr = oos_net(nm, "bt2"), oos_net(nm, "bt5")
        d_g5_2, z_g5_2, p_g5_2 = pf.ledoit_wolf_sharpe_test(r2_arr, b_g5_r2)
        d_g5_5, z_g5_5, p_g5_5 = pf.ledoit_wolf_sharpe_test(r5_arr, b_g5_r5)
        d_g1_5, z_g1_5, p_g1_5 = pf.ledoit_wolf_sharpe_test(r5_arr, b_g1_r5)
        d_r5_2, z_r5_2, _ = pf.ledoit_wolf_sharpe_test(r2_arr, b_r5_r2)
        d_r5_5, z_r5_5, p_r5_5 = pf.ledoit_wolf_sharpe_test(r5_arr, b_r5_r5)
        d_ew_2, z_ew_2, _ = pf.ledoit_wolf_sharpe_test(r2_arr, b_ew_r2)
        d_ew_5, z_ew_5, _ = pf.ledoit_wolf_sharpe_test(r5_arr, b_ew_r5)
        boot2 = pf.circular_block_bootstrap(r2_arr, n_boot=pf.BOOT_DRAWS, block_len=pf.BOOT_BLOCK, seed=pf.BOOT_SEED)
        boot5 = pf.circular_block_bootstrap(r5_arr, n_boot=pf.BOOT_DRAWS, block_len=pf.BOOT_BLOCK, seed=pf.BOOT_SEED)
        sig_rows.append(
            {
                "Strategy": nm,
                "dNet2_vs_G5": rnd(d_g5_2, 3),
                "z_Net2_vs_G5": rnd(z_g5_2, 2),
                "p_Net2_vs_G5": rnd(p_g5_2, 4),
                "dNet5_vs_G5": rnd(d_g5_5, 3),
                "z_Net5_vs_G5": rnd(z_g5_5, 2),
                "p_Net5_vs_G5": rnd(p_g5_5, 4),
                "dNet5_vs_G1": rnd(d_g1_5, 3),
                "z_Net5_vs_G1": rnd(z_g1_5, 2),
                "p_Net5_vs_G1": rnd(p_g1_5, 4),
                "dNet2_vs_r5Buf": rnd(d_r5_2, 3),
                "z_Net2_vs_r5Buf": rnd(z_r5_2, 2),
                "dNet5_vs_r5Buf": rnd(d_r5_5, 3),
                "z_Net5_vs_r5Buf": rnd(z_r5_5, 2),
                "p_Net5_vs_r5Buf": rnd(p_r5_5, 4),
                "dNet2_vs_EW24": rnd(d_ew_2, 3),
                "z_Net2_vs_EW24": rnd(z_ew_2, 2),
                "dNet5_vs_EW24": rnd(d_ew_5, 3),
                "z_Net5_vs_EW24": rnd(z_ew_5, 2),
                "Boot_Net2_CI95": f"[{boot2['Sh_CI_Lo']:.2f}, {boot2['Sh_CI_Hi']:.2f}]",
                "Boot_Net5_CI95": f"[{boot5['Sh_CI_Lo']:.2f}, {boot5['Sh_CI_Hi']:.2f}]",
                "P_Net5_gt_0(%)": rnd(boot5["P_Sh_gt_0(%)"], 1),
            }
        )

    # tab04: the net Sharpe on COST_GRID_EXT, all-in at 2 and 5 bps (CRR:269-292).
    cost_rows = []
    for nm in focus:
        W_df = entries[nm].sleeve.W
        row_c: dict[str, Any] = {"Strategy": nm, "Group": entries[nm].sleeve.group}
        for bps in COST_GRID_EXT:
            btc = inp.simulate(W_df, inp, cost_bps=bps, **CR_SIM)
            tag = f"{bps:.1f}".rstrip("0").rstrip(".")
            row_c[f"Sh_{tag}bps"] = rnd(pf.sharpe(btc["net"].iloc[sl]), 3)
            if bps in (2.0, 5.0):
                row_c[f"AllIn_{int(bps)}bps"] = rnd(pf.sharpe(btc["net_allin"].iloc[sl]), 3)
        cost_rows.append(row_c)

    # tab05: the net Sharpe of each OOS fold at 2 and 5 bps (CRR:294-316).
    fold_rows = []
    folds_oos = sorted(inp.folds.iloc[sl].dropna().unique().tolist())
    for nm in focus:
        for cost_lbl, bt_key in (("Net2", "bt2"), ("Net5", "bt5")):
            r_ser = getattr(entries[nm], bt_key)["net"]
            rd: dict[str, Any] = {"Strategy": nm, "Cost": cost_lbl}
            shs = []
            for fd in folds_oos:
                mask = (inp.folds == fd) & (np.arange(len(inp.dates)) >= warmup)
                sub = r_ser.loc[mask]
                val = pf.sharpe(sub) if len(sub) > 10 else np.nan  # parity: CRR:307
                rd[str(fd)] = rnd(val, 2) if np.isfinite(val) else np.nan
                if np.isfinite(val):
                    shs.append(val)
            rd["PosFolds"] = f"{sum(x > 0 for x in shs)}/{len(shs)}"
            rd["MinFold"] = rnd(min(shs), 2) if shs else np.nan
            rd["MeanFold"] = rnd(float(np.mean(shs)), 2) if shs else np.nan
            fold_rows.append(rd)

    # tab06: FF6 attribution of the 2 and 5 bp nets and the largest mean sector net (CRR:318-355).
    ff_oos = inp.ff6.iloc[sl]
    X_ff = pf.ff6_design(ff_oos)
    ff_rf_oos = ff_oos["rf"].to_numpy(dtype=np.float64)
    uniq_secs = sorted(set(inp.sectors.tolist()))
    ff_rows = []
    for nm in focus:
        ols2 = pf.newey_west_ols(oos_net(nm, "bt2") - ff_rf_oos, X_ff, max_lag=pf.HAC_LAGS)
        ols5 = pf.newey_west_ols(oos_net(nm, "bt5") - ff_rf_oos, X_ff, max_lag=pf.HAC_LAGS)
        b2, t2 = ols2["beta"], ols2["tstat"]
        W_oos = entries[nm].sleeve.W.to_numpy()[sl]
        max_sec_abs = max(
            abs(float(W_oos[:, inp.sectors == s].sum(axis=1).mean() * 100.0)) for s in uniq_secs
        )
        ff_rows.append(
            {
                "Strategy": nm,
                "R2": rnd(float(ols2["r2"]), 3),
                "Alpha2_Ann(%)": rnd(float(b2[0] * ANN_DAYS * 100.0), 2),
                "Alpha2_t": rnd(float(t2[0]), 2),
                "Alpha5_Ann(%)": rnd(float(ols5["beta"][0] * ANN_DAYS * 100.0), 2),
                "Alpha5_t": rnd(float(ols5["tstat"][0]), 2),
                "MKT": rnd(float(b2[1]), 3),
                "MKT_t": rnd(float(t2[1]), 2),
                "SMB": rnd(float(b2[2]), 3),
                "HML": rnd(float(b2[3]), 3),
                "RMW": rnd(float(b2[4]), 3),
                "CMA": rnd(float(b2[5]), 3),
                "MOM": rnd(float(b2[6]), 3),
                "MaxAbsAvgSec(%)": rnd(max_sec_abs, 2),
            }
        )

    # tab07: the ablation ladder and L1 Pareto rows, read off the leaderboard (CRR:357-382).
    lb_idx = lb_df.set_index("Strategy")
    abl_rows = []
    for label, strat_key, block in ABLATION_SPECS:
        if strat_key not in lb_idx.index:
            continue
        r = lb_idx.loc[strat_key]
        abl_rows.append({"Step": label, "Block": block, "Strategy": strat_key, **{k: r[k] for k in ABLATION_COLUMNS}})

    return {
        TABLE_LEADERBOARD: lb_df,
        TABLE_SIGNIFICANCE: pd.DataFrame(sig_rows),
        TABLE_COST_GRID: pd.DataFrame(cost_rows),
        TABLE_FOLDS: pd.DataFrame(fold_rows),
        TABLE_FF6: pd.DataFrame(ff_rows),
        TABLE_ABLATION: pd.DataFrame(abl_rows),
    }
