"""Weight construction shared by the strategies: ports of v27's portfolio/neutralization.py (NE), constructors.py
(CO), consolidation.py (CS), risk/constraints.py (RC), the stride rebalance of signal_analysis/horizon_audit.py (HA),
the consolidated execution of experiments/common.py (CM) and the cost-resilient BetaNeu HOLD and bands of
cost_resilient/optimizers.py (CRO:24-121); notes-p3 §3, §4.1, §7.2.

Ported op for op (same pandas/numpy calls and constructors), so the weights are bit-equal on CPU. The memory layout
of a returned frame or array is v27's and decides later reductions' bits (notes-p3 §9.2): callers convert with the
same `.to_numpy(dtype=np.float64)` calls v27 makes, and wrap arrays with `pd.DataFrame(..., copy=False)`.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from qam.common.types import PortfolioInputs, Sleeve
from qam.model.metrics import MIN_CROSS_SECTION
from qam.portfolio.simulator import ANN_DAYS

_LEG_EPS = 1e-12  # parity: a leg whose absolute sum is at most this is empty (NE:13-16)
TOP_Q = 0.10  # parity: CO:18-40, top/bottom decile; YAML buf_enter_q is dead in v27 (CFG:149)
BUF_EXIT_Q = 0.20  # parity: CO:44, buffer exit quantile; YAML buf_exit_q is dead in v27 (CFG:150)
DRIFT_FLOOR = 0.25  # parity: floor on 1 + gross in the construction-side drifts (CO:87, HA:31, RC:93, CRO)
ORTHO_CORR = 0.88  # parity: RPS:177, max |corr| with the chosen core (plan Q10)
_BETA_DENOM_EPS = 1e-12  # parity: NE:38
_SHARPE_EPS = 1e-12  # parity: CO:132
_SCHEDULE_EPS = 1e-12  # parity: CS:24, an all-zero schedule column is skipped
_CONS_ACTIVE_EPS = 1e-10  # parity: RC:60, |w| above this is an active name in the beta step
_CONS_MIN_ACTIVE = 10  # parity: RC:61, the beta step skips a row with fewer actives
_CONS_DENOM_EPS = 1e-10  # parity: RC:69
_CONS_GROSS_EPS = 1e-12  # parity: RC:41, 51, 75, 84
_ADV_FALLBACK = 50e6  # parity: RC:88, ADV of a NaN cell
_ADV_MIN = 1e6  # parity: RC:88
_THROTTLE_EPS = 1e-12  # parity: CRO:107
CONSOLIDATED_MAX_W = 0.05  # parity: CM:22, the single-name clip after consolidation (a default arg, not config)

# v27's STRATEGIES_V7 (YAML `strategies`), the order of build_8_strategies_for_score and of CANDIDATES_24.
RULES = (
    "rank_RAW", "top10_RAW", "top10_InvVol", "top10_Buf10_20", "top10_InvVol_Buf", "top10_BetaNeu_InvVol_Buf",
    "top10_HOLD5", "top10_InvVol_HOLD5",
)  # fmt: skip


def renorm_legs(w: pd.DataFrame) -> pd.DataFrame:
    """Long leg scaled to sum +1 and short leg to -1 per row (gross 2); a row missing either leg is all 0.

    NaN and ±inf count as 0 (NE:9-18).
    """
    W = np.nan_to_num(w.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    pos = np.maximum(W, 0.0)
    neg = np.maximum(-W, 0.0)
    ps = pos.sum(axis=1, keepdims=True)
    ns = neg.sum(axis=1, keepdims=True)
    pos = np.where(ps > _LEG_EPS, pos / np.maximum(ps, _LEG_EPS), 0.0)
    neg = np.where(ns > _LEG_EPS, neg / np.maximum(ns, _LEG_EPS), 0.0)
    out = np.where((ps > _LEG_EPS) & (ns > _LEG_EPS), pos - neg, 0.0)
    return pd.DataFrame(out, index=w.index, columns=w.columns)


def neutralize_beta(sc_df: pd.DataFrame, beta_df: pd.DataFrame, min_stocks: int = MIN_CROSS_SECTION) -> pd.DataFrame:
    """Scores residualized on lagged beta per row by OLS: `s - slope·(b - mean b)` over the names with a finite score
    and beta (others NaN). A row with fewer than `min_stocks` such names, or zero beta variance, keeps its scores
    (NaN included) (NE:22-43)."""
    S = sc_df.to_numpy(dtype=np.float64)
    B = beta_df.to_numpy(dtype=np.float64)
    out = np.full_like(S, np.nan)
    valid = np.isfinite(S) & np.isfinite(B)
    for t in range(S.shape[0]):
        v = valid[t]
        if v.sum() < min_stocks:
            out[t] = S[t]
            continue
        sv, bv = S[t, v], B[t, v]
        bc = bv - bv.mean()
        denom = float(np.dot(bc, bc))
        if denom > _BETA_DENOM_EPS:
            slope = float(np.dot(sv - sv.mean(), bc) / denom)
            out[t, v] = sv - slope * bc
        else:
            out[t, v] = sv
    return pd.DataFrame(out, index=sc_df.index, columns=sc_df.columns)


def strat_rank_raw(sc_df: pd.DataFrame) -> pd.DataFrame:
    """rank_RAW: the row's average ranks, demeaned, on the scored names, then renorm_legs (CO:13-15)."""
    rk = sc_df.rank(axis=1)
    return renorm_legs(rk.sub(rk.mean(axis=1), axis=0).where(sc_df.notna()).fillna(0.0))


def strat_top10_raw(sc_df: pd.DataFrame, q: float = TOP_Q) -> pd.DataFrame:
    """top10_RAW: +1 above the 1-q percentile rank, -1 at or below q, equal weight per leg (CO:18-25)."""
    p = sc_df.rank(axis=1, pct=True)
    raw = ((p > 1.0 - q).astype(float) - (p <= q).astype(float)).where(sc_df.notna()).fillna(0.0)
    return renorm_legs(raw)


def strat_top10_invvol(sc_df: pd.DataFrame, inv_vol_df: pd.DataFrame, q: float = TOP_Q) -> pd.DataFrame:
    """top10_InvVol: top10_RAW's legs weighted by inverse volatility (CO:28-37)."""
    p = sc_df.rank(axis=1, pct=True)
    raw = ((p > 1.0 - q).astype(float) - (p <= q).astype(float)).where(sc_df.notna()).fillna(0.0)
    return renorm_legs(raw * inv_vol_df.where(sc_df.notna()).fillna(0.0))


def strat_top10_buf(
    sc_df: pd.DataFrame,
    inv_vol_df: pd.DataFrame | None = None,
    q_in: float = TOP_Q,
    q_out: float = BUF_EXIT_Q,
) -> pd.DataFrame:
    """Hysteresis buffer: a name enters a leg beyond the q_in tail and stays while within the q_out tail; weight 1 or
    inv_vol (NaN as 0). Each leg is scaled to sum 1 only when its sum exceeds 1e-12, so one-leg days stay (unlike
    renorm_legs) (CO:40-70)."""
    pct = sc_df.rank(axis=1, pct=True).to_numpy(dtype=np.float64)
    act = sc_df.notna().to_numpy(dtype=bool)
    iv_arr = np.ones_like(pct) if inv_vol_df is None else np.nan_to_num(inv_vol_df.to_numpy(dtype=np.float64), nan=0.0)
    T, N = pct.shape
    W = np.zeros((T, N), dtype=np.float64)
    l_st = np.zeros(N, dtype=bool)
    s_st = np.zeros(N, dtype=bool)
    for t in range(T):
        p, a, iv = pct[t], act[t], iv_arr[t]
        p_ok = np.where(a & np.isfinite(p), p, 0.5)
        l_st = a & ((p_ok > 1.0 - q_in) | (l_st & (p_ok > 1.0 - q_out)))
        s_st = a & ((p_ok <= q_in) | (s_st & (p_ok <= q_out)))
        wl = np.where(l_st, iv, 0.0)
        ws = np.where(s_st, iv, 0.0)
        if wl.sum() > _LEG_EPS:
            wl /= wl.sum()
        if ws.sum() > _LEG_EPS:
            ws /= ws.sum()
        W[t] = wl - ws
    return pd.DataFrame(W, index=sc_df.index, columns=sc_df.columns)


def apply_overlapping_hold(w_target: pd.DataFrame, r_1d_df: pd.DataFrame, hold_days: int = 5) -> pd.DataFrame:
    """H overlapping tranches: tranche t % H takes the day's target, every tranche drifts on the previous day's
    returns (NaN as 0) with 1 + its gross floored at 0.25; the book is the mean of the filled tranches, then
    renorm_legs (CO:73-93)."""
    W = np.nan_to_num(w_target.to_numpy(dtype=np.float64), nan=0.0)
    R = np.nan_to_num(r_1d_df.to_numpy(dtype=np.float64), nan=0.0)
    T, N = W.shape
    tranches = np.zeros((hold_days, N), dtype=np.float64)
    W_out = np.zeros((T, N), dtype=np.float64)
    for t in range(T):
        if t > 0:
            rt_p = R[t - 1]
            g = tranches @ rt_p
            tranches = tranches * (1.0 + rt_p[None, :]) / np.maximum(1.0 + g[:, None], DRIFT_FLOOR)
        tranches[t % hold_days] = W[t]
        W_out[t] = tranches[: min(t + 1, hold_days)].mean(axis=0)
    return renorm_legs(pd.DataFrame(W_out, index=w_target.index, columns=w_target.columns))


def drift(w: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Weights `w` carried through one day of returns `r`, renormalized by 1 + the book's return floored at 0.25
    (HA:31-32, RC:92-93, CRO:49-50); unlike the simulator's 1e-6 floor."""
    gp = float(np.dot(w, r))
    return w * (1.0 + r) / max(1.0 + gp, DRIFT_FLOOR)


def non_overlapping_rebal_weights(w_daily_df: pd.DataFrame, r_1d_df: pd.DataFrame, stride: int = 5) -> pd.DataFrame:
    """Rebalance to the target on days t % stride == 0 only; in between the book drifts on returns (NaN as 0)
    (HA:19-33)."""
    W_tar = np.nan_to_num(w_daily_df.to_numpy(dtype=np.float64), nan=0.0)
    R = np.nan_to_num(r_1d_df.to_numpy(dtype=np.float64), nan=0.0)
    T, N = W_tar.shape
    W_out = np.zeros((T, N), dtype=np.float64)
    for t in range(T):
        if t % stride == 0:
            W_out[t] = W_tar[t]
        else:
            W_out[t] = drift(W_out[t - 1], R[t - 1])
    return pd.DataFrame(W_out, index=w_daily_df.index, columns=w_daily_df.columns)


def build_8_strategies_for_score(
    sc_df: pd.DataFrame,
    r_1d_df: pd.DataFrame,
    sigma_prev_df: pd.DataFrame,
    beta60_df: pd.DataFrame,
    hold_days: int = 5,
) -> dict[str, pd.DataFrame]:
    """The 8 rules of RULES on one role's scores, in that order (CO:96-119). inv_vol is 1/sigma_prev on the scored
    names, 0 elsewhere; BetaNeu buffers the beta-neutralized scores with the raw scores' inv_vol mask."""
    inv_vol = (1.0 / sigma_prev_df).where(sc_df.notna()).fillna(0.0)
    w_t10 = strat_top10_raw(sc_df)
    w_t10_iv = strat_top10_invvol(sc_df, inv_vol)
    sc_bn = neutralize_beta(sc_df, beta60_df)
    return {
        "rank_RAW": strat_rank_raw(sc_df),
        "top10_RAW": w_t10,
        "top10_InvVol": w_t10_iv,
        "top10_Buf10_20": strat_top10_buf(sc_df, None),
        "top10_InvVol_Buf": strat_top10_buf(sc_df, inv_vol),
        "top10_BetaNeu_InvVol_Buf": strat_top10_buf(sc_bn, inv_vol),
        "top10_HOLD5": apply_overlapping_hold(w_t10, r_1d_df, hold_days=hold_days),
        "top10_InvVol_HOLD5": apply_overlapping_hold(w_t10_iv, r_1d_df, hold_days=hold_days),
    }


def select_orthogonal_subset(
    ret_net_df: pd.DataFrame,
    experiments: Sequence[str],
    *,
    warmup: int,
    corr_thresh: float = ORTHO_CORR,
    ann_days: float = ANN_DAYS,
) -> list[str]:
    """The orthogonal core, from the first `warmup` rows only (CO:122-147).

    Candidates in descending warmup Sharpe (pandas `sort_values`: its tie order is pandas', kept for parity) are kept
    while their max |corr| with the kept ones is below `corr_thresh`; then each experiment (v27's EXPERIMENTS_V7,
    candidates named `<experiment>__<rule>`) with no member adds its best. Returned sorted.
    """
    sub = ret_net_df.iloc[:warmup]
    sharpes = (sub.mean() / (sub.std(ddof=1) + _SHARPE_EPS)) * math.sqrt(ann_days)
    order = sharpes.sort_values(ascending=False).index.tolist()
    corr = sub.corr()
    chosen: list[str] = []
    for cid in order:
        if not chosen or max(abs(float(corr.loc[cid, c])) for c in chosen) < corr_thresh:
            chosen.append(cid)
    for exp in experiments:
        if not any(c.startswith(f"{exp}__") for c in chosen):
            exp_cands = [c for c in order if c.startswith(f"{exp}__")]
            if exp_cands:
                chosen.append(exp_cands[0])
    return sorted(chosen)


def consolidate_positions(alloc_schedule: pd.DataFrame, cand_weights: Mapping[str, np.ndarray]) -> np.ndarray:
    """Positions `W[t] = Σ_k a[t,k]·W_k[t]` over the schedule's columns (NaN allocation as 0), skipping a column whose
    allocations are all within 1e-12 of 0 (CS:9-26). `cand_weights` are arrays, as v27 holds its candidates."""
    cols = list(alloc_schedule.columns)
    first_w = next(iter(cand_weights.values()))
    T, N = first_w.shape
    if alloc_schedule.shape[0] != T:
        raise ValueError(f"Schedule length {alloc_schedule.shape[0]} != {T}")
    A = np.nan_to_num(alloc_schedule.to_numpy(dtype=np.float64), nan=0.0)
    W_cons = np.zeros((T, N), dtype=np.float64)
    for j, cname in enumerate(cols):
        aj = A[:, j]
        if float(np.abs(aj).max()) > _SCHEDULE_EPS:
            W_cons += aj[:, None] * cand_weights[cname]
    return W_cons


def apply_portfolio_constraints(
    W_in: np.ndarray,
    beta60_np: np.ndarray | None = None,
    sectors: np.ndarray | None = None,
    adv20_np: np.ndarray | None = None,
    r1d_np: np.ndarray | None = None,
    max_single_w: float | None = 0.030,
    max_gross: float | None = None,
    max_abs_beta: float | None = None,
    max_sector_net: float | None = None,
    max_adv_frac: float | None = None,
    book_size: float = 20_000_000.0,
) -> np.ndarray:
    """v27's post-consolidation constraints, in its order (RC:10-97); a None limit (or input) skips its step:

    1. clip each weight to ±max_single_w;
    2. sector net above +max (below -max): the excess comes off the sector's longs (shorts) pro rata;
    3. beta: on a row with >= 10 actives and |w·β| > max (β NaN as 1), subtract the demeaned-β tilt that brings it
       to ±max, on the actives only, then rescale to the old gross;
    4. clip again; 5. scale rows above max_gross down to it;
    6. ADV: from t = 1 the change from the drifted previous row is clipped to ±max_adv_frac·ADV/book_size
       (ADV NaN as 50e6, at least 1e6; returns NaN as 0).
    """
    W = np.nan_to_num(W_in.astype(np.float64), nan=0.0)
    T, _ = W.shape

    if max_single_w is not None:
        W = np.clip(W, -max_single_w, max_single_w)

    if max_sector_net is not None and sectors is not None:
        for sec in np.unique(sectors):
            sm = sectors == sec
            sec_net = W[:, sm].sum(axis=1)
            over_p = sec_net > max_sector_net
            if np.any(over_p):
                ex = sec_net[over_p] - max_sector_net
                sub = W[over_p][:, sm]
                pos = np.maximum(sub, 0.0)
                share = pos / np.maximum(pos.sum(axis=1, keepdims=True), _CONS_GROSS_EPS)
                W[np.ix_(over_p, sm)] = sub - share * ex[:, None]
            over_n = sec_net < -max_sector_net
            if np.any(over_n):
                ex = (-sec_net[over_n]) - max_sector_net
                sub = W[over_n][:, sm]
                neg = np.maximum(-sub, 0.0)
                share = neg / np.maximum(neg.sum(axis=1, keepdims=True), _CONS_GROSS_EPS)
                W[np.ix_(over_n, sm)] = sub + share * ex[:, None]

    if max_abs_beta is not None and beta60_np is not None:
        B = np.nan_to_num(beta60_np, nan=1.0)
        for t in range(T):
            w_t = W[t]
            b_t = B[t]
            act = np.abs(w_t) > _CONS_ACTIVE_EPS
            if act.sum() < _CONS_MIN_ACTIVE:
                continue
            port_b = float(np.dot(w_t, b_t))
            if abs(port_b) > max_abs_beta:
                target_b = math.copysign(max_abs_beta, port_b)
                b_a = b_t[act]
                bc = b_a - b_a.mean()
                denom = float(np.dot(bc, bc))
                if denom > _CONS_DENOM_EPS:
                    adj = ((port_b - target_b) / denom) * bc
                    w_t_new = w_t.copy()
                    w_t_new[act] = w_t[act] - adj
                    g_old = float(np.abs(w_t).sum())
                    g_new = float(np.abs(w_t_new).sum())
                    if g_new > _CONS_GROSS_EPS:
                        w_t_new *= g_old / g_new
                    W[t] = w_t_new

    if max_single_w is not None:
        W = np.clip(W, -max_single_w, max_single_w)

    if max_gross is not None:
        g = np.abs(W).sum(axis=1)
        s = np.where(g > max_gross, max_gross / np.maximum(g, _CONS_GROSS_EPS), 1.0)
        W = W * s[:, None]

    if max_adv_frac is not None and adv20_np is not None and r1d_np is not None:
        ADV = np.maximum(np.nan_to_num(adv20_np, nan=_ADV_FALLBACK), _ADV_MIN)
        R = np.nan_to_num(r1d_np, nan=0.0)
        max_dw = (max_adv_frac * ADV) / book_size
        for t in range(1, T):
            dr = drift(W[t - 1], R[t - 1])
            dw = np.clip(W[t] - dr, -max_dw[t], max_dw[t])
            W[t] = dr + dw

    return W


def run_consolidated_strategy(
    group: str,
    alloc_schedule: pd.DataFrame,
    cand_weights: Mapping[str, np.ndarray],
    inp: PortfolioInputs,
    max_single_w: float | None = CONSOLIDATED_MAX_W,
) -> tuple[Sleeve, dict[str, pd.Series]]:
    """v27's run_consolidated_strategy (CM:17-73): the schedule's sleeves netted into one book
    (consolidate_positions), clipped to ±max_single_w, and simulated with the experiment's costs (`inp.simulate`
    as bound: baseline bps, full costs, no inception zero trade). Returns the sleeve and its 13 series.

    v27's `cost_bps` and `apply_full_constraints` arguments are left out: no v27 caller sets them.
    """
    if inp.simulate is None:
        raise ValueError("run_consolidated_strategy: inp.simulate is not set (the Simulator binds it)")
    W = consolidate_positions(alloc_schedule, cand_weights)
    if max_single_w is not None:
        W = apply_portfolio_constraints(W, max_single_w=max_single_w)
    # copy=False keeps v27's numpy book as is: its layout decides later reductions' bits (notes-p3 §9.2).
    W_df = pd.DataFrame(W, index=inp.dates, columns=inp.sec_ids, copy=False)
    return Sleeve(W_df, group, alloc_schedule), inp.simulate(W_df, inp)


def apply_l1_no_trade_band(
    W_tar: np.ndarray, r1_np: np.ndarray, band: float = 0.0010, max_gross: float | None = 2.0
) -> np.ndarray:
    """No-trade band: each name trades toward its target minus `band` (soft threshold around the drifted book), then
    a row above max_gross is scaled down to it. Day 0 is the target (NaN as 0); `r1_np` must be NaN-free
    (CRO:39-60)."""
    T, N = W_tar.shape
    W = np.zeros((T, N), dtype=np.float64)
    W[0] = np.nan_to_num(W_tar[0], nan=0.0)
    for t in range(1, T):
        dr = drift(W[t - 1], r1_np[t - 1])
        diff = np.nan_to_num(W_tar[t], nan=0.0) - dr
        dw = np.sign(diff) * np.maximum(np.abs(diff) - band, 0.0)
        w = dr + dw
        if max_gross is not None:
            g = float(np.abs(w).sum())
            if g > max_gross:
                w *= max_gross / g
        W[t] = w
    return W


def apply_partial_rebalance(
    W_tar: np.ndarray, r1_np: np.ndarray, gamma: float = 0.35, max_gross: float | None = 2.0
) -> np.ndarray:
    """Gârleanu-Pedersen partial rebalance: `(1 - gamma)·drifted + gamma·target`, gross capped as the band
    (CRO:63-82)."""
    T, N = W_tar.shape
    W = np.zeros((T, N), dtype=np.float64)
    W[0] = np.nan_to_num(W_tar[0], nan=0.0)
    for t in range(1, T):
        dr = drift(W[t - 1], r1_np[t - 1])
        w = (1.0 - gamma) * dr + gamma * np.nan_to_num(W_tar[t], nan=0.0)
        if max_gross is not None:
            g = float(np.abs(w).sum())
            if g > max_gross:
                w *= max_gross / g
        W[t] = w
    return W


def apply_turnover_throttle(
    W_tar: np.ndarray, r1_np: np.ndarray, max_daily_1way: float = 0.20, prioritize_largest: bool = True
) -> np.ndarray:
    """Daily turnover budget `Σ|dw| <= 2·max_daily_1way` around the drifted book: the trade is projected onto the L1
    ball (Duchi et al. 2008 water-filling, largest trades first) or, with `prioritize_largest=False`, scaled
    (CRO:85-121)."""
    T, N = W_tar.shape
    W = np.zeros((T, N), dtype=np.float64)
    W[0] = np.nan_to_num(W_tar[0], nan=0.0)
    max_2way = 2.0 * max_daily_1way
    for t in range(1, T):
        dr = drift(W[t - 1], r1_np[t - 1])
        diff = np.nan_to_num(W_tar[t], nan=0.0) - dr
        abs_d = np.abs(diff)
        tot = float(abs_d.sum())
        if tot <= max_2way or tot <= _THROTTLE_EPS:
            W[t] = dr + diff
        elif not prioritize_largest:
            W[t] = dr + diff * (max_2way / tot)
        else:
            u = np.sort(abs_d)[::-1]
            cssv = np.cumsum(u) - max_2way
            ind = np.arange(1, N + 1, dtype=np.float64)
            cond = u - cssv / ind > 0.0
            rho = int(np.nonzero(cond)[0][-1])
            tau = cssv[rho] / float(rho + 1)
            dw = np.sign(diff) * np.maximum(abs_d - tau, 0.0)
            W[t] = dr + dw
    return W


def build_betaneu_invvol_hold(
    score_df: pd.DataFrame,
    beta_df: pd.DataFrame,
    sigma_df: pd.DataFrame,
    ret1d_df: pd.DataFrame,
    hold_days: int = 5,
    q: float = TOP_Q,
) -> np.ndarray:
    """BetaNeu InvVol HOLD: top10_InvVol on the beta-neutralized score (inverse vol where the raw score is finite),
    held in `hold_days` overlapping tranches (CRO:24-36). Returns v27's array (`.to_numpy(dtype=float64)`)."""
    sc_bn = neutralize_beta(score_df, beta_df)
    inv_vol = (1.0 / sigma_df).where(score_df.notna()).fillna(0.0)
    w_t10 = strat_top10_invvol(sc_bn, inv_vol, q=q)
    return apply_overlapping_hold(w_t10, ret1d_df, hold_days=hold_days).to_numpy(dtype=np.float64)
