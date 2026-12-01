"""Recipes shared by the v27 strategies (v27_suite, cost_resilient): v27's 24 candidates (parity_audit.py,
PA:19-114), Method F (method_f_hierarchical.py, MF:24-104) and Method G (risk/method_g_overlay.py, MG:17-129), the
functions v27's suite and its cost-resilient pipeline both call, plus the small helpers the strategies share.

Public free functions, no variant here (common.variant.discover imports this module and registers nothing). Ported
op for op from v27: books are v27's numpy arrays, wrapped with `as_frame` (copy=False keeps their memory layout,
which decides later bits, notes-p3 §9.2).
"""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np
import pandas as pd

from qam.common.types import PortfolioInputs, Sleeve
from qam.portfolio import allocation as al
from qam.portfolio import construction as co
from qam.portfolio.simulator import ANN_DAYS

# v27's EXPERIMENTS_V7, in YAML order.
V27_ROLES = ("raw_t1", "risk_t1", "risk_t5")
CANDIDATES_24 = tuple(f"{role}__{rule}" for role in V27_ROLES for rule in co.RULES)  # CFG:30-32, role-major
CANDIDATES_1D_16 = tuple(f"{role}__{rule}" for role in V27_ROLES[:2] for rule in co.RULES)  # CFG:33-35, 1-day roles

# Method F (MF:24-104)
F_GROUP = "Method_F_Hierarchical"  # parity
F_L2_CAP, F_L1_CAP, F_EMA = 0.45, 0.60, 0.50  # parity: MF:45, 61, 48, 64

# Method G (MG:17-129)
G_GROUP = "Method_G_RiskOverlay"  # parity
G_CLIP = 0.035  # parity: MG:95-108, G1-G4's single-name clip (not the overlay's max_single_w)
G_VOL_FALLBACK = 0.10  # parity: MG:49, vol estimate before both windows fill
G_VOL_FLOOR = 0.025  # parity: MG:52
G_VT_START = 25  # parity: MG:56, rows held at scale 1
G_DD_FREE, G_DD_SPAN, G_DD_MIN_SCALE = 0.035, 0.085, 0.45  # parity: MG:63
G_CVAR_START, G_CVAR_WINDOW = 65, 63  # parity: MG:67-68
G_CVAR_TARGET, G_CVAR_FLOOR, G_CVAR_MIN_SCALE = 0.0125, 0.005, 0.50  # parity: MG:71


class Overlay(NamedTuple):
    """Method G's limits, as v27's RiskOverlayConfig fields."""

    target_vol: float
    vol_scale_min: float
    vol_scale_max: float
    max_gross: float
    max_single_w: float
    max_abs_beta: float
    max_sector_net: float
    max_adv_frac: float


class Entry(NamedTuple):
    """A built sleeve and its 13 simulator series as v27 computed them (picks and tables read them)."""

    sleeve: Sleeve
    bt: dict[str, pd.Series]


def as_frame(W: np.ndarray, inp: PortfolioInputs) -> pd.DataFrame:
    """v27's numpy book as a [dates x sec_ids] frame over the same array: copy=False keeps its memory layout, which
    pandas would otherwise change by copying."""
    return pd.DataFrame(W, index=inp.dates, columns=inp.sec_ids, copy=False)


def bound_cost(inp: PortfolioInputs, key: str) -> float:
    """One of the experiment's costs (`inp.costs`, which `simulator.bind_costs` binds into `inp.simulate` too), for a
    recipe that reads v27's YAML cost directly (G5's ADV limit and the ADMMs' ADV band read the book size)."""
    if inp.costs is None:
        raise ValueError(
            f"inp.costs is not set, so {key!r} cannot be read: bind the experiment's costs with "
            "qam.portfolio.simulator.bind_costs (the Simulator does)"
        )
    if key not in {f.name for f in dataclasses.fields(inp.costs)}:
        raise ValueError(f"no cost {key!r}; the costs are {[f.name for f in dataclasses.fields(inp.costs)]}")
    return float(getattr(inp.costs, key))


# --- the 24 candidates (PA:19-114) ---


def candidates(
    inp: PortfolioInputs, roles: Sequence[str], hold_days: int
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, pd.Series]]]:
    """The 8 construction rules on each role's scores (PA:19-114): {`<role>__<rule>`: v27's numpy book} and each
    book's 13 simulator series at the bound costs (`inp.simulate` as bound)."""
    cand_weights: dict[str, np.ndarray] = {}
    cand_bts: dict[str, dict[str, pd.Series]] = {}
    for role in roles:
        w_dict = co.build_8_strategies_for_score(
            inp.scores[role], inp.ret1d, inp.sigma_prev, inp.beta_prev, hold_days=hold_days
        )
        for rule in co.RULES:
            cid = f"{role}__{rule}"
            W_np = w_dict[rule].to_numpy(dtype=np.float64)
            cand_weights[cid] = W_np
            cand_bts[cid] = inp.simulate(as_frame(W_np, inp), inp)
    return cand_weights, cand_bts


# --- Method F (MF:24-104) ---


def method_f(
    inp: PortfolioInputs,
    cand_weights: Mapping[str, np.ndarray],
    ret_net_df: pd.DataFrame,
    roles: Sequence[str],
    warmup: int,
    purge: int,
) -> dict[str, Entry]:
    """Method F (MF:24-104): F1-F4, two-level ERC over groups of the 24 candidates (`ret_net_df`: their net returns,
    in CANDIDATES_24 order) with the walk-forward `warmup`/`purge`, each consolidated and fully costed."""
    dates = inp.dates

    def two_level(groups: dict[str, list[str]], l1_erc: bool) -> Entry:
        # Level 2: ERC inside each group; a group's return is its sleeves' net returns under that schedule.
        l2_scheds: dict[str, pd.DataFrame] = {}
        grp_rets = {}
        for gname, cols in groups.items():
            sch = al.causal_wf_schedule(
                ret_net_df[cols],
                dates,
                lambda X, wp, t: al.solve_erc(al.ledoit_wolf_cov(X), w_max=F_L2_CAP),
                warmup=warmup,
                purge=purge,
                ema_alpha=F_EMA,
            )
            l2_scheds[gname] = sch
            grp_rets[gname] = (ret_net_df[cols].to_numpy(dtype=np.float64) * sch.to_numpy(dtype=np.float64)).sum(
                axis=1
            )

        # Level 1: EW or ERC across the groups' returns.
        grp_ret_df = pd.DataFrame(grp_rets, index=dates)
        if l1_erc:
            l1_sched = al.causal_wf_schedule(
                grp_ret_df,
                dates,
                lambda X, wp, t: al.solve_erc(al.ledoit_wolf_cov(X), w_max=F_L1_CAP),
                warmup=warmup,
                purge=purge,
                ema_alpha=F_EMA,
            )
        else:
            l1_sched = pd.DataFrame(1.0 / len(groups), index=dates, columns=list(groups.keys()))

        full_sched = pd.DataFrame(0.0, index=dates, columns=list(CANDIDATES_24))
        for gname, cols in groups.items():
            g_w = l1_sched[gname].to_numpy(dtype=np.float64)[:, None]
            full_sched[cols] += g_w * l2_scheds[gname][cols].to_numpy(dtype=np.float64)
        return Entry(*co.run_consolidated_strategy(F_GROUP, full_sched, cand_weights, inp))

    pred_groups = {e: [f"{e}__{s}" for s in co.RULES] for e in roles}
    const_groups = {s: [f"{e}__{s}" for e in roles] for s in co.RULES}
    horizon_groups = {
        "Horiz_1d_FastCore": list(CANDIDATES_1D_16),
        "Horiz_5d_SlowDiv": [f"risk_t5__{s}" for s in co.RULES],
    }  # parity: MF:97-100
    return {
        "F1_Hier_PredEW_StratERC": two_level(pred_groups, l1_erc=False),
        "F2_Hier_PredERC_StratERC": two_level(pred_groups, l1_erc=True),
        "F3_Hier_ConstERC_PredERC": two_level(const_groups, l1_erc=True),
        "F4_Hier_Dual1d5d_ERC": two_level(horizon_groups, l1_erc=True),
    }


# --- Method G (MG:17-129) ---


def method_g(
    W0: np.ndarray, schedule: pd.DataFrame | None, prefix: str, inp: PortfolioInputs, overlay: Overlay
) -> dict[str, Entry]:
    """G0-G5 on one base book `W0` (v27's numpy book; `schedule` is the base's, reported by every overlay): causal
    portfolio-level scales from the base's cost-free return W0[t]·r[t] (vol target, drawdown brake, CVaR cap, each
    read up to row t - 1), then constraints with the `overlay` limits; each fully costed."""
    ov = overlay
    W0 = W0.copy()  # v27's ndarray.copy(): C order, whatever the base's
    T, _ = W0.shape
    r1_np = inp.ret1d.fillna(0.0).to_numpy(dtype=np.float64)
    adv_np = inp.adv20.to_numpy(dtype=np.float64)
    beta_np = inp.beta_prev.to_numpy(dtype=np.float64)

    port_r_raw = np.einsum("ij,ij->i", W0, r1_np)

    # 1. Vol target: 20d/63d blend, lagged one row (MG:38-56).
    r_ser = pd.Series(port_r_raw)
    v20 = r_ser.rolling(20, min_periods=10).std().shift(1).to_numpy(dtype=np.float64) * math.sqrt(ANN_DAYS)
    v63 = r_ser.rolling(63, min_periods=20).std().shift(1).to_numpy(dtype=np.float64) * math.sqrt(ANN_DAYS)
    vol_hat = np.where(np.isfinite(v20) & np.isfinite(v63), np.maximum(v20, 0.5 * v20 + 0.5 * v63), G_VOL_FALLBACK)
    scale_vt = np.clip(ov.target_vol / np.maximum(vol_hat, G_VOL_FLOOR), ov.vol_scale_min, ov.vol_scale_max)
    scale_vt[:G_VT_START] = 1.0

    # 2. Drawdown brake on the lagged drawdown (MG:58-63).
    nav_raw = np.cumprod(1.0 + np.clip(port_r_raw, -0.5, 1.0))  # parity: MG:59
    hwm_raw = np.maximum.accumulate(np.maximum(nav_raw, 1.0))
    dd_lag = np.zeros(T, dtype=np.float64)
    dd_lag[1:] = -(nav_raw[:-1] / hwm_raw[:-1] - 1.0)
    scale_dd = np.clip(1.0 - np.maximum(dd_lag - G_DD_FREE, 0.0) / G_DD_SPAN, G_DD_MIN_SCALE, 1.0)

    # 3. 95% CVaR cap on rows [t - 63, t) (MG:65-71).
    cvar_lag = np.full(T, 0.01, dtype=np.float64)  # parity: MG:66
    for t in range(G_CVAR_START, T):
        win = port_r_raw[t - G_CVAR_WINDOW : t]
        q05 = np.percentile(win, 5.0)  # parity: MG:69
        cvar_lag[t] = max(-float(win[win <= q05].mean()), 1e-4)  # parity: MG:70
    scale_cvar = np.clip(G_CVAR_TARGET / np.maximum(cvar_lag, G_CVAR_FLOOR), G_CVAR_MIN_SCALE, 1.0)

    W_vt = co.apply_portfolio_constraints(W0 * scale_vt[:, None], max_single_w=G_CLIP)
    W_vt_gc = co.apply_portfolio_constraints(W0 * scale_vt[:, None], max_single_w=G_CLIP, max_gross=ov.max_gross)
    W_vt_dd = co.apply_portfolio_constraints(
        W0 * (scale_vt * scale_dd)[:, None], max_single_w=G_CLIP, max_gross=ov.max_gross
    )
    W_vt_cvar = co.apply_portfolio_constraints(
        W0 * (scale_vt * scale_dd * scale_cvar)[:, None], max_single_w=G_CLIP, max_gross=ov.max_gross
    )
    W_full = co.apply_portfolio_constraints(
        W0 * (scale_vt * scale_dd * scale_cvar)[:, None],
        beta60_np=beta_np,
        sectors=inp.sectors,
        adv20_np=adv_np,
        r1d_np=r1_np,
        max_single_w=ov.max_single_w,
        max_gross=ov.max_gross,
        max_abs_beta=ov.max_abs_beta,
        max_sector_net=ov.max_sector_net,
        max_adv_frac=ov.max_adv_frac,
        book_size=bound_cost(inp, "book_size"),
    )
    out: dict[str, Entry] = {}
    for tag, W_mod in (
        ("G0_Base", W0),
        ("G1_VolTgt09", W_vt),
        ("G2_VolTgt09_Gross18", W_vt_gc),
        ("G3_VolTgt09_DDScale", W_vt_dd),
        ("G4_VolTgt09_DD_CVaRCap", W_vt_cvar),
        ("G5_FullConstrainedOverlay", W_full),
    ):  # parity: MG:122-129, names fixed whatever the overlay values
        W_df = as_frame(W_mod, inp)
        out[f"{prefix}_{tag}"] = Entry(Sleeve(W_df, G_GROUP, schedule), inp.simulate(W_df, inp))
    return out
