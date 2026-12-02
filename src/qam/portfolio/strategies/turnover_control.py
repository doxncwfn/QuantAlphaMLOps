"""turnover_control: Hiếu's score-to-position schemes and turnover controls (author Phạm Quang Hiếu; cell 0 of
legacy/notebooks/noshuffle.ipynb, NB lines 586-834; notes-p3 §8). Not part of v27: the notebook is the reference.

For each role in `roles` and each scheme in `schemes`, two sleeves (in that order, role by role):
- `{role}__{scheme}_RAW`: the scheme on the role's scores of the day;
- `{role}__{scheme}_DECAY`: the scheme on linearly decayed scores (weights window..1 over the last
  `score_decay_window` rows), then the turnover control: an EMA toward the drifted book (`position_ema` on the drift),
  a hump (cells moving less than `hump_bps` keep the drift) and a cap that blends the trade toward the drifted book
  when the one-way turnover exceeds `target_turnover`, renormalized on the day's active names at each step.

Schemes (each a gross-2 book, long leg +1 and short leg -1 where both exist):
- `rank`: cross-sectional rank, demeaned, each leg scaled to 1;
- `norm11`: demeaned score divided by its max |.| (in [-1, 1]), scaled to sum |w| = 2 (score-proportional, the legs
  are not balanced);
- `top10`: equal weights on the top and bottom `q` of the rank.

The weight construction is the notebook's, op for op (bit-equal to the test-side copy of it); the PnL is not: the
Simulator charges every sleeve v27's costs with the shared simulator (plan Q13), and the extras' brain stats
(`performance.brain_stats_hieu`) read its gross PnL and traded series. Differences:

From the notebook:
- The notebook scores each experiment on its own dates (>= 20 usable rows of that experiment) and labels; here every
  role is on the base role's dates (`inp.dates`), as v27 aligns all roles to raw_t1. A role's day with fewer than
  MIN_CROSS_SECTION (20, the notebook's MIN_STOCKS) scores is masked to no score: both sleeves hold no book that day,
  where the notebook would drop the date (its book then drifts through it). The masked row still takes a slot of the
  decay window, where the notebook's window skips the dropped date.
- The drift returns are the notebook's `label.where(score).fillna(0)` with the base role's label (every role's label
  is raw_1d[t], so they differ only where the base role has no row): `inp.ret1d.where(score).fillna(0)`.
- PnL: the shared simulator (TC, borrow, financing, impact; drift floor 1e-6) instead of `run_portfolio` (gross minus
  linear TC; unfloored drift). Gross and traded agree up to the summation order wherever 1 + gross[t-1] > 1e-6
  (tests/test_strategy_turnover_control.py). The notebook's headline is the gross Sharpe on every date; the
  leaderboard's is v27's Net2 Sharpe from row `warmup` on. The brain stats here are the notebook's (gross, no warmup
  slice) on the simulator's series.

From v27 (notes-p3 §8 table):
- one-leg days keep their leg (`_renorm_legs`, `_ew`, `_norm_day` rescale it to gross 2) where v27 zeroes the row;
- the turnover control drifts with a 1e-6 floor on 1 + gross (v27's construction-side drifts use 0.25);
- turnover is controlled by an EMA on positions, a hard hump and a proportional cap with renormalization, not by v27's
  partial rebalance, soft-threshold no-trade band or L1 throttle; scores decay linearly, not by EMA or Kalman;
- names leaving the active set are liquidated the same day (`_norm_day` zeroes them), where v27's books drift on;
- `norm11` has no v27 equivalent.

Look-ahead (notes-p3 §9.4): W[t] reads scores up to t and returns up to t - 1 (the drift), nothing is fitted or picked
on the OOS period, so every sleeve is causal from row 0. `warmup` and `purge` are accepted (the family's run-time
args) and unused.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from qam.common.errors import ConfigError
from qam.common.types import PortfolioInputs, Sleeve, StrategyResult
from qam.model.metrics import MIN_CROSS_SECTION
from qam.portfolio import performance as pf
from qam.portfolio.strategies.base import KNOWN_ROLE_TARGETS, Strategy, check_roles

log = logging.getLogger(__name__)

SCHEMES = ("rank", "norm11", "top10")  # the notebook's SCHEMES keys "rank", "norm[-1,1]", "top10_LS"
RAW_GROUP = "TurnoverControl_RAW"
DECAY_GROUP = "TurnoverControl_DECAY"
# The notebook fixes these inside its functions; the strategy's params do not expose them.
NORM11_EPS = 1e-12  # parity: NB w_norm11 (lines 604-605), added to max |c| and to sum |c|
DECAY_DEN_MIN = 1e-12  # parity: NB ts_decay_linear_df (line 632), floor on the decay weights' sum
LEG_EPS = 1e-12  # parity: NB apply_turnover_control._norm_day (lines 655-658), a leg / book below this is empty
TC_DRIFT_FLOOR = 1e-6  # parity: NB apply_turnover_control (line 665), floor on 1 + gross in the drift
GROSS = 2.0  # parity: NB w_norm11 and _norm_day, sum |w| of a one-leg or score-proportional book
BPS = 1e-4  # NB line 649, hump_bps -> a weight


# --- the schemes (NB 586-612) ---


def _renorm_legs(w: pd.DataFrame) -> pd.DataFrame:
    """NB renorm_legs: each leg divided by its sum, NaN -> 0, so a one-leg row keeps its leg (v27's zeroes it)."""
    pos, neg = w.clip(lower=0.0), (-w).clip(lower=0.0)
    return pos.div(pos.sum(axis=1), axis=0).fillna(0.0) - neg.div(neg.sum(axis=1), axis=0).fillna(0.0)


def _ew(mask: pd.DataFrame) -> pd.DataFrame:
    """NB _ew: equal weights summing to 1 over the True cells of each row, 0 on an empty row."""
    m = mask.astype(float)
    return m.div(m.sum(axis=1), axis=0).fillna(0.0)


def w_rank(sc: pd.DataFrame) -> pd.DataFrame:
    """NB w_rank: rank, demean, NaN -> 0, each leg to 1."""
    r = sc.rank(axis=1)
    return _renorm_legs(r.sub(r.mean(axis=1), axis=0).fillna(0.0))


def w_norm11(sc: pd.DataFrame) -> pd.DataFrame:
    """NB w_norm11: demeaned score over its max |.| (in [-1, 1]), scaled to sum |w| = 2."""
    c = sc.sub(sc.mean(axis=1), axis=0)
    c = c.div(c.abs().max(axis=1) + NORM11_EPS, axis=0)
    return (c.div(c.abs().sum(axis=1) + NORM11_EPS, axis=0) * GROSS).fillna(0.0)


def w_top10(sc: pd.DataFrame, q: float) -> pd.DataFrame:
    """NB w_top10: equal weights long on rank pct > 1 - q, short on rank pct <= q."""
    p = sc.rank(axis=1, pct=True)
    return _ew(p > 1 - q) - _ew(p <= q)


def scheme_weights(scheme: str, sc: pd.DataFrame, *, q: float) -> pd.DataFrame:
    """The notebook's `fn(sc).reindex_like(sc).fillna(0.0)` for one scheme (NB 806, 812)."""
    fns: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
        "rank": w_rank,
        "norm11": w_norm11,
        "top10": lambda s: w_top10(s, q),
    }
    return fns[scheme](sc).reindex_like(sc).fillna(0.0)


# --- score decay and turnover control (NB 614-688) ---


def decay_linear(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """NB ts_decay_linear_df: weights window, ..., 1 on rows t, ..., t - window + 1 over the finite cells; NaN where
    row t is NaN. A window <= 1 returns `df` itself."""
    if window <= 1:
        return df
    arr = df.to_numpy(dtype=np.float64)
    valid = ~np.isnan(arr)
    arr_z = np.where(valid, arr, 0.0)
    T, N = arr.shape
    num = np.zeros((T, N), dtype=np.float64)
    den = np.zeros((T, N), dtype=np.float64)
    for k in range(window):
        wt = float(window - k)
        if k == 0:
            num += wt * arr_z
            den += wt * valid
        else:
            num[k:] += wt * arr_z[:-k]
            den[k:] += wt * valid[:-k]
    out = np.where(valid & (den > 0), num / np.maximum(den, DECAY_DEN_MIN), np.nan)
    return pd.DataFrame(out, index=df.index, columns=df.columns)


def _norm_day(vec: np.ndarray, act_row: np.ndarray) -> np.ndarray:
    """NB _norm_day: zero the inactive names; legs to ±1 if both exist, else the one leg to gross 2, else as is."""
    v = np.where(act_row, vec, 0.0)
    pos, neg = np.maximum(v, 0.0), np.maximum(-v, 0.0)
    ps, ns = pos.sum(), neg.sum()
    if ps > LEG_EPS and ns > LEG_EPS:
        return pos / ps - neg / ns
    gs = np.abs(v).sum()
    return v * (GROSS / gs) if gs > LEG_EPS else v


def turnover_control(
    w_target: pd.DataFrame,
    r: pd.DataFrame,
    active: pd.DataFrame,
    *,
    position_ema: float,
    hump_bps: float,
    target_turnover: float,
) -> pd.DataFrame:
    """NB apply_turnover_control: the book W[t] from the target W_tar[t], the book drifted from t - 1 with r[t - 1]
    (`r` NaN-free), and the active names of day t. `hump_bps` 0 disables the hump and `target_turnover` 0 the cap."""
    W_tar = w_target.to_numpy(dtype=np.float64)
    R = r.to_numpy(dtype=np.float64)
    ACT = active.to_numpy(dtype=bool)
    T, N = W_tar.shape
    W_out = np.zeros((T, N), dtype=np.float64)
    hump_th = hump_bps * BPS

    W_out[0] = _norm_day(W_tar[0], ACT[0])
    for t in range(1, T):
        gross_prev = float(np.dot(W_out[t - 1], R[t - 1]))
        drifted = W_out[t - 1] * (1.0 + R[t - 1]) / max(1.0 + gross_prev, TC_DRIFT_FLOOR)
        # (1) EMA toward the drifted book.
        w_cand = (1.0 - position_ema) * W_tar[t] + position_ema * drifted
        # (2) Hump: cells that would move less than the threshold keep the drift.
        if hump_th > 0:
            keep_old = np.abs(w_cand - drifted) < hump_th
            w_cand = np.where(keep_old, drifted, w_cand)
        w_cand = _norm_day(w_cand, ACT[t])
        # (3) Cap: the names leaving are liquidated first, the rest of the trade is scaled to the target turnover.
        if target_turnover is not None and target_turnover > 0:
            d_act = _norm_day(drifted, ACT[t])
            step_tvr = 0.5 * np.abs(w_cand - d_act).sum()
            if step_tvr > target_turnover:
                eta = target_turnover / step_tvr
                w_cand = _norm_day((1.0 - eta) * d_act + eta * w_cand, ACT[t])
        W_out[t] = w_cand
    return pd.DataFrame(W_out, index=w_target.index, columns=w_target.columns)


# --- the strategy ---


def _names(what: str, values: Any, known: Sequence[str]) -> tuple[str, ...]:
    if isinstance(values, str) or not isinstance(values, Sequence) or not values:
        raise ConfigError(f"turnover_control: {what} must be a non-empty list, got {values!r}")
    out = tuple(values)
    if len(set(out)) != len(out):
        raise ConfigError(f"turnover_control: {what} must be distinct, got {list(out)}")
    if unknown := [v for v in out if v not in known]:
        singular = what[:-1]
        raise ConfigError(f"turnover_control: unknown {singular} {unknown}; choose from {list(known)}")
    return out


def _real(what: str, value: Any, ok: Callable[[float], bool], rule: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not ok(value):
        raise ConfigError(f"turnover_control: {what} must be {rule}, got {value!r}")
    return float(value)


class TurnoverControl(Strategy):
    name = "turnover_control"
    # The RAW books are the individual schemes; the DECAY ones (turnover-controlled) are what the tables rank.
    CANDIDATE_GROUPS = (RAW_GROUP,)

    def __init__(
        self,
        warmup: int,
        purge: int,
        roles: Sequence[str],
        schemes: Sequence[str],
        q: float,
        score_decay_window: int,
        position_ema: float,
        hump_bps: float,
        target_turnover: float,
    ):
        # Roles come from the params (Task 7 ruling): validated here, since load_inputs only logs an unknown role.
        self.ROLES = _names("roles", roles, tuple(KNOWN_ROLE_TARGETS))
        self.BASE_ROLE = self.ROLES[0]
        self.ROLE_TARGETS = {role: KNOWN_ROLE_TARGETS[role] for role in self.ROLES}
        check_roles(self)
        self.schemes = _names("schemes", schemes, SCHEMES)
        self.q = _real("q", q, lambda x: 0.0 < x <= 0.5, "in (0, 0.5]")
        window = score_decay_window
        if isinstance(window, bool) or not isinstance(window, int) or window < 1:
            raise ConfigError(f"turnover_control: score_decay_window must be an integer >= 1, got {window!r}")
        self.score_decay_window = window
        self.position_ema = _real("position_ema", position_ema, lambda x: 0.0 <= x < 1.0, "in [0, 1)")
        self.hump_bps = _real("hump_bps", hump_bps, lambda x: x >= 0.0, ">= 0 (0 disables the hump)")
        self.target_turnover = _real(
            "target_turnover", target_turnover, lambda x: x >= 0.0, ">= 0 (0 disables the cap)"
        )
        self.warmup, self.purge = int(warmup), int(purge)

    def build(self, inp: PortfolioInputs) -> StrategyResult:
        if inp.simulate is None:
            raise ValueError("turnover_control: inp.simulate is not set (the Simulator binds it)")
        sleeves: dict[str, Sleeve] = {}
        for role in self.ROLES:
            sc = self._scores(inp, role)
            act = sc.notna()
            r = inp.ret1d.where(act).fillna(0.0)
            decayed = decay_linear(sc, self.score_decay_window)
            for scheme in self.schemes:
                w_raw = scheme_weights(scheme, sc, q=self.q)
                w_dec = turnover_control(
                    scheme_weights(scheme, decayed, q=self.q),
                    r,
                    act,
                    position_ema=self.position_ema,
                    hump_bps=self.hump_bps,
                    target_turnover=self.target_turnover,
                )
                sleeves[f"{role}__{scheme}_RAW"] = Sleeve(w_raw, RAW_GROUP)
                sleeves[f"{role}__{scheme}_DECAY"] = Sleeve(w_dec, DECAY_GROUP)
        return StrategyResult(sleeves, self._brain_stats(sleeves, inp))

    def _scores(self, inp: PortfolioInputs, role: str) -> pd.DataFrame:
        """The role's scores on the base dates, a day with fewer than MIN_CROSS_SECTION of them masked to no score
        (the notebook's prep_mats drops such a date)."""
        sc = inp.scores[role]
        thin = sc.notna().sum(axis=1) < MIN_CROSS_SECTION
        if thin.any():
            log.info(
                "turnover_control: role %s scores fewer than %d names on %d of %d dates; no book on those dates",
                role, MIN_CROSS_SECTION, int(thin.sum()), len(thin),
            )  # fmt: skip
            sc = sc.mask(thin, np.nan)
        return sc

    @staticmethod
    def _brain_stats(sleeves: dict[str, Sleeve], inp: PortfolioInputs) -> dict[str, pd.DataFrame]:
        """The notebook's brain_stats of each sleeve on the simulator's gross PnL and traded series (day 0 charged
        its full trade, as the notebook's run_portfolio): {"brain_stats": one row per sleeve, "brain_stats_yearly":
        rows keyed by (sleeve, Year)}."""
        rows, yearly = {}, {}
        for name, sleeve in sleeves.items():
            bt = inp.simulate(sleeve.W, inp, inception_zero_trade=False)
            rows[name], yearly[name] = pf.brain_stats_hieu(sleeve.W, bt["gross"], bt["traded"])
        stats = pd.DataFrame.from_dict(rows, orient="index")
        stats.index.name = "sleeve"
        by_year = pd.concat(yearly, names=["sleeve", "Year"])
        return {"brain_stats": stats, "brain_stats_yearly": by_year}
