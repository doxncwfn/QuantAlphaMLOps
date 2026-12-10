"""Data passed between modules. Shapes: D dates, N securities, F features, K slots, B batch dates.

Stubs in P0; P1-P3 fill in the fields their stages need.

Containers only, no logic: this file is not hashed into the table keys (data_processing/processor.py), so
anything that decides a table's bytes belongs in a hashed module.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from torch import Tensor


@dataclass(frozen=True)
class Prices:
    calendar: np.ndarray  # [D] datetime64[D]
    ids: np.ndarray  # [N] int64 security_id, sorted
    fields: dict[str, np.ndarray]  # name -> [D, N] float32: open, high, low, close, volume, adj_close, ret_total


@dataclass(frozen=True)
class Universe:
    """Top-k by dollar volume, refreshed every few rows. Row indices are rows of the full price panel."""

    ids: np.ndarray  # [N] int64 security_id, sorted: every id selected at any refresh (includes future members)
    slots: np.ndarray  # [D, K] int32 index into ids, -1 = padding (and every row outside the period)
    refresh_row: np.ndarray  # [R] int64 panel row of each refresh
    until_row: np.ndarray  # [R] int64 exclusive end row: the next refresh, or last_idx + 1
    refresh_sid: np.ndarray  # [R, K] int64 security_id per slot in rank order, -1 = padding
    membership: np.ndarray  # [D, N] bool, True where the id holds a slot on that row
    # universe.burn_in_rows: the refreshes before first_idx whose holdings carry into the first main refresh; they
    # never give ids, slots or membership. [Rb] and [Rb, K]; empty (Rb = 0) without burn-in, as v27.
    burn_refresh_row: np.ndarray  # [Rb] int64 panel row of each burn-in refresh
    burn_refresh_sid: np.ndarray  # [Rb, K] int64 security_id per slot in rank order, -1 = padding


@dataclass(frozen=True)
class PanelContext:
    """What a feature set may read beyond its own columns: the whole price panel and its point-in-time membership."""

    prices: Prices  # every panel id, not only the universe's
    membership: np.ndarray  # [D, N_all] bool over prices.ids: universe.panel_membership (burn-in included)


@dataclass(frozen=True)
class RawFeatures:
    """Stock features before normalization, on the full price panel (warmup rows included)."""

    names: tuple[str, ...]  # [F]
    values: np.ndarray  # [D, N, F] float32, inf -> NaN; D = panel rows, N = the ids the set was built on
    # [D] float32: the point-in-time market return a set computed from the panel (v27_f34_pit); None otherwise
    r_mkt: np.ndarray | None = None


@dataclass(frozen=True)
class ModelInputs:
    """Sizes a model is built from, read from the data at run time (v27 infers them the same way, T25)."""

    n_features: int  # F
    market_dims: int  # M
    lookback: int  # L


@dataclass
class Batch:
    """B decision dates of K stock slots, as a model consumes them. Labels travel separately (``Labels``)."""

    x: Tensor  # [B, K, L, F] float32, window of panel rows [t-L, t); padding and masked slots are 0
    # [B, M] float32: market row t itself, not a window. The market series are already lagged one row, and v27
    # feeds M[t]; the window's last row would be t-1 (notes-p2 M1).
    market: Tensor
    mask: Tensor  # [B, K] bool, True = real slot with few enough missing rows in its window
    rows: Tensor  # [B] int64 panel row t of each date
    cols: Tensor  # [B, K] int64 index into the tables' ids per slot (after subsampling), -1 = padding
    sectors: Tensor | None = None  # [B, K] int64 PIT sector index, -1 = unknown/padding


# name -> (y [B, K] float32, NaN filled with 0; valid [B, K] bool). The DataLoader builds "train" (training.target),
# "eval" (evaluation.target) and "raw_1d" (the predictions' label) for each Batch.
Labels = Mapping[str, tuple[Tensor, Tensor]]


# Predictions have no container here: qam.model.predictor.PREDICTIONS_SCHEMA is their one definition.


@dataclass(frozen=True)
class Costs:
    """The experiment's costs as `simulate` keywords (qam.portfolio.simulator): what `bind_costs` binds into
    `PortfolioInputs.simulate`, and what a recipe reads directly (G5's and the ADMMs' ADV limits read the book size)."""

    cost_bps: float  # the baseline cost, bps of traded notional
    book_size: float  # dollars, for the impact participation and the ADV limits
    borrow_ann: float  # annual short borrow rate
    impact_eta: float  # square-root impact coefficient


@dataclass(frozen=True)
class PortfolioInputs:
    """The aligned daily panel every strategy reads: v27's V7DataBundle (data/bundle.py), built by
    `qam.portfolio.inputs.load_inputs` from the train runs of each model role, the P1 tables and the warehouse.
    A strategy with `INPUTS = "pit_nb298"` reads the "v27 fixed" notebook's panel instead (`load_inputs_pit`): dates
    datetime64[s], NaN labels kept, sigma median-filled, ADV through f32, and `sectors_pit` set; the field notes
    below are v27's, `load_inputs_pit` lists its own rules.

    Every panel is a pandas DataFrame [T dates x N sec_ids] float64 with index `dates` and columns `sec_ids`, built
    with v27's constructors (their memory layout is part of the bits downstream). Dates, ids, folds and returns come
    from the base role's predictions; NaN where that role has no row (strategies treat it as a 0 return).
    """

    dates: pd.DatetimeIndex  # [T] the base role's dates with >= MIN_CROSS_SECTION usable rows
    sec_ids: np.ndarray  # [N] int64 sorted: every id of the base role's usable rows, on any date
    folds: pd.Series  # [T] str, the base role's fold of each date
    ret1d: pd.DataFrame  # the base role's `label` (raw_1d[t], the return realized on day t)
    scores: dict[str, pd.DataFrame]  # role -> its `score`; rows off (dates x sec_ids) dropped
    sigma_prev: pd.DataFrame  # max(vol_20, vol_60, 0.005) at calendar row t-1, NaN-propagating
    beta_prev: pd.DataFrame  # beta_60 at calendar row t-1
    mom252: pd.DataFrame  # mom_252_20 at calendar row t-1
    adv20: pd.DataFrame  # expm1(clip(log_dollar_volume_20, 0, 28)) at row t-1, at least 1e6
    ret5d_fwd: pd.DataFrame  # prod(1 + raw_1d[t .. t+4]) - 1; NaN unless all five are finite
    ew_mkt_1d: pd.Series  # [T] mean of ret1d over its non-NaN cells, 0 where none
    factors_3f: pd.DataFrame  # [T, 3] MKT, VOL, MOM
    ff6: pd.DataFrame  # [T, 7] mktrf, smb, hml, rmw, cma, umd, rf from the warehouse, forward-filled, else 0
    # Not point-in-time on PIT inputs either: load_inputs_pit fills it with the last date's labels only (sectors_pit).
    sectors: np.ndarray  # [N] object: 12-sector name per id (latest SIC), Other_Services when unknown
    role_runs: dict[str, str]  # role -> the train run id its predictions came from
    period: Mapping[str, str] | None = None  # the roles' shared data period {start, end} (model.json), ISO dates
    tables: Mapping[str, str] | None = None  # the roles' shared table keys {features, targets}
    # [T, N] int8 sector codes in force on each date (indexes into inputs.SECTOR12_NAMES), set by load_inputs_pit
    # only; None for v27's inputs, whose `sectors` are each id's latest row.
    sectors_pit: np.ndarray | None = None
    # The experiment's costs, and the Simulator's pure simulate(W, inp, **kw) with them bound as keywords so strategies
    # can allocate on PnL. Both None until simulator.bind_costs sets them together; a keyword given at the call
    # overrides the bound one (a functools.partial), which is how a frozen recipe charges v27's own costs (plan Q9).
    costs: Costs | None = None
    simulate: Callable[..., dict[str, pd.Series]] | None = None

    def __post_init__(self) -> None:
        # A recipe reads its costs from `costs` (recipes.bound_cost), never from the callable: one without the other
        # would charge costs nobody can read back.
        if self.simulate is not None and self.costs is None:
            raise ValueError(
                "PortfolioInputs: simulate is set without costs; bind them together with "
                "qam.portfolio.simulator.bind_costs(inp, costs)"
            )


@dataclass(frozen=True)
class Sleeve:
    """One strategy output: daily weights, the group it is reported under, and its allocation schedule if any."""

    W: pd.DataFrame  # [T dates x N sec_ids] float64, the weights held over day t
    group: str
    schedule: pd.DataFrame | None = None


@dataclass(frozen=True)
class StrategyResult:
    """What `Strategy.build` returns: the sleeves, in the order they are reported (the leaderboard's), and the
    strategy's own outputs that are not sleeves (tables as DataFrames, picks as names or lists), keyed by the names
    the strategy's reference implementation gives them (v27's file names for v27_suite, e.g.
    `tab05_methodB_score_vs_construction_decomposition`)."""

    sleeves: dict[str, Sleeve]
    extras: dict[str, Any] = field(default_factory=dict)
