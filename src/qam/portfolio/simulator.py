"""Simulator: `qam portfolio`. Reads the model roles' predictions, builds the strategy, simulates every sleeve with
costs, computes the statistics and writes them.

`simulate` is the pure daily mark-to-market backtest every strategy and the executor share: v27's
`backtest_weights_daily` (backtest/simulator.py, SI:9-81; notes-p3 §5), ported op for op. Its quirks are kept for
parity: the drift floor is 1e-6 (the construction-side drifts use 0.25), `net` carries TC only, the financing spread
is hard-coded, and the inception flag zeroes the day-0 trade but still charges its impact. `bind_costs` binds an
experiment's costs into `PortfolioInputs.simulate`, the one a strategy calls.

`Simulator.run` is the command. Before its run starts it builds the strategy (its params and roles checked), resolves
and checks the roles' train runs (plan Q3), finds the warehouse (Q8) and checks it is the one the roles' tables were
built from, and checks that `walk_forward.warmup_days` leaves out-of-sample dates, so none of those errors leaves a
failed run.
Inside `runs/portfolio/<id>/` it reads the inputs (the loader the strategy's `INPUTS` names: `load_inputs` for v27's
panel, `load_inputs_pit` for the "v27 fixed" notebook's), binds the costs, builds the strategy's sleeves,
simulates each at the baseline cost and over the cost grid, evaluates them as v27's evaluate_and_export_tables does
(`performance.evaluate_sleeves`) and writes:

- `pnl.parquet`: one row per (sleeve, date), the 13 BT_SERIES at the baseline cost (plan Q11);
- `weights/<strategy>.parquet`: every sleeve's nonzero cells (sleeve, date, security_id, weight f64): long, sparse
  and exact, where v27 exported five books in f32 with |w| > 1e-6;
- `leaderboard.parquet`: the leaderboard rows unrounded, in v27's order (its sort of the rounded rows), with
  `oos_selected` on every row picked on the OOS period (plan Q2): the sleeves the strategy built on such a pick and
  the best individual, the IR_vs_BestInd reference; `leaderboard.csv`: the same rows rounded as v27 rounds them;
- `tables/<name>.parquet`: the tab08 tables (rounded as v27 writes them), `cost_grid_all_sleeves` (the grid over
  every sleeve, not only the top names), and every table the strategy returns in its extras;
- `extras.json`: the strategy's other extras (picks, lists) and the evaluation: its picks, its `origin`, and under
  `oos_selected` which sleeves, columns, tables and picks rest on a choice made on the OOS period (the strategy's own
  `oos_selected` extra is written there only, as `evaluation.oos_selected.sleeves`).
- `oos_tuned` (plan R2), only for a strategy whose extras hold it: the sleeves whose recipe constants were fixed
  after reading out-of-sample results (no pick during the run, but optimistic OOS statistics), with the reason, and
  the strategy's tables and columns built on such constants. A boolean `oos_tuned` column follows `oos_selected` in
  both leaderboard files, and `evaluation.oos_tuned` in extras.json holds {sleeves: {name: reason}, tables, columns}.

The leaderboard and tab08 files are v27's own only for a strategy with `V27_EVALUATION` (v27_suite, parity-tested).
For any other strategy they are qam's evaluation in v27's shape, with no v27 counterpart (cost_resilient's v27 tables
are its tab01-tab07 extras; a notebook strategy's tables are the notebook's): meta.json and extras.json record
`origin: qam` so a reader of the run can tell them apart.
- `plots/*.parquet`: the data of v27's PnL figures; the figures are not drawn (plan Q7: matplotlib stays
  uninstalled), which the run logs at INFO.

meta.json records the role run ids (`models`: the runs resolved once, before the run, and the ones whose predictions
are read), the roles' shared data period and table keys and the warehouse read for FF6, rf and sectors (`data`: its
path and identity), the library versions (`env`) and the evaluation's origin (`evaluation`).
"""
from __future__ import annotations

import dataclasses
import functools
import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import polars as pl

from qam.common.errors import ConfigError
from qam.common.runs import Run
from qam.common.types import Costs, PortfolioInputs, Sleeve, StrategyResult
from qam.common.versions import library_versions

if TYPE_CHECKING:
    from qam.portfolio.experiment import PortfolioExperiment
    from qam.portfolio.performance import Evaluation

ANN_DAYS = 252.0  # parity: v27 PortfolioBacktestConfig.ann_days (plan Q10)
DRIFT_FLOOR = 1e-6  # parity: SI:30, floor on 1 + gross in the overnight drift
FINANCING_SPREAD_ANN = 0.0050  # parity: SI:51, over rf on the long leg above 1 (ignores any YAML, plan Q9)
ADV_FALLBACK = 50e6  # parity: SI:54, ADV of a NaN cell
ADV_MIN = 1e6  # parity: SI:54
SIGMA_FALLBACK = 0.02  # parity: SI:55, sigma of a NaN cell
SIGMA_CLIP = (0.003, 0.25)  # parity: SI:55
PART_MAX = 1.0  # parity: SI:56, participation |dW|·book/ADV capped at one day's ADV
HHI_MIN = 1e-12  # parity: SI:63-65, eff_n is 0 below it
GROSS_EXP_MIN = 1e-12  # parity: SI:63

BT_SERIES = (
    "gross", "net", "net_allin", "traded", "tc", "borrow", "fin", "impact",
    "long_exp", "short_exp", "gross_exp", "net_exp", "eff_n",
)  # fmt: skip


def simulate(
    W: pd.DataFrame,
    inp: PortfolioInputs,
    *,
    cost_bps: float,
    book_size: float,
    borrow_ann: float,
    impact_eta: float,
    use_rf: bool = True,
    impact: bool = True,
    inception_zero_trade: bool = False,
) -> dict[str, pd.Series]:
    """Daily PnL of the weights W [T dates x N sec_ids] (held over day t) on `inp`: the 13 series of BT_SERIES,
    each a float64 Series on `inp.dates`.

    - `use_rf=False` drops only rf from financing (v27 without `rf_np`); the 0.005 spread is always charged.
    - `impact=False` is v27 without `adv20_np`/`sigma_np`: no impact (v27's MB grid and audits).
    - `inception_zero_trade=True` zeroes `traded[0]` (so TC) but still charges day-0 impact (v27 bug, kept).

    The bits depend on W's memory layout (notes-p3 §9.2): W is read with `.to_numpy(dtype=float64)` as v27 reads
    its candidate frames, so a strategy holding a numpy book must wrap it with `pd.DataFrame(..., copy=False)`.
    """
    if not W.index.equals(inp.dates):
        raise ValueError("simulate: W's index must be inp.dates")
    if not W.columns.equals(pd.Index(inp.sec_ids)):
        raise ValueError("simulate: W's columns must be inp.sec_ids")
    # The caller-side conversions of v27 (PA:26-29, CM:54-61), verbatim.
    return _backtest(
        W.to_numpy(dtype=np.float64),
        inp.ret1d.fillna(0.0).to_numpy(dtype=np.float64),
        inp.dates,
        cost_bps=cost_bps,
        adv20_np=inp.adv20.to_numpy(dtype=np.float64) if impact else None,
        sigma_np=inp.sigma_prev.to_numpy(dtype=np.float64) if impact else None,
        rf_np=inp.ff6["rf"].to_numpy(dtype=np.float64) if use_rf else None,
        book_size=book_size,
        short_borrow_ann=borrow_ann,
        impact_eta=impact_eta,
        inception_zero_trade=inception_zero_trade,
    )


def _backtest(
    W: np.ndarray,
    r_1d_np: np.ndarray,
    dates: pd.DatetimeIndex,
    *,
    cost_bps: float,
    adv20_np: np.ndarray | None,
    sigma_np: np.ndarray | None,
    rf_np: np.ndarray | None,
    book_size: float,
    short_borrow_ann: float,
    impact_eta: float,
    inception_zero_trade: bool,
) -> dict[str, pd.Series]:
    """backtest_weights_daily (SI:9-81) line for line; the op order is part of the bits."""
    W_c = np.nan_to_num(W.astype(np.float64), nan=0.0)
    R = np.nan_to_num(r_1d_np.astype(np.float64), nan=0.0)
    T, _ = W_c.shape

    gross = np.einsum("ti,ti->t", W_c, R)
    drifted = np.zeros_like(W_c)
    drifted[1:] = (W_c[:-1] * (1.0 + R[:-1])) / np.maximum(1.0 + gross[:-1, None], DRIFT_FLOOR)
    delta_w = np.abs(W_c - drifted)
    traded = delta_w.sum(axis=1)
    if inception_zero_trade:
        traded[0] = 0.0

    long_exp = np.maximum(W_c, 0.0).sum(axis=1)
    short_exp = np.maximum(-W_c, 0.0).sum(axis=1)
    gross_exp = long_exp + short_exp
    net_exp = long_exp - short_exp

    tc_linear = traded * (cost_bps / 1e4)
    net_linear = gross - tc_linear

    borrow = short_exp * (short_borrow_ann / ANN_DAYS)
    rf_arr = np.zeros(T, dtype=np.float64) if rf_np is None else np.nan_to_num(rf_np, nan=0.0)
    fin = np.maximum(long_exp - 1.0, 0.0) * (np.maximum(rf_arr, 0.0) + FINANCING_SPREAD_ANN / ANN_DAYS)
    if adv20_np is not None and sigma_np is not None:
        ADV = np.maximum(np.nan_to_num(adv20_np, nan=ADV_FALLBACK), ADV_MIN)
        SIG = np.clip(np.nan_to_num(sigma_np, nan=SIGMA_FALLBACK), *SIGMA_CLIP)
        part = np.minimum((delta_w * book_size) / ADV, PART_MAX)
        impact = (delta_w * impact_eta * SIG * np.sqrt(part)).sum(axis=1)
    else:
        impact = np.zeros(T, dtype=np.float64)

    net_allin = gross - tc_linear - borrow - fin - impact
    abs_w = np.abs(W_c)
    norm_abs = abs_w / np.maximum(gross_exp[:, None], GROSS_EXP_MIN)
    hhi = (norm_abs**2).sum(axis=1)
    with np.errstate(divide="ignore"):  # an empty book's 1/0 is computed, then discarded by the where
        eff_n = np.where(hhi > HHI_MIN, 1.0 / hhi, 0.0)

    values = (
        gross, net_linear, net_allin, traded, tc_linear, borrow, fin, impact,
        long_exp, short_exp, gross_exp, net_exp, eff_n,
    )  # fmt: skip
    return {name: pd.Series(v, index=dates) for name, v in zip(BT_SERIES, values, strict=True)}


def bind_costs(inp: PortfolioInputs, costs: Costs) -> PortfolioInputs:
    """`inp` with the experiment's costs set and `simulate` bound to them as keywords (a functools.partial: a keyword
    given at the call wins, which is how a frozen recipe charges v27's own costs)."""
    return dataclasses.replace(inp, costs=costs, simulate=functools.partial(simulate, **dataclasses.asdict(costs)))


# --- the executor ---

log = logging.getLogger(__name__)

PNL_FILE = "pnl.parquet"
LEADERBOARD_FILE = "leaderboard.parquet"
LEADERBOARD_CSV = "leaderboard.csv"
EXTRAS_FILE = "extras.json"
COST_GRID_TABLE = "cost_grid_all_sleeves"
OOS_SELECTED = "oos_selected"
OOS_TUNED = "oos_tuned"
_OOS_TUNED_KEYS = ("sleeves", "tables", "columns")


class _Schema:
    """`Simulator.Config`, the portfolio experiment schema, imported on first use: the schema, the strategies, the
    inputs and the statistics all import `simulate` or its constants from this module, so importing them at the top
    would be circular. The executor imports them the same way, in `run`."""

    def __get__(self, obj: object, owner: type) -> type[PortfolioExperiment]:
        from qam.portfolio.experiment import PortfolioExperiment

        return PortfolioExperiment


class Simulator:
    Config = _Schema()

    def __init__(self, exp: PortfolioExperiment, resolved: dict, name: str):
        self.exp, self.resolved, self.name = exp, resolved, name

    def run(self) -> Path:
        """`qam portfolio`: the strategy's sleeves, their PnL and statistics in a new run dir; returns its path."""
        from qam.portfolio import inputs
        from qam.portfolio import performance as pf
        from qam.portfolio.inputs import check_warehouse, check_warmup, resolve_roles

        exp = self.exp
        strategy = exp.load_strategy()
        # Looked up on the module now, by name: the strategy's panel (and a test may wrap a loader).
        loader_names = inputs.INPUT_LOADERS.get(strategy.INPUTS)
        if loader_names is None:
            raise ConfigError(
                f"strategy {exp.strategy.name}: INPUTS {strategy.INPUTS!r} names no inputs loader; choose one of "
                f"{sorted(inputs.INPUT_LOADERS)}"
            )
        load, date_count = (getattr(inputs, n) for n in loader_names)
        roles = resolve_roles(exp.role_models(), strategy.BASE_ROLE, strategy.ROLES, role_targets=strategy.ROLE_TARGETS)
        warehouse = check_warehouse(roles.tables)
        # The dates the loader will give, counted the same way: a warmup that leaves no OOS row fails here, not on an
        # empty OOS slice after the whole build.
        base = strategy.BASE_ROLE
        check_warmup(exp.walk_forward.warmup_days, date_count(roles.runs[base], base))
        run_ids = {role: path.name for role, path in roles.runs.items()}
        origin = _origin(strategy)
        with Run.start("portfolio", self.name, self.resolved, inputs=list(run_ids.values())) as run:
            run.set_meta(
                models=run_ids,
                data={"period": roles.period, "tables": roles.tables, "warehouse": warehouse},
                env=library_versions(),
                evaluation=origin,
            )
            # The runs resolved above, by id: a newer train run finishing meanwhile must not change what is read.
            pinned = {role: {"run_id": run_id} for role, run_id in run_ids.items()}
            inp = load(pinned, strategy.BASE_ROLE, strategy.ROLES, role_targets=strategy.ROLE_TARGETS)
            if inp.role_runs != run_ids:
                raise RuntimeError(f"the inputs read runs {inp.role_runs}, meta.json names {run_ids}")
            c = exp.costs
            costs = Costs(c.baseline_bps, book_size=c.book_size, borrow_ann=c.borrow_ann, impact_eta=c.impact_eta)
            inp = bind_costs(inp, costs)
            log.info("building strategy %s on %d days x %d stocks", exp.strategy.name, len(inp.dates), len(inp.sec_ids))
            result = strategy.build(inp)
            log.info("%s built %d sleeves; simulating and evaluating them", exp.strategy.name, len(result.sleeves))
            # The strategy's own backtests are not trusted for the outputs: every W is simulated again here, at the
            # experiment's costs (deterministic, so equal wherever the strategy charged the same costs).
            bts = {name: inp.simulate(s.W, inp) for name, s in result.sleeves.items()}
            ev = pf.evaluate_sleeves(
                result.sleeves,
                bts,
                inp,
                candidate_groups=tuple(strategy.CANDIDATE_GROUPS),
                reference=strategy.EVAL_REFERENCE,
                grid_bps=c.grid_bps,
                warmup=exp.walk_forward.warmup_days,
                cost_bps=c.baseline_bps,
                v27_labels=strategy.V27_EVALUATION,
            )
            self._write(run.path, inp, result, bts, ev, origin, v27_labels=strategy.V27_EVALUATION)
        return run.path

    def _write(
        self,
        out: Path,
        inp: PortfolioInputs,
        result: StrategyResult,
        bts: Mapping[str, Mapping[str, pd.Series]],
        ev: Evaluation,
        origin: dict[str, str],
        *,
        v27_labels: bool,
    ) -> None:
        from qam.portfolio import performance as pf

        exp = self.exp
        warmup = exp.walk_forward.warmup_days
        names = list(result.sleeves)
        oos = set(result.extras.get(OOS_SELECTED, ()))
        if unknown := sorted(oos - set(names)):
            raise ValueError(f"strategy {exp.strategy.name}: oos_selected names unknown sleeves {unknown}")
        _write_pnl(out / PNL_FILE, inp, bts)
        _write_weights(out / "weights" / f"{exp.strategy.name}.parquet", inp, result.sleeves)

        tables = dict(ev.tables)
        tables[COST_GRID_TABLE] = pd.DataFrame(
            [
                pf.cost_grid_row(n, s, inp, exp.costs.grid_bps, warmup, v27_labels=v27_labels)
                for n, s in result.sleeves.items()
            ]
        )
        other: dict[str, Any] = {}
        for key, value in result.extras.items():
            if key in (OOS_SELECTED, OOS_TUNED):
                continue  # one shape each: written under `evaluation` only
            if isinstance(value, (pd.DataFrame, pd.Series)):
                if key in tables:
                    raise ValueError(f"strategy {exp.strategy.name}: extras table {key!r} clashes with the executor's")
                tables[key] = value.to_frame() if isinstance(value, pd.Series) else value
            else:
                other[key] = value
        # Plan R2: absent for a strategy that flags none, whose leaderboard keeps v27's columns.
        tuned = result.extras.get(OOS_TUNED)
        tuned_block = None if tuned is None else oos_tuned_block(tuned, names, tables)

        # Plan Q2: every row picked on the OOS period, the best individual (the IR_vs_BestInd reference) included.
        flagged = oos | {ev.best_individual}
        lb = ev.leaderboard.copy()
        rounded = ev.tables[pf.TAB_LEADERBOARD].copy()
        for frame in (lb, rounded):
            frame[OOS_SELECTED] = frame["Strategy"].isin(flagged)
            if tuned_block is not None:
                frame[OOS_TUNED] = frame["Strategy"].isin(tuned_block["sleeves"])
        lb.to_parquet(out / LEADERBOARD_FILE, index=False)
        rounded.to_csv(out / LEADERBOARD_CSV, index=False)

        (out / "tables").mkdir()
        for key, frame in tables.items():
            frame.to_parquet(out / "tables" / f"{key}.parquet", index=not isinstance(frame.index, pd.RangeIndex))
        other["evaluation"] = {
            **origin,
            "best_individual": ev.best_individual,
            "reference": ev.reference,
            "top_names": ev.top_names,
            "best_overall": ev.best_overall,
            "best_by_group": ev.best_by_group,
            # What rests on a choice made on the OOS period (plan Q2): the strategy's OOS-picked sleeves, and the best
            # individual with the leaderboard columns measured against it, the tables whose rows start with it and
            # the picks read off the OOS leaderboard.
            OOS_SELECTED: {
                "sleeves": [n for n in names if n in oos],
                "best_individual": ev.best_individual,
                "columns": list(pf.OOS_RELATIVE_COLUMNS),
                "tables": [t for t in pf.TOP_NAME_TABLES if t in ev.tables],
                "picks": ["best_individual", "top_names", "best_overall", "best_by_group"],
            },
        }
        if tuned_block is not None:
            other["evaluation"][OOS_TUNED] = tuned_block
        (out / EXTRAS_FILE).write_text(json.dumps(_jsonable(other), indent=2, allow_nan=False) + "\n")

        _write_plot_data(out / "plots", inp, bts, warmup)
        log.info("plots/: figures are not drawn (matplotlib is not installed, plan Q7); the data is in plots/*.parquet")
        best = ev.leaderboard.iloc[0]
        log.info(
            "%d sleeves; leaderboard top: %s (Net2 Sharpe %.3f)", len(names), best["Strategy"], best["Net2_Sharpe"]
        )


def oos_tuned_block(tuned: Any, sleeves: list[str], tables: Mapping[str, pd.DataFrame]) -> dict[str, Any]:
    """`evaluation.oos_tuned` from a strategy's `extras["oos_tuned"]` = {"sleeves": {sleeve: reason}, "tables":
    [names], "columns": [names]} (tables and columns optional), checked: the sleeves are the strategy's, each with a
    reason; the tables are among the run's tables; each column is a column of one of them. ValueError otherwise."""
    if not isinstance(tuned, Mapping) or not set(tuned) <= set(_OOS_TUNED_KEYS) or "sleeves" not in tuned:
        raise ValueError(f"extras['oos_tuned'] must be a mapping with keys {list(_OOS_TUNED_KEYS)} (sleeves required)")
    reasons = dict(tuned["sleeves"])
    if unknown := sorted(set(reasons) - set(sleeves)):
        raise ValueError(f"oos_tuned names unknown sleeves {unknown}")
    if blank := sorted(n for n, why in reasons.items() if not (isinstance(why, str) and why.strip())):
        raise ValueError(f"oos_tuned sleeves {blank} carry no reason")
    tuned_tables, columns = list(tuned.get("tables", ())), list(tuned.get("columns", ()))
    if unknown := sorted(set(tuned_tables) - set(tables)):
        raise ValueError(f"oos_tuned names tables {unknown} the run does not write")
    have = {c for t in tuned_tables for c in tables[t].columns}
    if unknown := sorted(set(columns) - have):
        raise ValueError(f"oos_tuned names columns {unknown} that none of its tables {tuned_tables} has")
    return {"sleeves": {n: reasons[n] for n in sleeves if n in reasons}, "tables": tuned_tables, "columns": columns}


def _origin(strategy: Any) -> dict[str, str]:
    """Whose evaluation the leaderboard and tab08 files are (Strategy.V27_EVALUATION), and whose tables a strategy's
    own extras are (Strategy.INPUTS)."""
    if strategy.V27_EVALUATION:
        note = "v27's run_portfolio_suite leaderboard and tab08 tables, parity-tested"
        return {"origin": "v27", "origin_note": note}
    if strategy.INPUTS == "pit_nb298":
        note = (
            "the leaderboard and tab08 files are qam's evaluation in v27's shape, with no counterpart in the \"v27 "
            "fixed\" notebook (298035e) for this strategy; the notebook's tables of the strategy are its own extras "
            "under tables/"
        )
        return {"origin": "qam", "origin_note": note}
    return {
        "origin": "qam",
        "origin_note": (
            "the leaderboard and tab08 files are qam's evaluation in v27's shape, with no v27 counterpart for this "
            "strategy; any v27 tables of the strategy are its own extras under tables/"
        ),
    }


def _dates(inp: PortfolioInputs) -> np.ndarray:
    return inp.dates.to_numpy().astype("datetime64[D]")


def _write_pnl(path: Path, inp: PortfolioInputs, bts: Mapping[str, Mapping[str, pd.Series]]) -> None:
    names, T = list(bts), len(inp.dates)
    cols: dict[str, Any] = {
        "sleeve": np.repeat(np.asarray(names, dtype=object), T),
        "date": np.tile(_dates(inp), len(names)),
    }
    for series in BT_SERIES:
        cols[series] = np.concatenate([bts[n][series].to_numpy(dtype=np.float64) for n in names])
    pl.DataFrame(cols, schema_overrides={"sleeve": pl.String, "date": pl.Date}).write_parquet(path)


def _write_weights(path: Path, inp: PortfolioInputs, sleeves: Mapping[str, Sleeve]) -> None:
    """Every nonzero cell of every sleeve (NaN cells included: they are not zero), row-major by date then id."""
    dates, ids = _dates(inp), np.asarray(inp.sec_ids, dtype=np.int64)
    parts = []
    for name, s in sleeves.items():
        W = s.W.to_numpy(dtype=np.float64)
        r, c = np.nonzero(W != 0.0)
        parts.append(
            pl.DataFrame(
                {"sleeve": [name] * len(r), "date": dates[r], "security_id": ids[c], "weight": W[r, c]},
                schema={"sleeve": pl.String, "date": pl.Date, "security_id": pl.Int64, "weight": pl.Float64},
            )
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.concat(parts).write_parquet(path)


def _write_plot_data(
    folder: Path, inp: PortfolioInputs, bts: Mapping[str, Mapping[str, pd.Series]], warmup: int
) -> None:
    """The curves of v27's PnL figures: each sleeve's and the benchmark's compounded net return from row `warmup`
    on (a day's loss floored at -95 %, as the leaderboard compounds), and its drawdown from the running peak."""
    from qam.portfolio.performance import BENCH_NAME

    folder.mkdir()
    curves = {**{n: bt["net"] for n, bt in bts.items()}, BENCH_NAME: inp.ew_mkt_1d}
    names, oos = list(curves), _dates(inp)[warmup:]
    navs = [(1.0 + curves[n].iloc[warmup:].clip(lower=-0.95)).cumprod().to_numpy(dtype=np.float64) for n in names]
    pl.DataFrame(
        {
            "sleeve": np.repeat(np.asarray(names, dtype=object), len(oos)),
            "date": np.tile(oos, len(names)),
            "nav": np.concatenate(navs),
            "drawdown": np.concatenate([nav / np.maximum.accumulate(np.maximum(nav, 1.0)) - 1.0 for nav in navs]),
        },
        schema_overrides={"sleeve": pl.String, "date": pl.Date},
    ).write_parquet(folder / "nav.parquet")


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, pd.Index, np.ndarray)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value
