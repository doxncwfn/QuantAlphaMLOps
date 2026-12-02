"""v27pit_cost_resilient (the "v27 fixed" notebook's cells 14-18, oracles/nb_v27_fixed_298035e; notes-p5 §6) against
the notebook's own portfolio stage (tests/oracle/nb298.py, nb_portfolio), bit for bit:

- every book and schedule of cell 16 (the 24 bases, the baselines, the cost-resilient pool, the P3C ensembles; the
  package-B builders of pit_recipes, which Task 10 reuses), `R2_24_df`, `R5_cr` and the `BTS2` / `BTS5` backtests;
- the sleeves the strategy reports (the 24 bases and the 13 `final_portfolios`) and their schedules;
- the three tables, rounded and unrounded, and cell 18's data (`cost_decay`, `nav5`) against the recording stub;
- the look-ahead check over every book (plan R3, notes-p5 §8.4): returns, and scores with returns, changed from t0;
- the frozen costs (notes-p5 §9.2), the shipped experiment, the class constants and the `oos_tuned` flags (plan R2),
  through a real `qam portfolio` run.

qam reads the notebook's crafted predictions from fabricated v27pit train runs (`qam_nb_role_runs`, as Tasks 7-8).
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from qam import cli
from qam.common.config import PACKAGE_ROOT, load_experiment
from qam.common.errors import ConfigError
from qam.common.types import Costs, PortfolioInputs, Sleeve, StrategyResult
from qam.portfolio import performance as pf
from qam.portfolio.experiment import PortfolioExperiment
from qam.portfolio.inputs import load_inputs_pit
from qam.portfolio.simulator import bind_costs
from qam.portfolio.strategies import cost_resilient as cr
from qam.portfolio.strategies import pit_recipes as pr
from qam.portfolio.strategies.base import KNOWN_ROLE_TARGETS, Strategy
from qam.portfolio.strategies.v27pit_cost_resilient import V27pitCostResilient
from tests.oracle.nb298 import NB_ROLES, load_npz
from tests.oracle.nb298_driver import read_frame
from tests.oracle.parity import assert_bitexact
from tests.qam_model_env import set_env
from tests.test_strategy_v27_suite import changed_names, past_changes, perturbed_inputs

NAME = "v27pit_cost_resilient"
SHIPPED = PACKAGE_ROOT / "portfolio" / "experiments"
SETUPS = ["nb_pf_crafted", pytest.param("nb_pf_long", marks=pytest.mark.slow)]
WARMUP, PURGE = 252, 6  # the notebook's WARMUP_DAYS / PURGE_DAYS (NB:165-166), the shipped walk_forward
BT_COLUMNS = ("gross", "net", "net_allin", "traded", "gross_exp")  # backtest_weights_daily_full's series
STRATEGIES_8 = (
    "rank_RAW", "top10_RAW", "top10_InvVol", "top10_Buf10_20", "top10_InvVol_Buf", "top10_BetaNeu_InvVol_Buf",
    "top10_HOLD5", "top10_InvVol_HOLD5",
)  # fmt: skip
BASE_NAMES = [f"{r}__{s}" for r in NB_ROLES for s in STRATEGIES_8]
# NB:2152-2166, in the notebook's order
FINAL = {
    "P3C_ENS_Cross_Hier_DualParadigm": "CostRes_Ensemble",
    "P3C_ENS_Cross_ERC_ADMM_F4": "CostRes_Ensemble",
    "P3C_ENS_ReturnOriented_150x": "CostRes_Ensemble",
    "P3C_ENS_UltraLowTurn_Sub10": "CostRes_Ensemble",
    "P3A_Abl_NoDeadzone_dz0_L1_4bp": "ADMM_L1_QP",
    "P3A_ADMM_Kal3_L1_4bp": "ADMM_L1_QP",
    "P3A_ADMM_All3Sm_L1_3bp": "ADMM_L1_QP",
    "P3A_SLV_r5_L1_5bp": "ADMM_L1_QP",
    "P3B_F4_G5_Sm_NTB8bp": "MethodG_NTB",
    "v27_G_HierBest_G5": "v27_Baseline",
    "v27_G_ScoreBest_G1": "v27_Baseline",
    "v27_risk_t5_BetaNeu_Buf": "v27_Baseline",
    "v27_A1_EW_All24": "v27_Baseline",
}
# Plan R2 (notes-p5 §6.5): every reported sleeve but the 24 bases and A1.
OOS_TUNED = set(FINAL) - {"v27_A1_EW_All24"}

# The books of each builder, by the notebook's variable names (the dump's books.npz keys, notes-p5 §8.4).
BASELINE_BOOKS = ("W_ew24", "W_f4", "W_g5_base", "W_b5", "W_g1_score")
BASELINE_FRAMES = ("R2_24_df", "sch_1d", "sch_5d", "grp_f4", "sch_f4_l1", "sch_f4", "rk3")
POOL_BOOKS = (
    "W_admm_kal3", "W_admm_all3", "W_admm_r5", "W_admm_ew3", "W_admm_r5r1", "W_admm_dz0", "W_f4_ntb8", "W_f4_proj15",
)  # fmt: skip
POOL_SIGNALS = ("z_raw", "z_r1", "z_r5", "z_ew3", "z_all3_ema3", "z_all3_kal", "z_r5r1_ema3")
POOL_ARRAYS = ("pr_f4", "v20", "v63", "sc_vt", "sc_sm")
P3C_BOOKS = ("W_cross_erc", "W_hier_dp", "W_sub10", "W_ret150")
P3C_FRAMES = ("s_admm", "s_f4", "grp_dp", "s_l1", "s_hier")
TABLES = {
    "full_24_sleeves_oos": "df_24",
    "cost_resilient_full_metrics_oos": "df_ens",
    "ledoit_wolf_significance_oos": "df_sig",
}  # the notebook's CSV stem -> its frame
COST_DECAY = (
    "P3C_ENS_Cross_Hier_DualParadigm", "P3C_ENS_UltraLowTurn_Sub10", "P3A_ADMM_Kal3_L1_4bp", "v27_G_HierBest_G5",
    "v27_risk_t5_BetaNeu_Buf",
)  # fmt: skip
NAV5 = (
    "P3C_ENS_Cross_Hier_DualParadigm", "P3C_ENS_ReturnOriented_150x", "P3C_ENS_UltraLowTurn_Sub10",
    "v27_G_HierBest_G5", "v27_risk_t5_BetaNeu_Buf",
)  # fmt: skip


def _inputs(rr, mp) -> PortfolioInputs:
    rr.env(mp)
    inp = load_inputs_pit({r: rr.experiments[r] for r in NB_ROLES}, "raw_t1", NB_ROLES, role_targets=KNOWN_ROLE_TARGETS)
    return bind_costs(inp, Costs(2.0, book_size=20_000_000.0, borrow_ann=0.005, impact_eta=0.10))


def _strategy() -> V27pitCostResilient:
    return Strategy.load(NAME, {}, warmup=WARMUP, purge=PURGE)


@pytest.fixture(scope="module")
def built(qam_nb_role_runs):
    """built(setup_id) -> (inp, run, StrategyResult), each built once per module."""
    cache: dict = {}

    def get(setup_id: str):
        if setup_id not in cache:
            with pytest.MonkeyPatch.context() as mp:
                inp = _inputs(qam_nb_role_runs(setup_id), mp)
            strategy = _strategy()
            run = strategy.run(inp)
            cache[setup_id] = (inp, run, strategy.result(run, inp))
        return cache[setup_id]

    return get


class Dump:
    """One nb_portfolio dump (tests/oracle/nb298_driver.py docstring)."""

    def __init__(self, nb) -> None:
        self.out = nb.portfolio
        self.books = load_npz(self.out / "books.npz")
        self.arrays = load_npz(self.out / "arrays.npz")
        self.maps = json.loads((self.out / "books.json").read_text())

    def frame(self, name: str) -> pd.DataFrame | pd.Series:
        return read_frame(self.out / "frames", name)

    def book(self, group: str, name: str) -> np.ndarray:
        return self.books[self.maps[group][name]["book"]]

    def table(self, kind: str, name: str) -> pd.DataFrame:
        return pd.read_parquet(self.out / kind / f"{name}.parquet")


@pytest.fixture(scope="module")
def dump(request):
    cache: dict = {}

    def get(setup_id: str) -> Dump:
        if setup_id not in cache:
            cache[setup_id] = Dump(request.getfixturevalue(setup_id))
        return cache[setup_id]

    return get


def _frame_eq(ours: pd.DataFrame | pd.Series, theirs: pd.DataFrame | pd.Series, name: str) -> None:
    if isinstance(theirs, pd.Series):
        pd.testing.assert_series_equal(ours, theirs, check_exact=True, obj=name)
    else:
        pd.testing.assert_frame_equal(ours, theirs, check_exact=True, obj=name)


def _layout(a: np.ndarray) -> tuple[bool, bool]:
    return a.flags.c_contiguous, a.flags.f_contiguous


def _book_eq(ours: np.ndarray, theirs: np.ndarray, name: str) -> None:
    """Bits and memory layout: the layout of a book decides the bits of what is computed from it (Method G's einsum
    on F4: notes-p3 §9.2), and npz keeps the notebook's (np.save records Fortran order)."""
    assert_bitexact(ours, theirs, name)
    assert _layout(ours) == _layout(theirs), f"{name}: layout {_layout(ours)} != notebook {_layout(theirs)}"


def _series_eq(ours: pd.Series, theirs: pd.Series, name: str) -> None:
    pd.testing.assert_index_equal(ours.index, theirs.index, exact=True, obj=name)
    assert_bitexact(ours.to_numpy(), theirs.to_numpy(), name)


# --- books, schedules and return panels -----------------------------------------------------------------------------


@pytest.mark.parametrize("setup_id", SETUPS)
def test_books_and_schedules_vs_notebook(built, dump, setup_id):
    """Every book of cell 16 (notes-p5 §8.4's package-B books), every schedule and signal, R2_24 and R5_cr."""
    inp, run, _ = built(setup_id)
    nb = dump(setup_id)
    compared = []

    assert list(run.base.W_24) == BASE_NAMES
    for cid, W in run.base.W_24.items():
        _book_eq(W, nb.books[f"W_24__{cid}"], f"W_24[{cid}]")
        compared.append(cid)
    for name in BASELINE_BOOKS:
        _book_eq(getattr(run.base, name), nb.books[name], name)
        compared.append(name)
    for name in BASELINE_FRAMES:
        _frame_eq(getattr(run.base, name), nb.frame(name), name)

    for name in POOL_SIGNALS:
        _frame_eq(run.pool.signals[name], nb.frame(name), name)
    for name in POOL_BOOKS:
        _book_eq(getattr(run.pool, name), nb.books[name], name)
        compared.append(name)
    for name in POOL_ARRAYS:
        _book_eq(getattr(run.pool, name), nb.arrays[name], name)
    assert list(run.pool.cr_pool) == list(nb.maps["cr_pool"])
    for name, W in run.pool.cr_pool.items():
        _book_eq(W, nb.book("cr_pool", name), f"cr_pool[{name}]")
    _frame_eq(run.pool.R5_cr, nb.frame("R5_cr"), "R5_cr")

    for name in P3C_BOOKS:
        _book_eq(getattr(run.p3c, name), nb.books[name], name)
        compared.append(name)
    for name in P3C_FRAMES:
        _frame_eq(getattr(run.p3c, name), nb.frame(name), name)

    assert list(run.final) == list(nb.maps["final_portfolios"]) == list(FINAL)
    for name, (group, W) in run.final.items():
        assert group == nb.maps["final_portfolios"][name]["group"] == FINAL[name], name
        _book_eq(W, nb.book("final_portfolios", name), f"final_portfolios[{name}]")
    # notes-p5 §8.4: the 24 bases, A1, F4, G5, B5, G1, six ADMMs, NTB8, Proj15 and four P3C (cell 16's 41 books).
    assert len(compared) == 41 == len(set(compared))
    assert inp.dates.dtype == "datetime64[s]"


@pytest.mark.parametrize("setup_id", SETUPS)
def test_thin_days_hold_the_drift(built, dump, setup_id):
    """Not vacuous on the crafted setup: risk_t5 scores fewer than 20 names on some rows, where the ADMM on z_r5 holds
    the drifted book (pit_recipes' thin-day rule) and still equals the notebook (test above)."""
    inp, run, _ = built(setup_id)
    thin = np.isfinite(run.pool.signals["z_r5"].to_numpy()).sum(axis=1) < pr.ADMM_MIN_NAMES
    if setup_id == "nb_pf_crafted":
        assert thin.any()
    W = run.pool.W_admm_r5
    for t in np.nonzero(thin)[0]:
        if t == 0:
            continue
        drift = W[t - 1] * (1.0 + run.arrays.r1_np[t - 1])
        drift /= max(1.0 + float(np.dot(W[t - 1], run.arrays.r1_np[t - 1])), pr.DRIFT_FLOOR)
        assert_bitexact(W[t], drift, f"W_admm_r5[{t}]")


@pytest.mark.parametrize("setup_id", SETUPS)
def test_sleeves(built, dump, setup_id):
    """The reported sleeves: the 24 bases (Base_24) then final_portfolios in the notebook's order; W over
    (dates x sec_ids); the ensembles carry their allocation schedules."""
    inp, run, res = built(setup_id)
    nb = dump(setup_id)
    assert list(res.sleeves) == BASE_NAMES + list(FINAL)
    for name, sleeve in res.sleeves.items():
        assert isinstance(sleeve, Sleeve)
        assert sleeve.group == FINAL.get(name, "Base_24"), name
        assert sleeve.W.index.equals(inp.dates) and np.array_equal(sleeve.W.columns, inp.sec_ids), name
        want = nb.books[f"W_24__{name}"] if name in BASE_NAMES else nb.book("final_portfolios", name)
        assert_bitexact(sleeve.W.to_numpy(), want, name)
    schedules = {
        "v27_G_HierBest_G5": "sch_f4",
        "P3C_ENS_Cross_Hier_DualParadigm": "s_hier",
        "P3C_ENS_ReturnOriented_150x": "s_hier",
    }
    for name, frame in schedules.items():
        _frame_eq(res.sleeves[name].schedule, nb.frame(frame), f"{name}.schedule")
    for name, cols in (
        ("P3C_ENS_Cross_ERC_ADMM_F4", pr.P3C_CROSS),
        ("P3C_ENS_UltraLowTurn_Sub10", pr.P3C_SUB10),
    ):
        sched = res.sleeves[name].schedule
        assert list(sched.columns) == list(cols) and sched.index.equals(inp.dates), name
        # Its consolidation is the notebook's book (compared above), so the schedule is the one it allocated on.
        assert_bitexact(pr.consolidate_nb(sched, run.pool.cr_pool), res.sleeves[name].W.to_numpy(), name)
    others = set(res.sleeves) - set(schedules) - {"P3C_ENS_Cross_ERC_ADMM_F4", "P3C_ENS_UltraLowTurn_Sub10"}
    assert all(res.sleeves[n].schedule is None for n in others)


# --- backtests and tables -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("setup_id", SETUPS)
def test_backtests_vs_notebook(built, dump, setup_id):
    """BTS2 / BTS5: the five series of backtest_weights_daily_full at 2 and 5 bp with ADV, sigma and rf, per final
    portfolio."""
    inp, run, _ = built(setup_id)
    nb = dump(setup_id)
    out = run.tables(inp)
    for tag, bts in (("BTS2", out.BTS2), ("BTS5", out.BTS5)):
        assert list(bts) == list(FINAL)
        for name, bt in bts.items():
            want = nb.frame(f"{tag}__{name}")
            assert tuple(want.columns) == BT_COLUMNS
            for col in BT_COLUMNS:
                _series_eq(bt[col], want[col], f"{tag}[{name}].{col}")


@pytest.mark.parametrize("setup_id", SETUPS)
def test_tables_vs_notebook(built, dump, setup_id):
    """The three CSV tables as the notebook writes them (rounded), in the extras under the CSV stems, and before
    rounding (`rnd=cr.keep`; the notebook's second pass with `round` shadowed). df_24 sorts on the unrounded values
    there, as ours does, so the frames are compared whole."""
    inp, run, res = built(setup_id)
    nb = dump(setup_id)
    unrounded = run.tables(inp, rnd=cr.keep).tables
    for stem, df in TABLES.items():
        _frame_eq(res.extras[stem], nb.table("tables_rounded", df), stem)
        _frame_eq(unrounded[stem], nb.table("tables_unrounded", df), f"unrounded {stem}")
    # Not vacuous: rounding changes values.
    for stem in TABLES:
        rounded = res.extras[stem].set_index("Strategy").sort_index()
        raw = unrounded[stem].set_index("Strategy").sort_index()
        assert not rounded.equals(raw), stem
    assert len(res.extras["full_24_sleeves_oos"]) == 24 and list(res.extras["cost_resilient_full_metrics_oos"][
        "Strategy"]) == list(FINAL)  # fmt: skip
    assert res.extras["cost_resilient_full_metrics_oos"].columns[-1] == "LW_p_N5_vs_G5"


def _plot_calls(nb: Dump, ax: int) -> list[dict]:
    calls = json.loads((nb.out / "plots.json").read_text())
    return [c for c in calls if c["cell"] == 18 and c["ax"] == ax and c["method"] == "plot"]


@pytest.mark.parametrize("setup_id", SETUPS)
def test_plot_data_vs_notebook(built, dump, setup_id):
    """Cell 18's data (plan R6): the cost-decay curves of ax2 and the 5 bp PnL / drawdown curves of ax3 / ax4, read
    off the recording stub; nav5 from the notebook's BTS5 net returns."""
    inp, run, res = built(setup_id)
    nb = dump(setup_id)
    arrays = load_npz(nb.out / "plots.npz")

    decay = res.extras["cost_decay"]
    assert list(decay.columns) == ["Strategy", "Cost_bps", "Net_Sh"]
    calls = _plot_calls(nb, 1)
    assert len(calls) == len(COST_DECAY) == decay["Strategy"].nunique()
    for name, call in zip(COST_DECAY, calls, strict=True):
        rows = decay[decay["Strategy"] == name]
        assert_bitexact(rows["Cost_bps"].to_numpy(), arrays[call["args"][0]["array"]], f"{name} bps")
        assert_bitexact(rows["Net_Sh"].to_numpy(), arrays[call["args"][1]["array"]], f"{name} sharpe")

    nav = res.extras["nav5"]
    assert list(nav.columns) == ["Strategy", "date", "nav5", "pnl5", "dd5"]
    oos_dates = nb.arrays["oos_dates"]
    pnl_calls, dd_calls = _plot_calls(nb, 2), _plot_calls(nb, 3)
    assert len(pnl_calls) == len(dd_calls) == len(NAV5) == nav["Strategy"].nunique()
    for name, pc, dc in zip(NAV5, pnl_calls, dd_calls, strict=True):
        rows = nav[nav["Strategy"] == name]
        assert_bitexact(rows["date"].to_numpy(), oos_dates, f"{name} dates")
        assert_bitexact(arrays[pc["args"][0]["array"]], oos_dates, f"{name} plotted dates")
        assert_bitexact(rows["pnl5"].to_numpy(), arrays[pc["args"][1]["array"]], f"{name} pnl5")
        assert_bitexact(rows["dd5"].to_numpy(), arrays[dc["args"][1]["array"]], f"{name} dd5")
        r5 = nb.frame(f"BTS5__{name}")["net"].iloc[WARMUP:]
        assert_bitexact(rows["nav5"].to_numpy(), (1.0 + r5.clip(lower=-0.95)).cumprod().to_numpy(), f"{name} nav5")
    assert len(nav) == len(NAV5) * (len(inp.dates) - WARMUP)


# --- look-ahead (plan R3, notes-p5 §8.4) ----------------------------------------------------------------------------

# P3's choices: t0 = warmup + 63 is an ERC re-solve row (21 divides 63), so a schedule decided at t0 that reads row
# t0 or later is caught; warmup + 1 catches a drift that reads R[t] instead of R[t - 1]; warmup catches a first solve
# that reads row warmup.
LOOK_AHEAD_OFFSETS = (63, 1, 0)


def perturbed_scores(inp: PortfolioInputs, t0: int) -> PortfolioInputs:
    """`inp` with every role's scores changed from row t0 on (+N(0, 3), NaN stays NaN; notes-p5 §8.4), each panel's
    memory layout kept."""
    rng = np.random.default_rng(11)
    scores = {}
    for role, frame in inp.scores.items():
        s = np.array(frame.to_numpy(dtype=np.float64), order="K", copy=True)
        s[t0:] += rng.normal(0.0, 3.0, size=s[t0:].shape)
        scores[role] = pd.DataFrame(s, index=frame.index, columns=frame.columns, copy=False)
        assert _layout(scores[role].to_numpy()) == _layout(frame.to_numpy())
    return dataclasses.replace(inp, scores=scores)


SCHEDULES = ("sch_1d", "sch_5d", "sch_f4_l1", "sch_f4", "s_admm", "s_f4", "s_l1", "s_hier", "sch_cross", "sch_sub10")
# Row t of a return panel is the PnL of day t, so it reads the returns of row t: compared on rows < t0 only.
RETURN_PANELS = ("R2_24_df", "grp_f4", "R5_cr", "grp_dp")


def _frames(run) -> dict[str, pd.DataFrame]:
    return {
        **{n: getattr(run.base, n) for n in ("sch_1d", "sch_5d", "sch_f4_l1", "sch_f4", "R2_24_df", "grp_f4")},
        **{n: getattr(run.p3c, n) for n in ("s_admm", "s_f4", "s_l1", "s_hier", "sch_cross", "sch_sub10", "grp_dp")},
        "R5_cr": run.pool.R5_cr,
    }


def _all_books(run, names: tuple[str, ...]) -> StrategyResult:
    """Every book cell 16 builds, the unreported ones included (F4, B5, EW3, R5R1, Proj15), and the frames `names`
    as schedules (of an empty book), so `past_changes` / `changed_names` cover them."""
    books = {f"W_24__{k}": W for k, W in run.base.W_24.items()}
    books.update({n: getattr(run.base, n) for n in BASELINE_BOOKS})
    books.update({n: getattr(run.pool, n) for n in POOL_BOOKS})
    books.update({n: getattr(run.p3c, n) for n in P3C_BOOKS})
    sleeves = {n: Sleeve(pd.DataFrame(W), "book") for n, W in books.items()}
    frames = _frames(run)
    for n in names:
        sleeves[n] = Sleeve(pd.DataFrame(np.zeros((len(frames[n]), 1))), "frame", frames[n])
    return StrategyResult(sleeves)


@pytest.fixture(scope="module")
def look_ahead(built):
    """look_ahead(kind, offset) -> (t0, run): returns (kind "ret") or scores and returns ("score") changed from
    t0 = warmup + offset, on nb_pf_crafted."""
    cache: dict = {}

    def get(kind: str, offset: int):
        if (kind, offset) not in cache:
            inp, _, _ = built("nb_pf_crafted")
            t0 = WARMUP + offset
            assert t0 < len(inp.dates) - 40
            other = perturbed_inputs(inp, t0)
            if kind == "score":
                other = perturbed_scores(other, t0)
            cache[(kind, offset)] = (t0, _strategy().run(other))
        return cache[(kind, offset)]

    return get


@pytest.mark.parametrize("offset", LOOK_AHEAD_OFFSETS)
def test_look_ahead_returns(built, look_ahead, offset):
    """Returns changed from row t0 on leave every book and schedule unchanged on rows <= t0 (W[t] is held over day t,
    decided on returns up to t - 1), the oos_tuned sleeves included (plan R3)."""
    inp, run, res = built("nb_pf_crafted")
    t0, other_run = look_ahead("ret", offset)
    other = _strategy().result(other_run, inp)
    assert list(other.sleeves) == list(res.sleeves)
    assert past_changes(res, other, t0) == []
    base_books, other_books = _all_books(run, SCHEDULES), _all_books(other_run, SCHEDULES)
    assert past_changes(base_books, other_books, t0) == []
    panels = _all_books(run, RETURN_PANELS), _all_books(other_run, RETURN_PANELS)
    assert past_changes(*panels, t0 - 1, RETURN_PANELS) == []
    for name in POOL_SIGNALS:  # the signals read scores only
        assert run.pool.signals[name].equals(other_run.pool.signals[name]), name
    # Not vacuous: the drifting books, the overlays and the walk-forward schedules see the new returns after t0. (Not
    # G1 here: its vol-target scale sits at its 0.35 floor on these crafted scores; the score test moves it.)
    changed = changed_names(res, other)
    for name in ("v27_G_HierBest_G5", "P3A_ADMM_Kal3_L1_4bp", "P3B_F4_G5_Sm_NTB8bp",
                 "P3C_ENS_Cross_Hier_DualParadigm", "P3C_ENS_ReturnOriented_150x", "risk_t5__top10_HOLD5"):  # fmt: skip
        assert name in changed, name
    assert {"W_f4_proj15", "s_hier", "sch_f4"} <= set(changed_names(base_books, other_books))
    assert set(changed_names(*panels)) >= set(RETURN_PANELS)


@pytest.mark.parametrize("offset", LOOK_AHEAD_OFFSETS)
def test_look_ahead_scores(built, look_ahead, offset):
    """notes-p5 §8.4: scores and returns of every role changed from row t0 on leave every book and schedule unchanged
    before t0, and every reported sleeve changes from t0 on."""
    inp, run, res = built("nb_pf_crafted")
    t0, other_run = look_ahead("score", offset)
    other = _strategy().result(other_run, inp)
    assert past_changes(res, other, t0 - 1) == []
    names = SCHEDULES + RETURN_PANELS
    base_books, other_books = _all_books(run, names), _all_books(other_run, names)
    assert past_changes(base_books, other_books, t0 - 1) == []
    for name in POOL_SIGNALS + ("rk3",):
        frame = run.pool.signals[name] if name in run.pool.signals else run.base.rk3
        new = other_run.pool.signals[name] if name in run.pool.signals else other_run.base.rk3
        assert frame.iloc[:t0].equals(new.iloc[:t0]) and not frame.equals(new), name
    assert set(changed_names(res, other)) == set(res.sleeves)
    changed = set(changed_names(base_books, other_books))
    assert set(BASELINE_BOOKS + POOL_BOOKS + P3C_BOOKS) <= changed


# --- configuration --------------------------------------------------------------------------------------------------


def test_class_constants():
    """notes-p5 §9.2."""
    s = V27pitCostResilient
    assert Strategy._get(NAME) is s
    assert s.ROLES == ("raw_t1", "risk_t1", "risk_t5") and s.BASE_ROLE == "raw_t1"
    assert s.ROLE_TARGETS is KNOWN_ROLE_TARGETS
    assert s.INPUTS == "pit_nb298" and s.V27_EVALUATION is False
    assert s.CANDIDATE_GROUPS == ("Base_24",) and s.EVAL_REFERENCE == "v27_G_HierBest_G5"
    assert dict(s.FROZEN) == {
        "costs.baseline_bps": 2.0,
        "costs.grid_bps": (0.0, 2.0, 5.0, 7.5, 10.0, 15.0),
        "costs.book_size": 20000000.0,
        "costs.borrow_ann": 0.005,
        "costs.impact_eta": 0.10,
    }
    assert "2 / 5 bp" in s.FROZEN_NOTE
    loaded = _strategy()
    assert (loaded.warmup, loaded.purge) == (WARMUP, PURGE)
    with pytest.raises(ConfigError, match=r"unexpected params"):
        Strategy.load(NAME, {"l1_cost_bps": 4.0}, warmup=WARMUP, purge=PURGE)
    with pytest.raises(ConfigError, match="warmup"):
        Strategy.load(NAME, {}, warmup=0, purge=PURGE)


def test_build_needs_point_in_time_sectors(built):
    """The v27 panel (sectors_pit None, 1-D last-date sectors: look-ahead) is refused."""
    inp, _, _ = built("nb_pf_crafted")
    with pytest.raises(ValueError, match="sectors_pit"):
        _strategy().run(dataclasses.replace(inp, sectors_pit=None))


def _shipped() -> dict:
    return yaml.safe_load((SHIPPED / f"{NAME}.yaml").read_text())


def test_shipped_experiment_validates():
    """notes-p5 §9.1: block style, a header comment, the three v27pit roles and the notebook's costs."""
    text = (SHIPPED / f"{NAME}.yaml").read_text()
    assert "{" not in text and "[" not in text, "block style only"
    assert text.startswith("# The \"v27 fixed\" notebook's cells 14-18")
    exp, resolved = load_experiment("portfolio", NAME, PortfolioExperiment)
    assert exp.strategy.name == NAME and exp.strategy.params == {}
    assert exp.models == {"raw_t1": "v27pit_raw_t1", "risk_t1": "v27pit_risk_t1", "risk_t5": "v27pit_risk_t5"}
    assert (exp.walk_forward.warmup_days, exp.walk_forward.purge_days) == (WARMUP, PURGE)
    c = exp.costs
    assert (c.baseline_bps, c.grid_bps, c.book_size, c.borrow_ann, c.impact_eta, c.financing_spread_ann) == (
        2.0, (0.0, 2.0, 5.0, 7.5, 10.0, 15.0), 20000000.0, 0.005, 0.10, 0.005,
    )  # fmt: skip
    assert resolved == exp.model_dump(mode="json")


def _set(doc: dict, dotted: str, value) -> dict:
    out = json.loads(json.dumps(doc))
    *path, last = dotted.split(".")
    node = out
    for key in path:
        node = node[key]
    node[last] = value
    return out


def _load_doc(exp_dir: Path, doc: dict) -> PortfolioExperiment:
    (exp_dir / "probe.yaml").write_text(yaml.safe_dump(doc, default_flow_style=False, sort_keys=False))
    return load_experiment("portfolio", "probe", PortfolioExperiment)[0]


@pytest.mark.parametrize(
    ("key", "value", "frozen"),
    [
        ("costs.baseline_bps", 3.0, 2.0),
        ("costs.grid_bps", [0.0, 2.0, 5.0], [0.0, 2.0, 5.0, 7.5, 10.0, 15.0]),
        ("costs.book_size", 1.0e7, 20000000.0),
        ("costs.borrow_ann", 0.01, 0.005),
        ("costs.impact_eta", 0.2, 0.1),
        ("costs.financing_spread_ann", 0.0, 0.005),
    ],
)
def test_non_frozen_costs_rejected(tmp_path, monkeypatch, key, value, frozen):
    """notes-p5 §9.2: the notebook hard-codes its costs; any other value is a ConfigError naming the key."""
    exp_dir = set_env(monkeypatch, tmp_path)
    doc = _shipped()
    _load_doc(exp_dir, doc)  # the shipped values pass
    with pytest.raises(ConfigError) as err:
        _load_doc(exp_dir, _set(doc, key, value))
    msg = str(err.value)
    assert key in msg and str(frozen) in msg and "frozen" in msg, msg
    # walk_forward stays free: the notebook reads WARMUP_DAYS / PURGE_DAYS as globals.
    assert _load_doc(exp_dir, _set(doc, "walk_forward.warmup_days", 300)).walk_forward.warmup_days == 300


def test_params_error_names_the_frozen_recipe(tmp_path, monkeypatch):
    exp_dir = set_env(monkeypatch, tmp_path)
    with pytest.raises(ConfigError) as err:
        _load_doc(exp_dir, _set(_shipped(), "strategy.params", {"l1_cost_bps": 5.0}))
    assert "l1_cost_bps" in str(err.value) and "frozen" in str(err.value), str(err.value)


# --- flags (plan R2) and the executor -------------------------------------------------------------------------------


def test_flags_match_r2(built):
    _, _, res = built("nb_pf_crafted")
    tuned = res.extras["oos_tuned"]
    assert set(tuned) == {"sleeves", "tables", "columns"}
    assert set(tuned["sleeves"]) == OOS_TUNED
    assert all(isinstance(why, str) and why.strip() for why in tuned["sleeves"].values())
    assert not set(tuned["sleeves"]) & set(BASE_NAMES)
    assert tuned["tables"] == [] and tuned["columns"] == []
    assert "oos_selected" not in res.extras  # the notebook picks nothing on the OOS period


def test_qam_portfolio_run(built, qam_nb_role_runs, tmp_path):
    """`qam portfolio` on the shipped experiment (models pointed at the fabricated runs): the executor reads the PIT
    inputs, writes the notebook's tables under their CSV stems, the oos_tuned column and block, and re-simulates every
    sleeve at the frozen costs to the strategy's own 2 bp series."""
    rr = qam_nb_role_runs("nb_pf_crafted")
    doc = _set(_shipped(), "models", {role: rr.experiments[role] for role in NB_ROLES})
    train = tmp_path / "runs" / "train"
    train.mkdir(parents=True)
    for run_dir in rr.runs.values():
        (train / run_dir.name).symlink_to(run_dir, target_is_directory=True)
    with pytest.MonkeyPatch.context() as mp:
        exp_dir = set_env(mp, tmp_path, rr.warehouse)
        mp.setenv("QAM_DATA_ROOT", str(rr.root / "data"))
        (exp_dir / "probe.yaml").write_text(yaml.safe_dump(doc, default_flow_style=False, sort_keys=False))
        assert cli.main(["portfolio", "probe"]) == 0
    (out,) = (tmp_path / "runs" / "portfolio").iterdir()

    inp, run, res = built("nb_pf_crafted")
    lb = pd.read_parquet(out / "leaderboard.parquet")
    assert list(lb.columns[-2:]) == ["oos_selected", "oos_tuned"]
    assert set(lb.loc[lb["oos_tuned"], "Strategy"]) == OOS_TUNED
    assert set(lb["Strategy"]) == set(res.sleeves) | {pf.BENCH_NAME}
    ev = json.loads((out / "extras.json").read_text())["evaluation"]
    assert set(ev["oos_tuned"]["sleeves"]) == OOS_TUNED and ev["origin"] == "qam"
    assert ev["reference"] == "v27_G_HierBest_G5"
    for stem in (*TABLES, "cost_decay"):
        _frame_eq(pd.read_parquet(out / "tables" / f"{stem}.parquet"), res.extras[stem], stem)
    nav = pd.read_parquet(out / "tables" / "nav5.parquet")
    want = res.extras["nav5"]
    pd.testing.assert_frame_equal(nav.drop(columns="date"), want.drop(columns="date"), check_exact=True)
    assert (nav["date"].to_numpy() == want["date"].to_numpy()).all()  # parquet keeps the dates, not their unit
    # The executor's own 2 bp series (re-simulated at the frozen costs) are the notebook's BTS2 (ADV, sigma and rf
    # charged in both), so pnl.parquet carries the notebook's numbers.
    pnl = pd.read_parquet(out / "pnl.parquet")
    bts2 = run.tables(inp).BTS2
    for name in FINAL:
        assert_bitexact(pnl.loc[pnl["sleeve"] == name, "net"].to_numpy(), bts2[name]["net"].to_numpy(), name)
