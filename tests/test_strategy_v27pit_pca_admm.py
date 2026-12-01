"""v27pit_pca_admm (the "v27 fixed" notebook's cells 20-24, oracles/nb_v27_fixed_298035e; notes-p5 §7) against the
notebook's own portfolio stage (tests/oracle/nb298.py, nb_portfolio), bit for bit:

- the EWMA-PCA cache, cell 20's signals, the 12 frontier books (the two REFs are package B's own books, built by
  pit_recipes' builders), the three R6 ensembles and their schedules, `r6_r5_pool` and the `R6_BT2` / `R6_BT5`
  backtests;
- the sleeves the strategy reports (the 15 `r6_ports`) and their schedules;
- the five tables (the frontier leaderboard, the 14-fold table, forensics 1A / 1B / 1C), rounded with their row order
  and unrounded keyed by name (the notebook's second pass sorts on unrounded values, notes-p5 §1.3 step 7), and cell
  24's chart data (`ladder`, `nav5`) against the recording stub;
- nb_pf_long has every era and all 14 folds out of sample; nb_pf_crafted has empty eras (Pre, Post) and thin days
  (risk_t5 scores 12 names every 97th row), where the factor ADMMs and the closed form hold the drifted book;
- the look-ahead check over every book, schedule and PCA factor (plan R3, notes-p5 §8.4), the flagged ones included;
- the `fold_07..09` ConfigError (notes-p5 §9.2): raised before any book is built, where the notebook raises its
  KeyError after building every book;
- the frozen costs, the shipped experiment, the class constants and the `oos_tuned` flags, through `qam portfolio`.

qam reads the notebook's crafted predictions from fabricated v27pit train runs (`qam_nb_role_runs`, as Tasks 7-9).
"""
from __future__ import annotations

import dataclasses
import json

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
from qam.portfolio.strategies import v27pit_pca_admm as pca_mod
from qam.portfolio.strategies.base import KNOWN_ROLE_TARGETS, Strategy
from qam.portfolio.strategies.v27pit_pca_admm import V27pitPcaAdmm
from tests.oracle.nb298 import NB_ROLES, NB_SETUPS, load_npz, run_nb_stage
from tests.oracle.parity import assert_bitexact
from tests.qam_model_env import set_env
from tests.test_strategy_v27_suite import changed_names, past_changes, perturbed_inputs
from tests.test_strategy_v27pit_cost_resilient import (
    Dump,
    _book_eq,
    _frame_eq,
    _layout,
    _load_doc,
    _series_eq,
    _set,
    perturbed_scores,
)

NAME = "v27pit_pca_admm"
SHIPPED = PACKAGE_ROOT / "portfolio" / "experiments"
SETUPS = ["nb_pf_crafted", pytest.param("nb_pf_long", marks=pytest.mark.slow)]
WARMUP, PURGE = 252, 6  # the notebook's WARMUP_DAYS / PURGE_DAYS (NB:165-166), the shipped walk_forward
BT_COLUMNS = ("gross", "net", "net_allin", "traded", "gross_exp")  # backtest_weights_daily_full's series
# NB:2698-2729: r6_ports in the notebook's order, with their groups.
PORTS = {
    "REF_v27_G_HierBest_G5": "Reference_Baseline",
    "REF_P3C_Flagship_HierDP": "Reference_Baseline",
    "CEIL_PCA40_EW3_L1_0bp": "Structural_Ceiling",
    "CF_L2_GP_PCA40_Kal3_m8": "L2_Comparison",
    "R1_DZ0_Kal3_L1_5bp": "Ablation_Ladder",
    "R2_DZ0_Kal3_InVT4_L1_5bp": "Ablation_Ladder",
    "R3_DZ0_Kal3+Sz_InVT4_L1_5bp": "Ablation_Ladder",
    "R4_SPCA30_Kal3+Sz_InVT4_L1_5bp": "Ablation_Ladder",
    "R5_PCA40_Kal3+Sz_InVT4_L1_4.5bp": "Ablation_Ladder",
    "R5_PCA40_Kal3+Sz_InVT4_L1_5bp": "Single_Sleeve",
    "FAST_PCA40_r1r5+Sz_InVT4_L1_3bp": "Fast_Net2_Frontier",
    "FAST_PCA40_r1r5+Sz_InVT4_L1_2bp": "Fast_Net2_Frontier",
    "R6_ENS_Core4_InVT_ERC": "Champion_Ensemble",
    "R6_ENS_Core4_Return150x": "Champion_Ensemble",
    "R6_ENS_DualHorizon_Net2Champ_ERC": "Champion_Ensemble",
}
FRONTIER = tuple(n for n in PORTS if not n.startswith("R6_"))  # r6_r5_pool's columns
ENSEMBLE_BOOKS = {
    "R6_ENS_Core4_InVT_ERC": "W_core4_erc",
    "R6_ENS_Core4_Return150x": "W_core4_150x",
    "R6_ENS_DualHorizon_Net2Champ_ERC": "W_dual_erc",
}
SIGNALS = ("z_raw_f", "z_r1_f", "z_r5_f", "z_ew3_f", "z_kal3_f", "z_r1r5_f")
TABLES = {
    "regime_forensics_frontier_leaderboard": "df_r6_lb",
    "fold_net5_stability": "df_r6_folds",
    "forensics_ic": "df_forensics_ic",
    "forensics_lag": "df_forensics_lag",
    "forensics_era_cost": "df_forensics_era",
}  # the stem -> the notebook's frame
# The key of each table's rows (the unrounded comparison is keyed; the leaderboard is the one sorted table).
TABLE_KEYS = {
    "regime_forensics_frontier_leaderboard": ["Strategy"],
    "fold_net5_stability": ["Strategy"],
    "forensics_ic": ["Model", "Era"],
    "forensics_lag": ["Signal", "Delay_k"],
    "forensics_era_cost": ["Strategy", "Era"],
}
TUNED_TABLES = set(TABLES)  # notes-p5 §7.6, §9.3: the forensics, the folds and the leaderboard's era columns
TUNED_COLUMNS = ["Pre_N5", "Stall_N5", "Post_N5", "Stall(07-09)"]
ERAS = ("Pre_11_16", "Stall_16_20", "Post_20_24", "Full_OOS")
NAV5 = (
    "R6_ENS_Core4_InVT_ERC", "R6_ENS_Core4_Return150x", "R6_ENS_DualHorizon_Net2Champ_ERC", "REF_P3C_Flagship_HierDP",
    "REF_v27_G_HierBest_G5",
)  # fmt: skip  # NB:2832-2838
LADDER = (
    ("01_v27_G5_Base", "REF_v27_G_HierBest_G5"),
    ("02_Prior_Flagship", "REF_P3C_Flagship_HierDP"),
    ("03_+DZ0_L1_5bp", "R1_DZ0_Kal3_L1_5bp"),
    ("04_+InADMM_VolTgt4%", "R2_DZ0_Kal3_InVT4_L1_5bp"),
    ("05_+Size_Neutral", "R3_DZ0_Kal3+Sz_InVT4_L1_5bp"),
    ("06_+Soft_PCA30", "R4_SPCA30_Kal3+Sz_InVT4_L1_5bp"),
    ("07_+Full_PCA40", "R5_PCA40_Kal3+Sz_InVT4_L1_4.5bp"),
    ("08_+Core4_ERC", "R6_ENS_Core4_InVT_ERC"),
    ("09_+DualH_Net2Champ", "R6_ENS_DualHorizon_Net2Champ_ERC"),
)  # NB:2883-2893


def _inputs(rr, mp) -> PortfolioInputs:
    rr.env(mp)
    inp = load_inputs_pit({r: rr.experiments[r] for r in NB_ROLES}, "raw_t1", NB_ROLES, role_targets=KNOWN_ROLE_TARGETS)
    return bind_costs(inp, Costs(2.0, book_size=20_000_000.0, borrow_ann=0.005, impact_eta=0.10))


def _strategy(warmup: int = WARMUP) -> V27pitPcaAdmm:
    return Strategy.load(NAME, {}, warmup=warmup, purge=PURGE)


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


@pytest.fixture(scope="module")
def dump(request):
    cache: dict = {}

    def get(setup_id: str) -> Dump:
        if setup_id not in cache:
            cache[setup_id] = Dump(request.getfixturevalue(setup_id))
        return cache[setup_id]

    return get


# --- the PCA cache, books, schedules and return panels --------------------------------------------------------------


@pytest.mark.parametrize("setup_id", SETUPS)
def test_pca_cache_vs_notebook(built, dump, setup_id):
    """PCA252_CACHE (NB:2613): the loadings and eigenvalues of each refresh, held between refreshes, None before."""
    inp, run, _ = built(setup_id)
    nb = load_npz(dump(setup_id).out / "pca.npz")
    V_list, lam_list = run.pca
    source = nb["source"]
    assert len(V_list) == len(lam_list) == len(source) == len(inp.dates)
    assert (source < 0).any() and (source >= 0).any()
    for t, s in enumerate(source):
        if s < 0:
            assert V_list[t] is None and lam_list[t] is None, t
        else:
            assert_bitexact(V_list[t], nb[f"V_{s}"], f"V[{t}]")
            assert_bitexact(lam_list[t], nb[f"lam_{s}"], f"lam[{t}]")
    refreshes = len({int(s) for s in source if s >= 0})
    # notes-p5 §8.3: about 175 refreshes on nb_pf_long (every 21 rows from row 252).
    assert refreshes == len(range(pr.WARMUP_DAYS, len(inp.dates), 21))


@pytest.mark.parametrize("setup_id", SETUPS)
def test_books_and_schedules_vs_notebook(built, dump, setup_id):
    """Cell 20's signals, ldv_np, every r6_ports book (bits and layout: the REFs are package B's G5 and dual-paradigm
    books, the ensembles keep REF_G5's layout through consolidate_nb), r6_r5_pool and the two ensemble schedules."""
    inp, run, _ = built(setup_id)
    nb = dump(setup_id)
    for name in SIGNALS:
        _frame_eq(run.signals[name], nb.frame(name), name)
    _book_eq(run.ldv_np, nb.arrays["ldv_np"], "ldv_np")

    assert list(run.ports) == list(nb.maps["r6_ports"]) == list(PORTS)
    for name, (group, W) in run.ports.items():
        assert group == nb.maps["r6_ports"][name]["group"] == PORTS[name], name
        _book_eq(W, nb.book("r6_ports", name), f"r6_ports[{name}]")
    assert nb.maps["r6_ports"]["REF_v27_G_HierBest_G5"]["book"] == "W_g5_base"
    assert nb.maps["r6_ports"]["REF_P3C_Flagship_HierDP"]["book"] == "W_hier_dp"
    assert run.ports["REF_v27_G_HierBest_G5"][1] is run.base.W_g5_base
    assert run.ports["REF_P3C_Flagship_HierDP"][1] is run.p3c.W_hier_dp
    for name, book in ENSEMBLE_BOOKS.items():
        _book_eq(run.ports[name][1], nb.books[book], book)

    assert list(run.r6_r5_pool.columns) == list(FRONTIER)
    _frame_eq(run.r6_r5_pool, nb.frame("r6_r5_pool"), "r6_r5_pool")
    _frame_eq(run.sch_core4, nb.frame("sch_core4"), "sch_core4")
    _frame_eq(run.sch_dual, nb.frame("sch_dual"), "sch_dual")
    # 1B's aim books: the closed form PCA40 at l2 0 on four signals; EW3's is the ceiling entry.
    assert list(run.aims) == ["risk_t1", "EW3", "Kal3", "risk_t5"]
    _book_eq(run.aims["EW3"], nb.book("r6_ports", "CEIL_PCA40_EW3_L1_0bp"), "aim EW3")
    assert inp.dates.dtype == "datetime64[s]"


@pytest.mark.parametrize("setup_id", SETUPS)
def test_backtests_vs_notebook(built, dump, setup_id):
    """R6_BT2 / R6_BT5: the five series of backtest_weights_daily_full at 2 and 5 bp with ADV, sigma and rf."""
    inp, run, _ = built(setup_id)
    nb = dump(setup_id)
    out = run.tables(inp)
    for tag, bts in (("R6_BT2", out.R6_BT2), ("R6_BT5", out.R6_BT5)):
        assert list(bts) == list(PORTS)
        for name, bt in bts.items():
            want = nb.frame(f"{tag}__{name}")
            assert tuple(want.columns) == BT_COLUMNS
            for col in BT_COLUMNS:
                _series_eq(bt[col], want[col], f"{tag}[{name}].{col}")


def test_thin_days_hold_the_drift(built, dump):
    """nb_pf_crafted: risk_t5 scores 12 names every 97th row, so z_kal3_f and z_r1r5_f have fewer than 20 finite
    scores there; the factor ADMM (with and without the vol target) and the closed form hold the drifted book, and
    still equal the notebook (test_books_and_schedules_vs_notebook)."""
    _, run, _ = built("nb_pf_crafted")
    r1 = run.arrays.r1_np
    checked = 0
    for name, sig in (("R1_DZ0_Kal3_L1_5bp", "z_kal3_f"), ("R2_DZ0_Kal3_InVT4_L1_5bp", "z_kal3_f"),
                      ("R5_PCA40_Kal3+Sz_InVT4_L1_5bp", "z_kal3_f"), ("CF_L2_GP_PCA40_Kal3_m8", "z_kal3_f"),
                      ("FAST_PCA40_r1r5+Sz_InVT4_L1_2bp", "z_r1r5_f")):  # fmt: skip
        thin = np.isfinite(run.signals[sig].to_numpy()).sum(axis=1) < pr.ADMM_MIN_NAMES
        rows = [t for t in np.nonzero(thin)[0] if t > 0]
        assert len(rows) >= 5, name
        W = run.ports[name][1]
        for t in rows:
            drift = W[t - 1] * (1.0 + r1[t - 1]) / max(1.0 + float(np.dot(W[t - 1], r1[t - 1])), pr.DRIFT_FLOOR)
            assert_bitexact(W[t], drift, f"{name}[{t}]")
            checked += 1
        # Not vacuous: the drift is a live book on most thin rows.
        assert sum(np.abs(W[t]).sum() > 0 for t in rows) >= len(rows) - 2, name
    assert checked >= 25


@pytest.mark.parametrize("setup_id", SETUPS)
def test_sleeves(built, dump, setup_id):
    """The reported sleeves: the 15 r6_ports in the notebook's order and groups; W over (dates x sec_ids); the REFs
    and ensembles carry their allocation schedules."""
    inp, run, res = built(setup_id)
    nb = dump(setup_id)
    assert list(res.sleeves) == list(PORTS)
    for name, sleeve in res.sleeves.items():
        assert isinstance(sleeve, Sleeve)
        assert sleeve.group == PORTS[name], name
        assert sleeve.W.index.equals(inp.dates) and np.array_equal(sleeve.W.columns, inp.sec_ids), name
        assert_bitexact(sleeve.W.to_numpy(), nb.book("r6_ports", name), name)
    schedules = {
        "REF_v27_G_HierBest_G5": "sch_f4",
        "REF_P3C_Flagship_HierDP": "s_hier",
        "R6_ENS_Core4_InVT_ERC": "sch_core4",
        "R6_ENS_Core4_Return150x": "sch_core4",
        "R6_ENS_DualHorizon_Net2Champ_ERC": "sch_dual",
    }
    for name, frame in schedules.items():
        _frame_eq(res.sleeves[name].schedule, nb.frame(frame), f"{name}.schedule")
    assert all(res.sleeves[n].schedule is None for n in set(PORTS) - set(schedules))


# --- tables and chart data ------------------------------------------------------------------------------------------


def _keyed(df: pd.DataFrame, stem: str) -> pd.DataFrame:
    return df.set_index(TABLE_KEYS[stem]).sort_index()


@pytest.mark.parametrize("setup_id", SETUPS)
def test_tables_vs_notebook(built, dump, setup_id):
    """The five tables as the notebook builds them (rounded; order included: the leaderboard's sort on rounded
    Net5_Sh), in the extras under the CSV stem (the leaderboard) or the notebook's names, and before rounding
    (`rnd=cr.keep`, the notebook's second pass with `round` shadowed): compared keyed by name, since that pass sorts
    the leaderboard on unrounded values (notes-p5 §1.3 step 7)."""
    inp, run, res = built(setup_id)
    nb = dump(setup_id)
    unrounded = run.tables(inp, rnd=cr.keep).tables
    for stem, df in TABLES.items():
        _frame_eq(res.extras[stem], nb.table("tables_rounded", df), stem)
        theirs = nb.table("tables_unrounded", df)
        _frame_eq(_keyed(unrounded[stem], stem), _keyed(theirs, stem), f"unrounded {stem}")
        assert list(unrounded[stem].columns) == list(theirs.columns), stem
        # Not vacuous: rounding changes values.
        assert not _keyed(res.extras[stem], stem).equals(_keyed(unrounded[stem], stem)), stem
    lb = res.extras["regime_forensics_frontier_leaderboard"]
    assert set(lb["Strategy"]) == set(PORTS) and len(lb) == len(PORTS)
    assert lb["Net5_Sh"].is_monotonic_decreasing
    folds = res.extras["fold_net5_stability"]
    assert list(folds["Strategy"]) == [
        "R6_ENS_Core4_InVT_ERC", "R6_ENS_Core4_Return150x", "R6_ENS_DualHorizon_Net2Champ_ERC",
        "REF_P3C_Flagship_HierDP", "REF_v27_G_HierBest_G5",
    ]  # fmt: skip
    f_cols = [c for c in folds.columns if c.startswith("F")]
    assert f_cols == [f.replace("fold_", "F") for f in json.loads((nb.out / "meta.json").read_text())["scalars"][
        "folds_oos"]]  # fmt: skip
    assert {"F07", "F08", "F09"} <= set(f_cols)


@pytest.mark.slow
def test_eras_and_folds_long(built):
    """nb_pf_long populates what nb_pf_crafted cannot: every era (Pre, Stall, Post, Full) and all 14 folds out of
    sample, so every table cell is a number."""
    _, _, res = built("nb_pf_long")
    ic = res.extras["forensics_ic"]
    assert (ic["Days"] > 0).all() and list(ic["Era"].unique()) == list(ERAS)
    folds = res.extras["fold_net5_stability"]
    assert [c for c in folds.columns if c.startswith("F")] == [f"F{i:02d}" for i in range(1, 15)]
    for stem in TABLES:
        num = res.extras[stem].select_dtypes("number")
        assert np.isfinite(num.to_numpy()).all(), stem



def test_empty_eras_crafted(built):
    """nb_pf_crafted (2016-07 .. 2019-03) lies inside the stall era: Pre and Post select no row, so their cells are
    NaN as in the notebook (compared above), and the era masks run over the full series, warmup rows included."""
    inp, _, res = built("nb_pf_crafted")
    ic = res.extras["forensics_ic"]
    days = ic.set_index(["Model", "Era"])["Days"]
    for role in NB_ROLES:
        assert days[(role, "Pre_11_16")] == 0 and days[(role, "Post_20_24")] == 0
        assert days[(role, "Stall_16_20")] == days[(role, "Full_OOS")] == len(inp.dates)
    assert ic.loc[ic["Era"].isin(["Pre_11_16", "Post_20_24"]), ["IC_1d", "ICIR_1d", "RankAC1"]].isna().all().all()
    lb = res.extras["regime_forensics_frontier_leaderboard"]
    assert lb["Pre_N5"].isna().all() and lb["Post_N5"].isna().all() and lb["Stall_N5"].notna().all()


def _plot_calls(nb: Dump, fig: int, ax: int, method: str) -> list[dict]:
    calls = json.loads((nb.out / "plots.json").read_text())
    return [c for c in calls if c["cell"] == 24 and c["fig"] == fig and c["ax"] == ax and c["method"] == method]


@pytest.mark.parametrize("setup_id", SETUPS)
def test_plot_data_vs_notebook(built, dump, setup_id):
    """Cell 24's data (plan R6): `ladder` (figure B, ax4's two barh calls: Net2 and Net5 of nine entries) and `nav5`
    (figure B, ax1 / ax2: the 5 bp PnL on the 20M book and the drawdown of five names over the OOS dates)."""
    inp, run, res = built(setup_id)
    nb = dump(setup_id)
    arrays = load_npz(nb.out / "plots.npz")

    ladder = res.extras["ladder"]
    assert list(ladder.columns) == ["Label", "Strategy", "Net2_Sh", "Net5_Sh"]
    assert list(zip(ladder["Label"], ladder["Strategy"], strict=True)) == list(LADDER)
    (n2,), (n5,) = (_plot_calls(nb, 2, 3, "barh")[:1], _plot_calls(nb, 2, 3, "barh")[1:])
    assert_bitexact(ladder["Net2_Sh"].to_numpy(), arrays[n2["args"][1]["array"]], "ladder Net2_Sh")
    assert_bitexact(ladder["Net5_Sh"].to_numpy(), arrays[n5["args"][1]["array"]], "ladder Net5_Sh")
    labels = _plot_calls(nb, 2, 3, "set_yticklabels")[0]["args"][0]["array"]
    assert list(arrays[labels]) == [lbl for lbl, _ in LADDER]

    nav = res.extras["nav5"]
    assert list(nav.columns) == ["Strategy", "date", "nav5", "pnl5", "dd5"]
    oos_dates = nb.arrays["oos_dates"]
    pnl_calls, dd_calls = _plot_calls(nb, 2, 0, "plot"), _plot_calls(nb, 2, 1, "plot")
    assert len(pnl_calls) == len(dd_calls) == len(NAV5) == nav["Strategy"].nunique()
    for name, pc, dc in zip(NAV5, pnl_calls, dd_calls, strict=True):
        rows = nav[nav["Strategy"] == name]
        assert_bitexact(rows["date"].to_numpy(), oos_dates, f"{name} dates")
        assert_bitexact(arrays[pc["args"][0]["array"]], oos_dates, f"{name} plotted dates")
        assert_bitexact(rows["pnl5"].to_numpy(), arrays[pc["args"][1]["array"]], f"{name} pnl5")
        assert_bitexact(rows["dd5"].to_numpy(), arrays[dc["args"][1]["array"]], f"{name} dd5")
        r5 = nb.frame(f"R6_BT5__{name}")["net"].iloc[WARMUP:]
        assert_bitexact(rows["nav5"].to_numpy(), (1.0 + r5.clip(lower=-0.95)).cumprod().to_numpy(), f"{name} nav5")
    assert len(nav) == len(NAV5) * (len(inp.dates) - WARMUP)

    # The rest of figures A / B plots the tables compared above: the fold bars of figure B, ax3, for one.
    folds = res.extras["fold_net5_stability"].set_index("Strategy")
    f_cols = [c for c in folds.columns if c.startswith("F")]
    bars = _plot_calls(nb, 2, 2, "bar")
    for name, call in zip(("R6_ENS_Core4_InVT_ERC", "REF_P3C_Flagship_HierDP", "REF_v27_G_HierBest_G5"), bars,
                          strict=True):  # fmt: skip
        assert_bitexact(folds.loc[name, f_cols].to_numpy(dtype=np.float64), arrays[call["args"][1]["array"]], name)


# --- the fold_07..09 rule (notes-p5 §9.2) ---------------------------------------------------------------------------


def _fold_07_in_sample_warmup(inp: PortfolioInputs) -> int:
    """A warmup that puts every fold_07 row before the OOS slice (fold_08 and fold_09 stay in it)."""
    rows = np.nonzero((inp.folds == "fold_07").to_numpy())[0]
    assert len(rows) > 0 and (inp.folds.iloc[rows[-1] + 1 :] == "fold_09").any()
    return int(rows[-1]) + 1


def test_missing_stall_folds_raise_config_error(built, monkeypatch):
    """Without fold_07, fold_08 or fold_09 in the OOS rows the notebook stops at `rd["F07"]` (KeyError) after building
    everything; qam raises ConfigError before any book is built (the run is recorded as failed)."""
    inp, _, _ = built("nb_pf_crafted")
    calls: list[str] = []

    def spy(*a, **k):
        calls.append("pit_arrays")
        raise AssertionError("work started")

    monkeypatch.setattr(pr, "pit_arrays", spy)
    renamed = dataclasses.replace(inp, folds=inp.folds.where(inp.folds != "fold_08", "fold_10"))
    with pytest.raises(ConfigError, match=r"hold no \['fold_08'\]"):
        _strategy().run(renamed)
    with pytest.raises(ConfigError, match=r"hold no \['fold_07'\]"):
        _strategy(warmup=_fold_07_in_sample_warmup(inp)).run(inp)
    with pytest.raises(ConfigError, match=r"hold no \['fold_07'\]"):
        _strategy().build(dataclasses.replace(inp, folds=inp.folds.where(inp.folds != "fold_07", None)))
    assert calls == []


@pytest.mark.slow
def test_missing_stall_folds_notebook_key_error(built, nb_pf_crafted, synth_warehouse_nb298, tmp_path):
    """The same layout in the notebook (WARMUP_DAYS past fold_07, its other inputs unchanged): cell 22 raises its
    KeyError on `rd["F07"]`, where qam raises ConfigError (test above)."""
    inp, _, _ = built("nb_pf_crafted")
    warmup = _fold_07_in_sample_warmup(inp)
    overrides = {**NB_SETUPS["nb_pf_crafted"].overrides, "WARMUP_DAYS": warmup}
    with pytest.raises(RuntimeError, match=r"KeyError: 'F07'"):
        run_nb_stage("nb_portfolio", tmp_path, {"warehouse": str(synth_warehouse_nb298), "overrides": overrides,
                                                "preds_dir": str(nb_pf_crafted.preds)})  # fmt: skip


# --- look-ahead (plan R3, notes-p5 §8.4) ----------------------------------------------------------------------------

# Package B's choices: t0 = warmup + 63 is an ERC re-solve row (21 divides 63) and a PCA refresh row (252 + 63);
# warmup + 1 catches a drift that reads R[t] instead of R[t - 1]; warmup catches a first solve or refresh that reads
# row warmup.
LOOK_AHEAD_OFFSETS = (63, 1, 0)
SCHEDULES = ("sch_core4", "sch_dual")
RETURN_PANELS = ("r6_r5_pool",)  # row t is the PnL of day t: compared on rows < t0 only


def _all_books(run, names: tuple[str, ...]) -> StrategyResult:
    """Every book cell 20-22 builds (the 15 ports and 1B's four aim books), package B's books under them, and the
    frames `names` as schedules (of an empty book), so `past_changes` / `changed_names` cover them."""
    books = {f"port__{k}": W for k, (_g, W) in run.ports.items()}
    books.update({f"aim__{k}": W for k, W in run.aims.items()})
    books.update({"W_f4": run.base.W_f4, "W_g1_score": run.base.W_g1_score, "W_ret150": run.p3c.W_ret150})
    sleeves = {n: Sleeve(pd.DataFrame(W), "book") for n, W in books.items()}
    frames = {"sch_core4": run.sch_core4, "sch_dual": run.sch_dual, "r6_r5_pool": run.r6_r5_pool}
    for n in names:
        sleeves[n] = Sleeve(pd.DataFrame(np.zeros((len(frames[n]), 1))), "frame", frames[n])
    return StrategyResult(sleeves)


def _pca_past_equal(a, b, t0: int) -> bool:
    return all(
        (x is None and y is None) or (x is not None and y is not None and np.array_equal(x, y))
        for lst_a, lst_b in zip(a, b, strict=True)
        for x, y in zip(lst_a[: t0 + 1], lst_b[: t0 + 1], strict=True)
    )


def _schedules_hold_first_solve(run) -> None:
    """The R6 schedules move once, at their first solve (row warmup = 252, no hysteresis there): every later re-solve
    moves the four near-identical sleeves' weights by less than the 0.02 hysteresis, which holds them. That is so on
    both dumps, nb_pf_crafted and nb_pf_long (every later re-solve held there too), and in the score-perturbed runs.
    The check that they are unchanged up to t0 still bites at offset 0, where t0 is that first solve and any read of
    row t0 or later would change its bits. The re-solve / EMA branch is covered elsewhere: by package B's look-ahead
    on `sch_f4` (hysteresis 0, tests/test_strategy_v27pit_cost_resilient.py) and by Task 8's units of
    `causal_erc_schedule_nb` (tests/test_pit_recipes.py)."""
    for name in SCHEDULES:
        S = getattr(run, name).to_numpy()
        moves = np.nonzero(np.abs(np.diff(S, axis=0)).sum(axis=1) > 0)[0] + 1
        assert moves.tolist() == [WARMUP], name
        assert not np.allclose(S[WARMUP], 0.25), name  # a real ERC solve, not the equal-weight start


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
    """Returns changed from row t0 on leave every book, schedule and PCA factor unchanged on rows <= t0 (W[t] is held
    over day t, decided on returns up to t - 1; the factors of row t on rows [t - 252, t)), every sleeve included, the
    oos_tuned ones too (plan R3)."""
    inp, run, res = built("nb_pf_crafted")
    t0, other_run = look_ahead("ret", offset)
    other = _strategy().result(other_run, inp)
    assert list(other.sleeves) == list(res.sleeves)
    assert past_changes(res, other, t0) == []
    base_books, other_books = _all_books(run, SCHEDULES), _all_books(other_run, SCHEDULES)
    assert past_changes(base_books, other_books, t0) == []
    panels = _all_books(run, RETURN_PANELS), _all_books(other_run, RETURN_PANELS)
    assert past_changes(*panels, t0 - 1, RETURN_PANELS) == []
    assert _pca_past_equal(run.pca, other_run.pca, t0)
    assert not _pca_past_equal(run.pca, other_run.pca, len(inp.dates) - 1)
    for name in SIGNALS:  # the signals read scores only
        assert run.signals[name].equals(other_run.signals[name]), name
    # Not vacuous: every book drifts on the new returns after t0 (but G1, whose vol-target scale sits at its 0.35
    # floor on these crafted scores, as in package B), the pool the schedules solve on changes, and the dual-horizon
    # schedule re-solves past its hysteresis on it.
    assert set(changed_names(res, other)) == set(res.sleeves)
    changed = set(changed_names(base_books, other_books))
    assert changed >= set(base_books.sleeves) - set(SCHEDULES) - {"W_g1_score"}
    assert "sch_dual" in changed
    assert set(changed_names(*panels)) >= set(RETURN_PANELS)
    _schedules_hold_first_solve(run)


@pytest.mark.parametrize("offset", LOOK_AHEAD_OFFSETS)
def test_look_ahead_scores(built, look_ahead, offset):
    """notes-p5 §8.4: scores and returns of every role changed from row t0 on leave every book and schedule unchanged
    before t0, and every sleeve and aim book changes from t0 on."""
    inp, run, res = built("nb_pf_crafted")
    t0, other_run = look_ahead("score", offset)
    other = _strategy().result(other_run, inp)
    assert past_changes(res, other, t0 - 1) == []
    names = SCHEDULES + RETURN_PANELS
    base_books, other_books = _all_books(run, names), _all_books(other_run, names)
    assert past_changes(base_books, other_books, t0 - 1) == []
    for name in SIGNALS:
        frame, new = run.signals[name], other_run.signals[name]
        assert frame.iloc[:t0].equals(new.iloc[:t0]) and not frame.equals(new), name
    assert set(changed_names(res, other)) == set(res.sleeves)
    assert set(changed_names(base_books, other_books)) == set(base_books.sleeves) - set(SCHEDULES)
    _schedules_hold_first_solve(run)
    _schedules_hold_first_solve(other_run)


# --- configuration --------------------------------------------------------------------------------------------------


def test_class_constants():
    """notes-p5 §9.2."""
    s = V27pitPcaAdmm
    assert Strategy._get(NAME) is s
    assert s.ROLES == ("raw_t1", "risk_t1", "risk_t5") and s.BASE_ROLE == "raw_t1"
    assert s.ROLE_TARGETS is KNOWN_ROLE_TARGETS
    assert s.INPUTS == "pit_nb298" and s.V27_EVALUATION is False
    assert s.CANDIDATE_GROUPS == () and s.EVAL_REFERENCE == "REF_P3C_Flagship_HierDP"
    assert dict(s.FROZEN) == {
        "costs.baseline_bps": 2.0,
        "costs.grid_bps": (0.0, 2.0, 5.0, 7.5, 10.0, 15.0),
        "costs.book_size": 20000000.0,
        "costs.borrow_ann": 0.005,
        "costs.impact_eta": 0.10,
    }
    assert "2 / 5 bp" in s.FROZEN_NOTE and "F07" in s.FROZEN_NOTE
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
    assert text.startswith("# The \"v27 fixed\" notebook's cells 20-24")
    exp, resolved = load_experiment("portfolio", NAME, PortfolioExperiment)
    assert exp.strategy.name == NAME and exp.strategy.params == {}
    assert exp.models == {"raw_t1": "v27pit_raw_t1", "risk_t1": "v27pit_risk_t1", "risk_t5": "v27pit_risk_t5"}
    assert (exp.walk_forward.warmup_days, exp.walk_forward.purge_days) == (WARMUP, PURGE)
    c = exp.costs
    assert (c.baseline_bps, c.grid_bps, c.book_size, c.borrow_ann, c.impact_eta, c.financing_spread_ann) == (
        2.0, (0.0, 2.0, 5.0, 7.5, 10.0, 15.0), 20000000.0, 0.005, 0.10, 0.005,
    )  # fmt: skip
    assert resolved == exp.model_dump(mode="json")
    # Everything but the header and the strategy name is package B's experiment (notes-p5 §9.1).
    other = yaml.safe_load((SHIPPED / "v27pit_cost_resilient.yaml").read_text())
    ours = _shipped()
    assert {k: v for k, v in ours.items() if k != "strategy"} == {k: v for k, v in other.items() if k != "strategy"}


@pytest.mark.parametrize(
    ("key", "value", "frozen"),
    [
        ("costs.baseline_bps", 3.0, 2.0),
        ("costs.grid_bps", [0.0, 2.0, 5.0], [0.0, 2.0, 5.0, 7.5, 10.0, 15.0]),
        ("costs.book_size", 1.0e7, 20000000.0),
        ("costs.borrow_ann", 0.01, 0.005),
        ("costs.impact_eta", 0.2, 0.1),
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
    assert _load_doc(exp_dir, _set(doc, "walk_forward.warmup_days", 300)).walk_forward.warmup_days == 300


# --- flags (plan R2) and the executor -------------------------------------------------------------------------------


def test_flags_match_r2(built):
    """notes-p5 §7.6: every package-C sleeve is flagged (the REFs inherit B's flags); the forensics, the fold table and
    the leaderboard are tuned tables, through their era and stall-fold columns."""
    _, _, res = built("nb_pf_crafted")
    tuned = res.extras["oos_tuned"]
    assert set(tuned) == {"sleeves", "tables", "columns"}
    assert list(tuned["sleeves"]) == list(PORTS)
    assert all(isinstance(why, str) and why.strip() for why in tuned["sleeves"].values())
    assert set(tuned["tables"]) == TUNED_TABLES and tuned["columns"] == TUNED_COLUMNS
    for col in TUNED_COLUMNS:
        assert any(col in res.extras[t].columns for t in tuned["tables"]), col
    assert "oos_selected" not in res.extras  # the notebook picks nothing on the OOS period


def test_qam_portfolio_run(built, qam_nb_role_runs, tmp_path):
    """`qam portfolio` on the shipped experiment (models pointed at the fabricated runs): the executor reads the PIT
    inputs, writes the notebook's tables, the oos_tuned column and block, and re-simulates every sleeve at the frozen
    costs to the notebook's R6_BT2 series."""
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
    assert set(lb.loc[lb["oos_tuned"], "Strategy"]) == set(PORTS)
    assert set(lb["Strategy"]) == set(res.sleeves) | {pf.BENCH_NAME}
    ev = json.loads((out / "extras.json").read_text())["evaluation"]
    assert list(ev["oos_tuned"]["sleeves"]) == list(PORTS) and ev["origin"] == "qam"
    assert set(ev["oos_tuned"]["tables"]) == TUNED_TABLES and ev["oos_tuned"]["columns"] == TUNED_COLUMNS
    assert ev["reference"] == "REF_P3C_Flagship_HierDP"
    for stem in (*TABLES, "ladder"):
        _frame_eq(pd.read_parquet(out / "tables" / f"{stem}.parquet"), res.extras[stem], stem)
    nav = pd.read_parquet(out / "tables" / "nav5.parquet")
    want = res.extras["nav5"]
    pd.testing.assert_frame_equal(nav.drop(columns="date"), want.drop(columns="date"), check_exact=True)
    assert (nav["date"].to_numpy() == want["date"].to_numpy()).all()  # parquet keeps the dates, not their unit
    pnl = pd.read_parquet(out / "pnl.parquet")
    bt2 = run.tables(inp).R6_BT2
    for name in PORTS:
        assert_bitexact(pnl.loc[pnl["sleeve"] == name, "net"].to_numpy(), bt2[name]["net"].to_numpy(), name)


def test_layout_helper_sanity():
    """The imported layout helper tells C from F order (the book comparisons above rely on it)."""
    a = np.zeros((3, 2))
    assert _layout(a) == (True, False) and _layout(np.asfortranarray(a)) == (False, True)
    assert pca_mod.REF_P3C == "REF_P3C_Flagship_HierDP"
