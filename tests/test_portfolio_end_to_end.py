"""`qam portfolio` end to end (plan Task 11): the Simulator executor, the portfolio experiment schema and the shipped
experiments.

Parity: `qam portfolio` runs through the CLI on fabricated train runs that carry the oracle's predictions (plan Q12),
in a fresh runs root that links them in; every output is read back from the run dir and compared with v27's
`run_portfolio_suite` / `run_cost_resilient` bit for bit: the leaderboard unrounded and rounded (in v27's order), every
table, every sleeve's 13 simulator series (pnl.parquet) and weights (weights/<strategy>.parquet). One slow test runs
the whole chain through the CLI: `qam data` and `qam train` for each role, then `qam portfolio`.
"""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
import torch
import yaml
from polars.testing import assert_frame_equal as pl_assert_frame_equal

from qam import cli
from qam.common import config as cfg
from qam.common.config import PACKAGE_ROOT, load_experiment
from qam.common.errors import ConfigError
from qam.portfolio import performance as pf
from qam.portfolio.experiment import PortfolioExperiment
from qam.portfolio.simulator import BT_SERIES, FINANCING_SPREAD_ANN, Simulator
from qam.portfolio.strategies.cost_resilient import COST_GRID_EXT
from tests.oracle.parity import PARITY_THREADS, PORTFOLIO_CONFIGS, TRAIN_CONFIGS, assert_bitexact, train_overrides
from tests.qam_model_env import THREADS_BEFORE_FIT, experiment, set_env, write_experiment

SHIPPED = PACKAGE_ROOT / "portfolio" / "experiments"
ORACLE_CONFIG = Path(__file__).resolve().parents[1] / "oracles" / "v27_a5ad0d9" / "config" / "v27.yaml"
SHIPPED_NAMES = ("v27_suite", "cost_resilient", "turnover_control")
OOS_PREFIXES = ("G_HierBest", "G_ScoreBest", "G_DynBest")  # the G bases v27 picks by OOS Sharpe (plan Q2)
SUITE_EXTRA_TABLES = (
    "tab05_methodB_score_vs_construction_decomposition",
    "tab05_dynamic_persistence_precheck",
    "tab10_ablation_study",
)
CR_TABLES = (
    "tab01_signal_persistence_and_decay",
    "tab02_master_leaderboard",
    "tab03_significance_vs_v27_baselines",
    "tab04_cost_sensitivity_grid",
    "tab05_fold_stability_net2_and_net5",
    "tab06_ff6_attribution_and_sectors",
    "tab07_ablation_and_pareto_frontier",
)


# --- helpers ---


def _shipped(name: str) -> dict:
    return yaml.safe_load((SHIPPED / f"{name}.yaml").read_text())


def _v27_yaml() -> dict:
    return yaml.safe_load(ORACLE_CONFIG.read_text())  # the synth overrides leave portfolio/risk alone


def _on_roles(doc: dict, experiments: dict[str, str]) -> dict:
    """A shipped portfolio experiment pointed at other train experiments, role by role."""
    return {**doc, "models": {role: experiments[role] for role in doc["models"]}}


def _write(exp_dir: Path, name: str, doc: dict) -> None:
    (exp_dir / f"{name}.yaml").write_text(yaml.safe_dump(doc, default_flow_style=False, sort_keys=False))


def _run_portfolio(root: Path, rr, name: str, doc: dict) -> Path:
    """`qam portfolio <name>` through the CLI in a fresh runs root under `root` that links the role runs' train runs
    in (the shared role runs stay read only); returns the portfolio run dir."""
    root.mkdir(parents=True, exist_ok=True)
    train = root / "runs" / "train"
    train.mkdir(parents=True)
    for run in rr.runs.values():
        (train / run.name).symlink_to(run, target_is_directory=True)
    with pytest.MonkeyPatch.context() as mp:
        exp_dir = set_env(mp, root, rr.warehouse)
        mp.setenv("QAM_DATA_ROOT", str(rr.root / "data"))  # the role runs' tables, read only
        _write(exp_dir, name, doc)
        assert cli.main(["portfolio", name]) == 0
    (run,) = (root / "runs" / "portfolio").iterdir()
    return run


def _strict_json(path: Path) -> dict:
    def refuse(token: str):
        raise AssertionError(f"{path.name} holds the non-strict JSON constant {token}")

    return json.loads(path.read_text(), parse_constant=refuse)


def _assert_pd(ours: pd.DataFrame, want: pd.DataFrame, what: str) -> None:
    pd.testing.assert_frame_equal(ours, want, check_exact=True, obj=what)
    for col in want.columns:
        if want[col].dtype.kind == "f":
            assert_bitexact(ours[col].to_numpy(), want[col].to_numpy(), f"{what}.{col}")


def _assert_table(run: Path, name: str, want: pd.DataFrame | pl.DataFrame) -> None:
    ours = pd.read_parquet(run / "tables" / f"{name}.parquet")
    if isinstance(want, pl.DataFrame):  # v27 wrote it from row dicts with polars
        pl_assert_frame_equal(pl.from_pandas(ours, nan_to_null=False), want, check_exact=True)
    else:
        _assert_pd(ours, want, name)


def _assert_pnl_and_weights(run: Path, strategy: str, oracle_npz: Path, bt_key: str, names: list[str], bundle: dict):
    """Every sleeve's 13 series (pnl.parquet) and weights (weights/<strategy>.parquet, long and sparse: the nonzero
    cells) against the oracle's, on the bundle's dates and ids."""
    dates, ids = pd.DatetimeIndex(bundle["dates"]), np.asarray(bundle["security_ids"])
    pnl = pl.read_parquet(run / "pnl.parquet")
    assert pnl.columns == ["sleeve", "date", *BT_SERIES] and pnl["date"].dtype == pl.Date
    weights = pl.read_parquet(run / "weights" / f"{strategy}.parquet")
    assert weights.columns == ["sleeve", "date", "security_id", "weight"]
    assert weights["weight"].dtype == pl.Float64 and not (weights["weight"] == 0.0).any()  # sparse: no zero cells
    pnl_by, w_by = pnl.partition_by("sleeve", as_dict=True), weights.partition_by("sleeve", as_dict=True)
    want_dates = dates.to_numpy().astype("datetime64[D]")
    with np.load(oracle_npz) as npz:
        for name in names:
            mine = pnl_by[(name,)]
            assert np.array_equal(mine["date"].to_numpy(), want_dates), name
            for series in BT_SERIES:
                assert_bitexact(mine[series].to_numpy(), npz[f"{bt_key}.{name}.{series}"], f"{name}.{series}")
            want_W = np.asarray(npz[f"W.{name}"], dtype=np.float64)
            W = np.zeros(want_W.shape)
            cells = w_by.get((name,))
            if cells is not None:
                r = np.searchsorted(want_dates, cells["date"].to_numpy())
                c = np.searchsorted(ids, cells["security_id"].to_numpy())
                W[r, c] = cells["weight"].to_numpy()
            assert_bitexact(W, np.where(want_W == 0.0, 0.0, want_W), f"W.{name}")


# --- the shipped experiments and the schema ---


@pytest.mark.parametrize("name", SHIPPED_NAMES)
def test_shipped_portfolio_experiments_validate(name):
    text = (SHIPPED / f"{name}.yaml").read_text()
    assert "{" not in text and "[" not in text, "block style only"
    exp, resolved = load_experiment("portfolio", name, Simulator.Config)
    assert isinstance(exp, PortfolioExperiment) and exp.strategy.name == name
    assert resolved == exp.model_dump(mode="json")
    v27 = _v27_yaml()
    if name in ("v27_suite", "cost_resilient"):
        # v27's own values: the frozen recipes run only at them, the rest is what v27.yaml gives.
        pfc = v27["portfolio"]
        assert exp.models == {"raw_t1": "v27_raw_t1", "risk_t1": "v27_risk_t1", "risk_t5": "v27_risk_t5"}
        assert (exp.walk_forward.warmup_days, exp.walk_forward.purge_days) == (pfc["warmup_days"], pfc["purge_days"])
        c = exp.costs
        assert (c.baseline_bps, c.book_size, c.borrow_ann, c.impact_eta) == (
            pfc["baseline_cost_bps"], pfc["book_size"], pfc["short_borrow_ann"], pfc["impact_coeff"],
        )  # fmt: skip
        assert c.financing_spread_ann == FINANCING_SPREAD_ANN
        assert c.grid_bps == (tuple(pfc["cost_grid_bps"]) if name == "v27_suite" else COST_GRID_EXT)
    if name == "v27_suite":
        risk = v27["risk"]
        overlay = exp.strategy.params["overlay"]
        assert overlay["vol_scale"] == {"min": risk["vol_scale_min"], "max": risk["vol_scale_max"]}
        for key in ("target_vol", "max_gross", "max_single_w", "max_abs_beta", "max_sector_net", "max_adv_frac"):
            assert overlay[key] == risk[key], key
        assert exp.strategy.params["hold_days"] == v27["portfolio"]["hold_days"]


@pytest.fixture
def portfolio_dir(tmp_path, monkeypatch):
    exp_dir = set_env(monkeypatch, tmp_path)
    return exp_dir


def _load(exp_dir: Path, doc: dict) -> PortfolioExperiment:
    _write(exp_dir, "probe", doc)
    return load_experiment("portfolio", "probe", PortfolioExperiment)[0]


def _set(doc: dict, dotted: str, value) -> dict:
    out = json.loads(json.dumps(doc))
    *path, last = dotted.split(".")
    node = out
    for key in path:
        node = node[key]
    node[last] = value
    return out


FROZEN_CASES = [
    # (strategy, key, a value v27 does not run, the frozen value the error names)
    ("v27_suite", "costs.book_size", 1.0e7, 20000000.0),
    ("v27_suite", "costs.borrow_ann", 0.01, 0.005),
    ("v27_suite", "costs.impact_eta", 0.2, 0.1),
    ("v27_suite", "costs.financing_spread_ann", 0.01, 0.005),
    ("cost_resilient", "costs.baseline_bps", 3.0, 2.0),
    ("cost_resilient", "costs.book_size", 1.0e7, 20000000.0),
    ("cost_resilient", "costs.borrow_ann", 0.01, 0.005),
    ("cost_resilient", "costs.impact_eta", 0.2, 0.1),
    ("cost_resilient", "costs.financing_spread_ann", 0.0, 0.005),
    ("cost_resilient", "costs.grid_bps", [0.0, 2.0, 5.0], list(COST_GRID_EXT)),
    ("turnover_control", "costs.financing_spread_ann", 0.01, 0.005),
]


@pytest.mark.parametrize(("strategy", "key", "value", "frozen"), FROZEN_CASES)
def test_frozen_values_rejected(portfolio_dir, strategy, key, value, frozen):
    """Review Focus 4: a value v27 hard-codes (plan Q9) is refused at load, naming the key and the frozen value."""
    doc = _shipped(strategy)
    _load(portfolio_dir, doc)  # the shipped values pass
    with pytest.raises(ConfigError) as err:
        _load(portfolio_dir, _set(doc, key, value))
    msg = str(err.value)
    assert key in msg and str(frozen) in msg and "frozen" in msg, msg


def test_cost_resilient_p3c_walk_forward_is_not_a_key(portfolio_dir):
    """P3C walks forward 252 / 6 rows whatever `walk_forward` says (CRP:578-718); no YAML key reaches it."""
    doc = _shipped("cost_resilient")
    for params in ({"p3c_warmup": 300}, {"warmup": 300}):
        with pytest.raises(ConfigError) as err:
            _load(portfolio_dir, _set(doc, "strategy.params", params))
        assert "252" in str(err.value) and "frozen" in str(err.value), str(err.value)
    # walk_forward itself is v27's YAML value (F's schedules and the tables' OOS slice read it): accepted.
    exp = _load(portfolio_dir, _set(doc, "walk_forward.warmup_days", 300))
    assert exp.walk_forward.warmup_days == 300


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda d: {**d, "models": {k: v for k, v in d["models"].items() if k != "risk_t5"}}, "missing.*risk_t5"),
        (lambda d: {**d, "models": {**d["models"], "extra": "x"}}, "extra.*extra"),
        (lambda d: _set(d, "strategy.params.overlay.max_gross", -1.0), "max_gross"),
        (lambda d: _set(d, "strategy.params.hold_days", 0), "hold_days"),
        (lambda d: _set(d, "walk_forward.purge_days", -1), "purge_days"),
        (lambda d: _set(d, "costs.grid_bps", []), "grid_bps"),
        (lambda d: _set(d, "costs.unknown", 1.0), "unknown"),
        (lambda d: _set(d, "models.raw_t1", {"run_id": "x", "extra": 1}), "raw_t1"),
    ],
)
def test_experiment_checked_at_load(portfolio_dir, change, match):
    """Roles against the strategy's ROLES, its params (built once at load) and the fixed sections: ConfigError
    before any run starts."""
    with pytest.raises(ConfigError, match=match):
        _load(portfolio_dir, change(_shipped("v27_suite")))


def test_models_take_a_run_id(portfolio_dir):
    exp = _load(portfolio_dir, _set(_shipped("v27_suite"), "models.raw_t1", {"run_id": "20261130T000000Z_x_abcdef"}))
    assert exp.model_dump(mode="json")["models"]["raw_t1"] == {"run_id": "20261130T000000Z_x_abcdef"}
    assert exp.role_models()["raw_t1"] == {"run_id": "20261130T000000Z_x_abcdef"}


@pytest.mark.parametrize(
    ("strategy", "grid", "label"),
    [("v27_suite", [0.0, 2.0, 2.5], "Sh_2bps"), ("turnover_control", [0.0, 2.2, 2.24], "Sh_2.2bps")],
)
def test_colliding_cost_grid_rejected(portfolio_dir, strategy, grid, label):
    """Two grid costs with one column label would overwrite a column of the cost tables: refused at load. v27_suite
    keeps v27's int(bps) labels (its tab08 is v27's own), so 2.0 and 2.5 collide there; qam's own tables tag a cost
    as v27's CR tab04 does, so they do not collide for turnover_control."""
    with pytest.raises(ConfigError) as err:
        _load(portfolio_dir, _set(_shipped(strategy), "costs.grid_bps", grid))
    assert label in str(err.value) and "grid_bps" in str(err.value), str(err.value)
    exp = _load(portfolio_dir, _set(_shipped("turnover_control"), "costs.grid_bps", [0.0, 2.0, 2.5, 7.5]))
    assert exp.costs.grid_bps == (0.0, 2.0, 2.5, 7.5)


def test_recipe_note_only_on_param_errors(portfolio_dir):
    """The frozen-recipe note (plan Q9) goes with errors on frozen keys or on the recipe's params, not with an error
    on a value the experiment may set: v27_suite's overlay is read from its YAML, as v27 reads it. (The message
    holds the experiment's path, so the check looks for the note's own words.)"""
    doc = _shipped("v27_suite")
    overlay = {**doc["strategy"]["params"]["overlay"], "max_gros": 2.0}
    with pytest.raises(ConfigError) as err:
        _load(portfolio_dir, _set(doc, "strategy.params.overlay", overlay))
    assert "max_gros" in str(err.value) and "frozen" not in str(err.value).split(": ", 1)[1], str(err.value)
    with pytest.raises(ConfigError) as err:
        _load(portfolio_dir, _set(doc, "strategy.params.hold_days", 0))
    assert "hold_days" in str(err.value) and "frozen" not in str(err.value).split(": ", 1)[1], str(err.value)
    with pytest.raises(ConfigError) as err:  # a param the recipe does not take: the note says what is frozen
        _load(portfolio_dir, _set(doc, "strategy.params.lambda_grid", [1.0]))
    assert "lambda_grid" in str(err.value) and "frozen v27 recipe" in str(err.value), str(err.value)


def _cli_on_roles(root: Path, rr, name: str, doc: dict, warehouse: Path) -> int:
    """`qam portfolio <name>` through the CLI in a fresh runs root that links the role runs in, the warehouse set to
    `warehouse`; returns the exit code."""
    train = root / "runs" / "train"
    train.mkdir(parents=True)
    for r in rr.runs.values():
        (train / r.name).symlink_to(r, target_is_directory=True)
    with pytest.MonkeyPatch.context() as mp:
        exp_dir = set_env(mp, root, warehouse)
        mp.setenv("QAM_DATA_ROOT", str(rr.root / "data"))
        _write(exp_dir, name, doc)
        return cli.main(["portfolio", name])


def test_other_warehouse_leaves_no_run(qam_role_runs, tmp_path, caplog):
    """FF6, rf and sectors must come from the warehouse the roles' tables were built from: another file (here the
    same bytes with another mtime) is a ConfigError naming both identities, before the run starts."""
    rr = qam_role_runs("portfolio_crafted")
    st = rr.warehouse.stat()
    other = tmp_path / "other.duckdb"
    shutil.copyfile(rr.warehouse, other)
    os.utime(other, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    doc = _on_roles(_shipped("turnover_control"), rr.experiments)
    assert _cli_on_roles(tmp_path, rr, "otherwh", doc, other) == 1
    recorded = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    assert str(recorded) in caplog.text and str({**recorded, "mtime_ns": st.st_mtime_ns + 1_000_000_000}) in caplog.text
    assert not (tmp_path / "runs" / "portfolio").exists()


def test_warmup_beyond_the_dates_leaves_no_run(qam_role_runs, oracle_portfolio, tmp_path, caplog):
    """walk_forward.warmup_days must leave OOS rows: warmup_days >= the bundle's dates is a ConfigError naming both,
    before the run starts (it used to fail on an empty OOS slice after the whole build)."""
    rr = qam_role_runs("portfolio_crafted")
    n = len(pd.read_pickle(oracle_portfolio("portfolio_crafted").suite / "bundle.pkl")["dates"])
    doc = _set(_on_roles(_shipped("turnover_control"), rr.experiments), "walk_forward.warmup_days", n)
    assert _cli_on_roles(tmp_path, rr, "longwarmup", doc, rr.warehouse) == 1
    assert f"warmup_days {n}" in caplog.text and f"{n} dates" in caplog.text, caplog.text
    assert not (tmp_path / "runs" / "portfolio").exists()
    from qam.portfolio.inputs import check_warmup

    check_warmup(n - 1, n)  # one OOS row is enough for the check


# --- the executor against the oracle ---


@pytest.fixture(scope="module")
def portfolio_runs(qam_role_runs, tmp_path_factory):
    """portfolio_runs(strategy, config_id) -> run dir of the shipped experiment on the config's role runs, once each."""
    cache: dict = {}

    def get(strategy: str, config_id: str) -> Path:
        key = (strategy, config_id)
        if key not in cache:
            rr = qam_role_runs(config_id)
            root = tmp_path_factory.mktemp(f"pf_{strategy}_{config_id}")
            cache[key] = _run_portfolio(root, rr, f"pf_{strategy}", _on_roles(_shipped(strategy), rr.experiments))
        return cache[key]

    return get


def _check_meta(run: Path, rr) -> dict:
    meta = _strict_json(run / "meta.json")
    assert meta["task"] == "portfolio" and meta["status"] == "done"
    ids = {role: path.name for role, path in rr.runs.items()}
    assert meta["models"] == ids and meta["inputs"] == list(ids.values())
    docs = {role: json.loads((path / "model.json").read_text()) for role, path in rr.runs.items()}
    st = rr.warehouse.stat()
    assert meta["data"] == {
        "period": docs["raw_t1"]["period"],
        "tables": docs["raw_t1"]["tables"],
        # The warehouse FF6, rf and sectors were read from, the one the tables were built from (their manifests).
        "warehouse": {"path": str(rr.warehouse), "identity": {"size": st.st_size, "mtime_ns": st.st_mtime_ns}},
    }
    assert meta["env"]["numpy"] == np.__version__
    return meta


def _check_leaderboard(run: Path, unrounded: pd.DataFrame, rounded: pd.DataFrame, oos: set[str]) -> pd.DataFrame:
    """leaderboard.parquet: v27's rows unrounded, in v27's leaderboard order, plus the oos_selected flag (`oos`: every
    row picked on the OOS period, the best individual included); the rounded table (v27's tab08) under tables/."""
    lb = pd.read_parquet(run / "leaderboard.parquet")
    assert list(lb.columns) == [*unrounded.columns, "oos_selected"]
    assert list(lb["Strategy"]) == list(rounded["Strategy"])  # v27's order: sorted on the rounded Net2 Sharpe
    want = unrounded.set_index("Strategy").loc[list(rounded["Strategy"])].reset_index()
    _assert_pd(lb.drop(columns="oos_selected"), want, "leaderboard unrounded")
    assert set(lb.loc[lb["oos_selected"], "Strategy"]) == oos
    csv = pd.read_csv(run / "leaderboard.csv")
    assert list(csv["Strategy"]) == list(rounded["Strategy"]) and "oos_selected" in csv.columns
    _assert_table(run, "tab08_master_leaderboard", rounded)
    return lb


@pytest.mark.parametrize("config_id", ["portfolio_wide", "portfolio_crafted"])
def test_qam_portfolio_v27_suite_vs_oracle(portfolio_runs, qam_role_runs, oracle_portfolio, config_id):
    run, rr = portfolio_runs("v27_suite", config_id), qam_role_runs(config_id)
    suite = oracle_portfolio(config_id).suite
    meta, frames, tables = (
        json.loads((suite / "meta.json").read_text()),
        pd.read_pickle(suite / "frames.pkl"),
        pd.read_pickle(suite / "tables.pkl"),
    )
    _check_meta(run, rr)
    extras = _strict_json(run / "extras.json")
    assert extras["ortho_cols"] == meta["ortho_cols"]
    assert extras["picks"] == {prefix: base for prefix, base in meta["picks"].items()}
    assert extras["flagship"] == meta["flagship"]
    # One shape (T11r1): evaluation.oos_selected.sleeves is the only list of the strategy's OOS-picked sleeves.
    assert "oos_selected" not in extras
    sleeves = extras["evaluation"]["oos_selected"]["sleeves"]
    assert sleeves == [e["name"] for e in meta["ensembles"] if e["name"].startswith(OOS_PREFIXES)]
    oos = set(sleeves)
    assert len(oos) == 18 and meta["flagship"] in oos  # 3 OOS-picked bases x 6 overlays
    ev = extras["evaluation"]
    assert ev["best_individual"] == meta["eval"]["best_ind_id"] and ev["reference"] == meta["eval"]["ew_24_name"]
    assert ev["best_overall"] == meta["eval"]["best_overall"]
    for group, key in (
        ("Method_F_Hierarchical", "best_hier"),
        ("Method_E_Dynamic", "best_dyn"),
        ("Method_G_RiskOverlay", "best_overlay"),
    ):
        assert ev["best_by_group"][group] == meta["eval"][key]

    # Plan Q2: the best individual is picked on the OOS rows too; its row is flagged, and the run says which columns
    # and tables are relative to it.
    best = meta["eval"]["best_ind_id"]
    assert ev["origin"] == "v27"
    sig_tables = [
        "tab08_top_ensemble_significance", "tab08_cost_sensitivity", "tab08_fold_stability",
        "tab08_factor_attribution_ff6", "tab08_sector_exposure",
    ]  # fmt: skip
    assert ev["oos_selected"] == {
        "sleeves": sleeves,
        "best_individual": best,
        "columns": ["IR_vs_BestInd"],
        "tables": sig_tables,
        "picks": ["best_individual", "top_names", "best_overall", "best_by_group"],
    }
    assert _strict_json(run / "meta.json")["evaluation"]["origin"] == "v27"
    lb = _check_leaderboard(run, frames["metrics_rows_unrounded"], frames["leaderboard"], oos | {best})
    assert len(lb) == len(meta["candidates"]) + len(meta["ensembles"]) + 1
    if config_id == "portfolio_wide":
        assert len(lb) == 112
    _assert_table(run, "tab08_top_ensemble_significance", frames["sig"])
    _assert_table(run, "tab08_cost_sensitivity", frames["cost"])
    _assert_table(run, "tab08_fold_stability", frames["folds"])
    _assert_table(run, "tab08_factor_attribution_ff6", frames["ff6"])
    _assert_table(run, "tab08_sector_exposure", tables["tab08_sector_exposure.csv"])
    _assert_table(run, "tab08_allocation_weights_summary", tables["tab08_allocation_weights_summary.csv"])
    _assert_table(run, SUITE_EXTRA_TABLES[0], frames["method_b_table"])
    for name in SUITE_EXTRA_TABLES[1:]:
        _assert_table(run, name, tables[f"{name}.csv"])
    # The grid over every sleeve: v27's top-name rows are a subset of it.
    grid = pd.read_parquet(run / "tables" / "cost_grid_all_sleeves.parquet")
    assert list(grid["Strategy"]) == [*meta["candidates"], *(e["name"] for e in meta["ensembles"])]
    top = grid.set_index("Strategy").loc[frames["cost"]["Strategy"]].reset_index()
    _assert_pd(top, frames["cost"], "cost grid (top names)")

    bundle = pd.read_pickle(suite / "bundle.pkl")
    names = [*meta["candidates"], *(e["name"] for e in meta["ensembles"])]
    assert pl.read_parquet(run / "pnl.parquet")["sleeve"].unique(maintain_order=True).to_list() == names
    _assert_pnl_and_weights(run, "v27_suite", suite / "candidates.npz", "bt", names[:24], bundle)
    _assert_pnl_and_weights(run, "v27_suite", suite / "ensembles.npz", "bt", names[24:], bundle)
    plots = sorted(p.name for p in (run / "plots").iterdir())
    assert plots and all(p.endswith(".parquet") for p in plots)
    assert "plots/" in (run / "run.log").read_text()


@pytest.mark.parametrize("config_id", ["portfolio_wide", "portfolio_crafted"])
def test_qam_portfolio_cost_resilient_vs_oracle(portfolio_runs, qam_role_runs, oracle_portfolio, config_id):
    run, rr = portfolio_runs("cost_resilient", config_id), qam_role_runs(config_id)
    oracle = oracle_portfolio(config_id)
    out = oracle.cr
    meta, tables = json.loads((out / "meta.json").read_text()), pd.read_pickle(out / "tables.pkl")
    _check_meta(run, rr)
    names = [e["name"] for e in meta["entries"]]
    # Every CR entry's 2 bp backtest is the baseline simulation the executor writes (plan Q9 pins the costs).
    assert pl.read_parquet(run / "pnl.parquet")["sleeve"].unique(maintain_order=True).to_list() == names
    bundle = pd.read_pickle(oracle.suite / "bundle.pkl")
    _assert_pnl_and_weights(run, "cost_resilient", out / "entries.npz", "bt2", names, bundle)
    for file in CR_TABLES:  # rounded, as v27 writes them (the strategy's tests compare the unrounded ones)
        _assert_table(run, file, tables[f"{file}.csv"])
    extras = _strict_json(run / "extras.json")
    assert extras["finalists"] and set(extras["finalists"]) <= set(names)
    lb = pd.read_parquet(run / "leaderboard.parquet")
    ev = extras["evaluation"]
    assert len(lb) == len(names) + 1 and set(lb.loc[lb["oos_selected"], "Strategy"]) == {ev["best_individual"]}
    assert ev["reference"] == "v27_A1_EW_All24"
    # The executor's tab08 tables and leaderboard are qam's evaluation here; CR's v27 tables are tab01-tab07.
    assert ev["origin"] == "qam" and "no v27 counterpart" in ev["origin_note"]
    assert _strict_json(run / "meta.json")["evaluation"]["origin"] == "qam"
    # qam-origin grid tables: one column per grid cost, tagged as CR's own tab04 tags it (7.5 bps -> Sh_7.5bps).
    sh = [f"Sh_{tag}bps" for tag in ("0", "2", "5", "7.5", "10", "15")]
    assert [c for c in tables["tab04_cost_sensitivity_grid.csv"].columns if c.startswith("Sh_")] == sh
    for table in ("cost_grid_all_sleeves", "tab08_cost_sensitivity"):
        cols = pd.read_parquet(run / "tables" / f"{table}.parquet").columns
        assert [c for c in cols if c.startswith("Sh_")] == sh, table
        assert [c for c in cols if c.startswith("AllInSh_")] == ["AllInSh_2bps", "AllInSh_5bps"], table


def test_turnover_control_runs(portfolio_runs, qam_role_runs):
    rr = qam_role_runs("portfolio_crafted")
    run = portfolio_runs("turnover_control", "portfolio_crafted")
    _check_meta(run, rr)
    doc = _shipped("turnover_control")
    roles, schemes = doc["strategy"]["params"]["roles"], doc["strategy"]["params"]["schemes"]
    names = [f"{r}__{s}_{k}" for r in roles for s in schemes for k in ("RAW", "DECAY")]
    lb = pd.read_parquet(run / "leaderboard.parquet")
    assert set(lb["Strategy"]) == {*names, pf.BENCH_NAME}
    assert set(lb["Group"]) == {"TurnoverControl_RAW", "TurnoverControl_DECAY", pf.BENCH_GROUP}
    best = _strict_json(run / "extras.json")["evaluation"]["best_individual"]
    assert set(lb.loc[lb["oos_selected"], "Strategy"]) == {best}  # the OOS-picked IR_vs_BestInd reference (Q2)
    stats = pd.read_parquet(run / "tables" / "brain_stats.parquet")
    assert list(stats.index) == names and stats.index.name == "sleeve"
    yearly = pd.read_parquet(run / "tables" / "brain_stats_yearly.parquet")
    assert yearly.index.names == ["sleeve", "Year"]
    pnl = pl.read_parquet(run / "pnl.parquet")
    assert pnl["sleeve"].unique(maintain_order=True).to_list() == names
    # The DECAY books trade less than the RAW ones, the point of the controls.
    turn = lb.set_index("Strategy")["DailyTurn(%)"]
    for r in roles:
        for s in schemes:
            assert turn[f"{r}__{s}_DECAY"] < turn[f"{r}__{s}_RAW"]
    extras = _strict_json(run / "extras.json")
    assert "tab08_top_ensemble_significance" not in {p.stem for p in (run / "tables").iterdir()}
    assert extras["evaluation"]["reference"] is None and extras["evaluation"]["origin"] == "qam"
    assert "tab08_top_ensemble_significance" not in extras["evaluation"]["oos_selected"]["tables"]


def test_missing_warehouse_leaves_no_run(qam_role_runs, tmp_path, caplog):
    """Plan Q8: no warehouse is a ConfigError before the run starts (v27 silently used zero factors)."""
    rr = qam_role_runs("portfolio_crafted")
    train = tmp_path / "runs" / "train"
    train.mkdir(parents=True)
    for r in rr.runs.values():
        (train / r.name).symlink_to(r, target_is_directory=True)
    with pytest.MonkeyPatch.context() as mp:
        exp_dir = set_env(mp, tmp_path)  # QAM_WAREHOUSE -> a file that does not exist
        mp.setenv("QAM_DATA_ROOT", str(rr.root / "data"))
        _write(exp_dir, "nowh", _on_roles(_shipped("turnover_control"), rr.experiments))
        assert cli.main(["portfolio", "nowh"]) == 1
    assert "QAM_WAREHOUSE" in caplog.text and "is missing" in caplog.text
    assert not (tmp_path / "runs" / "portfolio").exists()


def test_meta_names_the_runs_the_inputs_read(qam_role_runs, tmp_path, monkeypatch):
    """The role runs are resolved once: when a newer train run of a role finishes between the pre-run check and the
    reading of the inputs, meta.json still names the runs whose predictions were read (and the inputs read those)."""
    from qam.portfolio import inputs as inputs_mod

    rr = qam_role_runs("portfolio_crafted")
    real_latest = inputs_mod.latest_done
    calls: dict[str, int] = {}

    def latest_then_newer(task: str, experiment: str) -> Path:
        calls[experiment] = calls.get(experiment, 0) + 1
        run = real_latest(task, experiment)
        if calls[experiment] == 1:
            return run
        newer = run.with_name(f"{run.name}_newer")  # a later done run of the same experiment
        if not newer.exists():
            shutil.copytree(run, newer)
        return newer

    read: dict[str, str] = {}
    real_load = inputs_mod.load_inputs

    def spy_load(*a, **k):
        inp = real_load(*a, **k)
        read.update(inp.role_runs)
        return inp

    monkeypatch.setattr(inputs_mod, "latest_done", latest_then_newer)
    monkeypatch.setattr(inputs_mod, "load_inputs", spy_load)
    run = _run_portfolio(tmp_path, rr, "pf_provenance", _on_roles(_shipped("turnover_control"), rr.experiments))
    meta = _strict_json(run / "meta.json")
    assert read == meta["models"] == {role: p.name for role, p in rr.runs.items()}
    assert all(n == 1 for n in calls.values()), calls  # each role's experiment looked up once


# --- the one full chain (plan Q12) ---


@pytest.mark.slow
def test_cli_chain_data_train3_portfolio(request, tmp_path, oracle_portfolio):
    """`qam data` and `qam train` for each role of portfolio_wide, then `qam portfolio v27_suite`, all through the
    CLI: the leaderboard and the PnL equal v27's portfolio stage run on v27's own trainings."""
    cfg_wide = PORTFOLIO_CONFIGS["portfolio_wide"]
    warehouse = request.getfixturevalue(cfg_wide.warehouse)
    names = {role: f"chain_{role}" for role in cfg_wide.roles}
    before = torch.get_num_threads()
    with pytest.MonkeyPatch.context() as mp:
        exp_dir = set_env(mp, tmp_path, warehouse)
        mp.setenv("QAM_DEVICE", "cpu")
        mp.setenv("QAM_THREADS", str(PARITY_THREADS))
        try:
            for role, train_id in cfg_wide.roles.items():
                run_cfg = TRAIN_CONFIGS[train_id]
                exp = experiment(train_overrides(train_id), experiment=role, n_seeds=run_cfg.n_seeds)
                write_experiment(exp_dir, names[role], exp)
                torch.set_num_threads(THREADS_BEFORE_FIT)
                assert cli.main(["data", names[role]]) == 0
                assert cli.main(["train", names[role]]) == 0
            _write(exp_dir, "chain_suite", _on_roles(_shipped("v27_suite"), names))
            assert cli.main(["portfolio", "chain_suite"]) == 0
        finally:
            torch.set_num_threads(before)
    (run,) = (tmp_path / "runs" / "portfolio").iterdir()
    suite = oracle_portfolio("portfolio_wide").suite
    meta, frames = json.loads((suite / "meta.json").read_text()), pd.read_pickle(suite / "frames.pkl")
    run_meta = _strict_json(run / "meta.json")
    trains = {
        json.loads((p / "meta.json").read_text())["experiment"]: p.name for p in (tmp_path / "runs" / "train").iterdir()
    }
    assert run_meta["models"] == {role: trains[names[role]] for role in cfg_wide.roles}
    oos = {e["name"] for e in meta["ensembles"] if e["name"].startswith(OOS_PREFIXES)} | {meta["eval"]["best_ind_id"]}
    _check_leaderboard(run, frames["metrics_rows_unrounded"], frames["leaderboard"], oos)
    _assert_table(run, "tab08_top_ensemble_significance", frames["sig"])
    names_all = [*meta["candidates"], *(e["name"] for e in meta["ensembles"])]
    bundle = pd.read_pickle(suite / "bundle.pkl")
    _assert_pnl_and_weights(run, "v27_suite", suite / "ensembles.npz", "bt", names_all[24:], bundle)
