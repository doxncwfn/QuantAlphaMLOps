"""The whole "v27 fixed" chain through the CLI (P5 Task 11; notes-p5 §8.3, last paragraph): `qam data v27pit_<role>`
and `qam train v27pit_<role>` for the three roles, then `qam portfolio v27pit_cost_resilient` and
`qam portfolio v27pit_pca_admm` on the shipped portfolio files, against the notebook's own chain on the same warehouse
(tests/oracle/nb298.py: nb_train, whose predictions feed nb_portfolio through PREDS_MAP).

Compared bit for bit, from the run dirs: each role's predictions, every reported sleeve's book
(weights/<strategy>.parquet), its 2 bp series (pnl.parquet against the notebook's BTS2 / R6_BT2), the 5 bp curves
(nav5 against BTS5 / R6_BT5) and the notebook's tables (rounded, as the run writes them).

The setup (CHAIN) is nb_train3's (nb_aligned data, small model, TRAIN_SUBSAMPLE < K, TAIL_Q 0.15, seeds 1 / 1 / 2)
with three changes, because v27pit_pca_admm needs folds fold_07..fold_09 in the out-of-sample rows (notes-p5 §9.2;
the notebook's cell 22 raises KeyError without them): N_FOLDS 9 and TEST_START 2017-02-01, so the 252 warmup rows end
inside fold_05 and folds 05-09 are out of sample (qam's fold builder needs training rows before fold_01: 36 for
risk_t5); and MAX_EPOCHS 2, since 9 folds triple the trainings (test_train_v27pit runs the selection paths on
nb_train3).
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
import pytest
import torch
import yaml

from qam import cli
from qam.common.config import PACKAGE_ROOT
from qam.model.predictor import PREDICTIONS_FILE
from qam.portfolio.simulator import BT_SERIES
from tests.oracle.nb298 import NB_ROLES, NB_SETUPS, NB_TRAIN3_SEEDS, load_npz, run_nb_stage
from tests.oracle.parity import PARITY_THREADS, assert_bitexact
from tests.qam_model_env import THREADS_BEFORE_FIT, set_env
from tests.qam_nb298 import nb_experiment
from tests.test_strategy_v27pit_cost_resilient import BASE_NAMES, FINAL, Dump, _frame_eq
from tests.test_strategy_v27pit_cost_resilient import TABLES as CR_TABLES
from tests.test_strategy_v27pit_pca_admm import PORTS
from tests.test_strategy_v27pit_pca_admm import TABLES as PCA_TABLES
from tests.test_train_v27pit import _days

pytestmark = pytest.mark.slow

CHAIN = {**NB_SETUPS["nb_train3"].overrides, "TEST_START": "2017-02-01", "N_FOLDS": 9, "MAX_EPOCHS": 2}
SEEDS = NB_TRAIN3_SEEDS
WARMUP = 252  # the shipped walk_forward.warmup_days, the notebook's WARMUP_DAYS
STALL_FOLDS = ("fold_07", "fold_08", "fold_09")  # cell 22's rd["F07"] .. rd["F09"]
NB_BT_SERIES = ("gross", "net", "net_allin", "traded", "gross_exp")  # backtest_weights_daily_full's series
SHIPPED = PACKAGE_ROOT / "portfolio" / "experiments"
# strategy -> (the dump's book group of its non-base sleeves, the 2 bp / 5 bp backtests, the reported sleeves, the
# notebook's tables by CSV stem)
STRATEGIES = {
    "v27pit_cost_resilient": ("final_portfolios", "BTS2", "BTS5", [*BASE_NAMES, *FINAL], CR_TABLES),
    "v27pit_pca_admm": ("r6_ports", "R6_BT2", "R6_BT5", list(PORTS), PCA_TABLES),
}


@dataclass(frozen=True)
class Chain:
    nb_train: Path  # out/nb_train
    nb: Dump  # out/nb_portfolio
    trains: dict[str, Path]  # role -> runs/train/<id>
    portfolios: dict[str, Path]  # strategy -> runs/portfolio/<id>


def _new_run(folder: Path, before: set[Path]) -> Path:
    (run,) = set(folder.iterdir()) - before
    return run


@pytest.fixture(scope="module")
def chain(request, tmp_path_factory) -> Chain:
    warehouse = request.getfixturevalue(NB_SETUPS["nb_train3"].warehouse)
    nb_dir = tmp_path_factory.mktemp("nb_chain")
    nb_train = run_nb_stage(
        "nb_train", nb_dir / "train", {"warehouse": str(warehouse), "overrides": CHAIN, "roles": SEEDS}
    )
    nb_portfolio = run_nb_stage(
        "nb_portfolio",
        nb_dir / "portfolio",
        {"warehouse": str(warehouse), "overrides": CHAIN, "preds_dir": str(nb_train)},
    )
    root = tmp_path_factory.mktemp("qam_chain")
    trains, portfolios = {}, {}
    before_threads = torch.get_num_threads()
    with pytest.MonkeyPatch.context() as mp:
        exp_dir = set_env(mp, root, warehouse)
        mp.setenv("QAM_DEVICE", "cpu")
        mp.setenv("QAM_THREADS", str(PARITY_THREADS))
        train_dir, pf_dir = root / "runs" / "train", root / "runs" / "portfolio"
        try:
            for role in NB_ROLES:
                name = f"v27pit_{role}"  # the shipped portfolio files name these experiments
                exp = nb_experiment(name, {**CHAIN, "N_SEEDS": SEEDS[role]})
                (exp_dir / f"{name}.yaml").write_text(yaml.safe_dump(exp, default_flow_style=False, sort_keys=False))
                torch.set_num_threads(THREADS_BEFORE_FIT)  # `qam train` must apply QAM_THREADS itself
                assert cli.main(["data", name]) == 0
                before = set(train_dir.iterdir()) if train_dir.exists() else set()
                assert cli.main(["train", name]) == 0
                trains[role] = _new_run(train_dir, before)
            for strategy in STRATEGIES:
                shutil.copyfile(SHIPPED / f"{strategy}.yaml", exp_dir / f"{strategy}.yaml")  # verbatim
                before = set(pf_dir.iterdir()) if pf_dir.exists() else set()
                assert cli.main(["portfolio", strategy]) == 0, strategy
                portfolios[strategy] = _new_run(pf_dir, before)
        finally:
            torch.set_num_threads(before_threads)
    return Chain(nb_train, Dump(SimpleNamespace(portfolio=nb_portfolio)), trains, portfolios)


# --- the chain's layout and its predictions ----------------------------------------------------------------------


def test_chain_layout(chain):
    """Both sides train the same nine folds, and the out-of-sample rows (after the 252 warmup rows) hold the stall
    folds, so cell 22 and v27pit_pca_admm run (the point of CHAIN)."""
    for role in NB_ROLES:
        nb_folds = sorted({k.split("__")[0] for k in load_npz(chain.nb_train / f"folds__{role}.npz")})
        doc = json.loads((chain.trains[role] / "model.json").read_text())
        assert doc["folds"] == nb_folds == [f"fold_{i:02d}" for i in range(1, 10)], role
    oos = json.loads((chain.nb.out / "meta.json").read_text())["scalars"]["folds_oos"]
    assert set(STALL_FOLDS) <= set(oos) and "fold_01" not in oos
    for strategy, run in chain.portfolios.items():
        meta = json.loads((run / "meta.json").read_text())
        assert meta["models"] == {role: chain.trains[role].name for role in NB_ROLES}, strategy


@pytest.mark.parametrize("role", NB_ROLES)
def test_predictions(chain, role):
    """What the portfolio stages read: `qam train`'s predictions are run_experiment's (seeds averaged for risk_t5)."""
    nb = pd.read_parquet(chain.nb_train / f"predictions_{role}.parquet")
    ours = pl.read_parquet(chain.trains[role] / PREDICTIONS_FILE)
    assert list(nb.columns) == ours.columns == ["date", "security_id", "score", "label", "fold"]
    assert len(nb) == ours.height > 0
    assert_bitexact(_days(ours["date"].to_numpy(), "qam"), _days(nb["date"].to_numpy(), "notebook"), f"{role} date")
    for column in ("security_id", "score", "label"):
        assert_bitexact(ours[column].to_numpy(), nb[column].to_numpy(), f"{role} {column}")
    assert ours["fold"].to_list() == nb["fold"].tolist()


# --- the two portfolio runs against nb_portfolio -----------------------------------------------------------------


def _dense(cells: pl.DataFrame | None, dates: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """A sleeve's book from weights/<strategy>.parquet's nonzero cells, on the notebook's dates and ids."""
    W = np.zeros((len(dates), len(ids)))
    if cells is not None:
        r = np.searchsorted(dates, cells["date"].to_numpy())
        c = np.searchsorted(ids, cells["security_id"].to_numpy())
        assert np.array_equal(dates[r], cells["date"].to_numpy()) and np.array_equal(ids[c], cells["security_id"])
        W[r, c] = cells["weight"].to_numpy()
    return W


@pytest.mark.parametrize("strategy", list(STRATEGIES))
def test_books_vs_notebook(chain, strategy):
    group, _, _, sleeves, _ = STRATEGIES[strategy]
    nb, run = chain.nb, chain.portfolios[strategy]
    dates = nb.arrays["CTX.dates"].astype("datetime64[D]")
    ids = nb.arrays["CTX.security_ids"].astype(np.int64)
    assert np.all(np.diff(ids) > 0) and np.all(np.diff(dates) > np.timedelta64(0, "D"))
    weights = pl.read_parquet(run / "weights" / f"{strategy}.parquet")
    assert weights["sleeve"].unique(maintain_order=True).to_list() == sleeves
    by = weights.partition_by("sleeve", as_dict=True)
    for name in sleeves:
        want = nb.books[f"W_24__{name}"] if name in BASE_NAMES else nb.book(group, name)
        W = _dense(by.get((name,)), dates, ids)
        assert np.abs(np.nan_to_num(W)).sum() > 0, f"{strategy} {name}: an empty book"
        assert_bitexact(W, np.where(want == 0.0, 0.0, want), f"{strategy} {name}")


@pytest.mark.parametrize("strategy", list(STRATEGIES))
def test_pnl_vs_notebook(chain, strategy):
    """pnl.parquet is the executor's simulation at the frozen 2 bp baseline (ADV, sigma and rf charged): the
    notebook's 2 bp backtest of every sleeve it backtests, on its dates."""
    _, bt2, _, sleeves, _ = STRATEGIES[strategy]
    nb, run = chain.nb, chain.portfolios[strategy]
    pnl = pl.read_parquet(run / "pnl.parquet")
    assert pnl.columns == ["sleeve", "date", *BT_SERIES]
    assert pnl["sleeve"].unique(maintain_order=True).to_list() == sleeves
    dates = nb.arrays["CTX.dates"].astype("datetime64[D]")
    by = pnl.partition_by("sleeve", as_dict=True)
    backtested = [n for n in sleeves if n not in BASE_NAMES]  # the notebook backtests no base sleeve in full
    assert backtested
    for name in backtested:
        ours, want = by[(name,)], nb.frame(f"{bt2}__{name}")
        assert np.array_equal(ours["date"].to_numpy(), dates), name
        assert np.array_equal(want.index.to_numpy().astype("datetime64[D]"), dates), name
        for col in NB_BT_SERIES:
            assert_bitexact(ours[col].to_numpy(), want[col].to_numpy(), f"{strategy} {name}.{col}")


@pytest.mark.parametrize("strategy", list(STRATEGIES))
def test_tables_vs_notebook(chain, strategy):
    """The notebook's tables as the run writes them (rounded, the notebook's row order) and the 5 bp curves of its
    charts (nav5: the notebook's 5 bp net returns compounded from the warmup)."""
    _, _, bt5, _, tables = STRATEGIES[strategy]
    nb, run = chain.nb, chain.portfolios[strategy]
    for stem, df in tables.items():
        _frame_eq(pd.read_parquet(run / "tables" / f"{stem}.parquet"), nb.table("tables_rounded", df), stem)
    nav = pd.read_parquet(run / "tables" / "nav5.parquet")
    oos_dates = nb.arrays["oos_dates"]
    assert nav["Strategy"].nunique() > 0
    for name, rows in nav.groupby("Strategy", sort=False):
        assert np.array_equal(rows["date"].to_numpy().astype("datetime64[D]"), oos_dates.astype("datetime64[D]"))
        r5 = nb.frame(f"{bt5}__{name}")["net"].iloc[WARMUP:]
        assert_bitexact(rows["nav5"].to_numpy(), (1.0 + r5.clip(lower=-0.95)).cumprod().to_numpy(), f"{name} nav5")

