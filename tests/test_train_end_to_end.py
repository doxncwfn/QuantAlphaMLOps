"""`qam train` end to end: `qam data` then `qam train` through the CLI, bit-exact against v27's training stage.

Parity (notes-p2 §8.1): with QAM_DEVICE=cpu and QAM_THREADS=PARITY_THREADS, the train run's predictions.parquet and
gate_alpha.parquet equal v27's (DataFrame.equals and schema), and its history values and every tensor of every
selected state equal what the oracle `train` stage captured. Torch starts at THREADS_BEFORE_FIT threads, so the run
matches only if `qam train` applies QAM_THREADS itself, as a user's would.
"""
import datetime as dt
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
import yaml

from qam import cli
from qam.common import config as cfg
from qam.common.cache import TableStore
from qam.common.config import load_experiment
from qam.common.errors import ConfigError
from qam.common.versions import library_versions
from qam.model.dataloader import TRAINING_SECTIONS, DataLoader
from qam.model.evaluator import METRICS_FILE, PER_DATE_FILE
from qam.model.experiment import ModelExperiment
from qam.model.predictor import GATE_ALPHA_FILE, PREDICTIONS_FILE
from qam.model.trainer import HISTORY_SCHEMA, FoldResult, Trainer, fold_summary
from tests.oracle.parity import PARITY_THREADS, TRAIN_CONFIGS, assert_bitexact, train_overrides
from tests.qam_model_env import THREADS_BEFORE_FIT, experiment, set_env, write_experiment
from tests.test_dataloader import _fake_data_run, _fake_exp

TRAIN_IDS = ("train_wide", "train_degenerate")


@pytest.fixture(autouse=True)
def _restore_threads():
    before = torch.get_num_threads()
    yield
    torch.set_num_threads(before)


@dataclass(frozen=True)
class CliRun:
    name: str
    root: Path
    data_run: Path
    train_run: Path


@pytest.fixture(scope="module")
def cli_trained(request, tmp_path_factory):
    """cli_trained(config_id) -> CliRun: `qam data` then `qam train` for an oracle train config, once per module."""
    cache: dict[str, CliRun] = {}

    def get(config_id: str) -> CliRun:
        if config_id not in cache:
            run = TRAIN_CONFIGS[config_id]
            warehouse = request.getfixturevalue(run.warehouse)
            root = tmp_path_factory.mktemp(f"e2e_{config_id}")
            name = f"e2e_{config_id}"
            before = torch.get_num_threads()
            with pytest.MonkeyPatch.context() as mp:
                exp_dir = set_env(mp, root, warehouse)
                exp = experiment(train_overrides(config_id), experiment=run.experiment, n_seeds=run.n_seeds)
                write_experiment(exp_dir, name, exp)
                mp.setenv("QAM_DEVICE", "cpu")
                mp.setenv("QAM_THREADS", str(PARITY_THREADS))
                torch.set_num_threads(THREADS_BEFORE_FIT)
                try:
                    assert cli.main(["data", name]) == 0
                    assert cli.main(["train", name]) == 0
                finally:
                    torch.set_num_threads(before)
            (data_run,) = (root / "runs" / "data").iterdir()
            (train_run,) = (root / "runs" / "train").iterdir()
            cache[config_id] = CliRun(name, root, data_run, train_run)
        return cache[config_id]

    return get


def _oracle_frame(out: Path, kind: str, config_id: str) -> pl.DataFrame:
    return pl.read_parquet(out / "alpha" / f"{kind}_{TRAIN_CONFIGS[config_id].experiment}.parquet")


def _assert_frames_bitexact(ours: pl.DataFrame, oracle: pl.DataFrame, where: str) -> None:
    assert ours.schema == oracle.schema, where
    assert ours.equals(oracle), where
    for column in oracle.columns:  # equals treats NaN as equal; pin the bits as well
        if oracle[column].dtype.is_numeric():
            assert_bitexact(ours[column].to_numpy(), oracle[column].to_numpy(), f"{where} {column}")


def _strict_json(path: Path) -> dict:
    def refuse(token: str):
        raise AssertionError(f"{path.name} holds the non-strict JSON constant {token}")

    return json.loads(path.read_text(), parse_constant=refuse)


@pytest.mark.parametrize("config_id", TRAIN_IDS)
def test_qam_train_vs_oracle(cli_trained, oracle_train, config_id):
    r, out = cli_trained(config_id), oracle_train(config_id)
    run = r.train_run
    _assert_frames_bitexact(
        pl.read_parquet(run / PREDICTIONS_FILE), _oracle_frame(out, "predictions", config_id), "predictions"
    )
    _assert_frames_bitexact(
        pl.read_parquet(run / GATE_ALPHA_FILE), _oracle_frame(out, "gate_alpha", config_id), "gate alpha"
    )

    oracle_meta = json.loads((out / "meta.json").read_text())
    runs = [(fold, int(seed)) for fold in oracle_meta["folds"] for seed in oracle_meta["seeds"]]
    history = pl.read_parquet(run / "history.parquet")
    assert history.schema == pl.Schema(HISTORY_SCHEMA)
    assert history.select("fold", "seed").unique(maintain_order=True).rows() == runs
    for fold, seed in runs:
        oracle = json.loads((out / f"hist_{fold}_s{seed}.json").read_text())
        ours = history.filter((pl.col("fold") == fold) & (pl.col("seed") == seed))
        where = f"{fold}_s{seed}"
        assert ours["epoch"].to_list() == [int(e["epoch"]) for e in oracle["hist"]], where
        for column in ("train_loss", "val_ic", "val_tail_ic", "val_score", "lr"):
            expected = np.array([e[column] for e in oracle["hist"]], dtype=np.float64)
            assert_bitexact(ours[column].to_numpy(), expected, f"{where} {column}")
        assert ours.filter(pl.col("selected"))["epoch"].to_list() == [oracle["best_epoch"]], where

        state = torch.load(run / "models" / fold / f"seed_{seed}.pt", weights_only=True)
        oracle_state = torch.load(out / f"best_{fold}_s{seed}.pt", weights_only=True)
        assert list(state) == list(oracle_state), f"{where} keys"
        for key, value in oracle_state.items():
            assert state[key].dtype == value.dtype, f"{where} {key}"
            assert torch.equal(state[key], value), f"{where} {key}"

    # The evaluation is written next to them, in strict JSON.
    metrics = _strict_json(run / "evaluation" / METRICS_FILE)
    assert metrics["overall"]["n_dates"] == pl.read_parquet(run / "evaluation" / PER_DATE_FILE).height > 0


def test_meta_records_device_threads_data_run(cli_trained):
    # Review Focus 4: device and threads are not part of the experiment, but they decide the bits; meta.json says
    # which ones trained the run, and which data run (and tables) it read.
    r = cli_trained("train_degenerate")
    meta = _strict_json(r.train_run / "meta.json")
    data_meta = json.loads((r.data_run / "meta.json").read_text())
    model_doc = json.loads((r.train_run / "model.json").read_text())
    assert meta["status"] == "done" and meta["task"] == "train" and meta["experiment"] == r.name
    assert meta["inputs"] == [r.data_run.name]
    data_period = yaml.safe_load((r.data_run / "experiment.resolved.yaml").read_text())["data"]["period"]
    period = {k: str(v) for k, v in data_period.items()}
    assert meta["data"] == {**data_meta["data"], "data_run": r.data_run.name, "period": period}
    assert set(meta["data"]) == {"features", "targets", "data_run", "period"}
    assert model_doc["period"] == period
    assert model_doc["data_run_id"] == r.data_run.name and model_doc["tables"] == data_meta["data"]
    env = meta["env"]
    assert env["device"] == "cpu" and env["threads"] == PARITY_THREADS != THREADS_BEFORE_FIT
    assert {"python", "torch", "numpy"} <= set(env)
    # One summary row per (fold, seed), in training order.
    history = pl.read_parquet(r.train_run / "history.parquet")
    assert [(t["fold"], t["seed"]) for t in meta["training"]] == history.select("fold", "seed").unique(
        maintain_order=True
    ).rows()
    for t in meta["training"]:
        rows = history.filter((pl.col("fold") == t["fold"]) & (pl.col("seed") == t["seed"]))
        assert t["epochs"] == rows.height
        assert rows.filter(pl.col("selected"))["epoch"].to_list() == [t["best_epoch"]]
        assert t["best_score"] == rows.filter(pl.col("selected"))["val_score"].item()


def test_fold_summary_writes_no_infinite_score(tmp_path):
    # A seed whose every epoch scored NaN keeps best_score -inf; strict JSON has no -Infinity, so it is null.
    results = [
        FoldResult("fold_01", 42, 3, 0.25, 5, tmp_path / "a.pt"),
        FoldResult("fold_02", 42, 0, -math.inf, 4, tmp_path / "b.pt"),
    ]
    summary = fold_summary(results)
    assert summary == [
        {"fold": "fold_01", "seed": 42, "best_epoch": 3, "best_score": 0.25, "epochs": 5},
        {"fold": "fold_02", "seed": 42, "best_epoch": 0, "best_score": None, "epochs": 4},
    ]
    json.dumps(summary, allow_nan=False)


@pytest.fixture
def fake_train_env(tmp_path, monkeypatch):
    """A qam root with experiment `x` (fake data runs, no training), on CPU with 2 threads; the CLI prints errors."""
    monkeypatch.setattr(cli.log, "hasHandlers", lambda: False)
    exp_dir = set_env(monkeypatch, tmp_path)
    monkeypatch.setenv("QAM_DEVICE", "cpu")
    monkeypatch.setenv("QAM_THREADS", "2")
    write_experiment(exp_dir, "x", _fake_exp())
    return tmp_path


@pytest.mark.parametrize("problem", ["no_data_run", "data_section", "missing_table"])
def test_train_without_usable_data_run_says_run_qam_data(fake_train_env, capsys, problem):
    # Every "run `qam data x`" case is refused before the train run starts: no failed run is left behind.
    if problem == "data_section":
        _fake_data_run("x", _fake_exp(universe__top_k=30))
    elif problem == "missing_table":
        run_id = _fake_data_run("x", _fake_exp())
        shutil.rmtree(TableStore("features").path(f"features_{run_id}"))
    assert cli.main(["train", "x"]) == 1
    err = capsys.readouterr().err
    assert "qam train: " in err and "`qam data x`" in err
    assert not (fake_train_env / "runs" / "train").exists()


@pytest.mark.parametrize("stage", ["loader", "fit"])
def test_failed_run_records_device_threads_data_run(fake_train_env, monkeypatch, capsys, stage):
    # A run that fails after it started still says what it read and what it ran on.
    data_run = _fake_data_run("x", _fake_exp())

    def fail(*args, **kwargs):
        raise ConfigError(f"{stage} failed")

    monkeypatch.setattr(*((DataLoader, "from_experiment") if stage == "loader" else (Trainer, "fit")), fail)
    assert cli.main(["train", "x"]) == 1
    assert f"{stage} failed" in capsys.readouterr().err
    (run,) = (fake_train_env / "runs" / "train").iterdir()
    meta = _strict_json(run / "meta.json")
    assert meta["status"] == "failed" and f"{stage} failed" in meta["error"]
    assert meta["inputs"] == [data_run]
    tables = {"features": f"features_{data_run}", "targets": f"targets_{data_run}"}
    period = _fake_exp()["data"]["period"]
    assert meta["data"] == {**({**tables, "period": period} if stage == "fit" else {}), "data_run": data_run}
    assert meta["env"]["device"] == "cpu" and meta["env"]["threads"] == 2
    assert {"python", "torch", "numpy"} <= set(meta["env"])


def test_library_versions_live_in_common():
    # Recorded by both `qam data` (table manifests, run meta) and `qam train` (run meta).
    assert set(library_versions()) == {"python", "platform", "torch", "numpy", "pandas", "duckdb"}


def test_shipped_experiments_validate():
    shipped = sorted(p.stem for p in (cfg.PACKAGE_ROOT / "model" / "experiments").glob("*.yaml"))
    assert shipped == [
        "v27_raw_t1", "v27_risk_t1", "v27_risk_t5", "v27pit_raw_t1", "v27pit_risk_t1", "v27pit_risk_t5",
    ]  # fmt: skip
    for name in shipped:
        exp, _ = load_experiment("train", name, ModelExperiment)
        assert all(getattr(exp, section) is not None for section in TRAINING_SECTIONS), name


def test_train_run_records_the_data_runs_period(fake_train_env, monkeypatch, capsys):
    # A data run built with an earlier --end: the train run records that period, not the YAML's (P3 reads it).
    yaml_period = _fake_exp()["data"]["period"]
    end = (dt.date.fromisoformat(yaml_period["end"]) - dt.timedelta(days=30)).isoformat()
    data_run = _fake_data_run("x", _fake_exp(period__end=end))

    def stop(*args, **kwargs):
        raise ConfigError("stopped after the loader")  # the fake tables have no test block to train on

    monkeypatch.setattr(Trainer, "fit", stop)
    assert cli.main(["train", "x"]) == 1
    (run,) = (fake_train_env / "runs" / "train").iterdir()
    meta = _strict_json(run / "meta.json")
    assert meta["data"]["data_run"] == data_run
    assert meta["data"]["period"] == {"start": yaml_period["start"], "end": end} != yaml_period
