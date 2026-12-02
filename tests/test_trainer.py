"""Trainer: v27's training loop (train_one_fold, run_experiment) bit for bit on CPU, and what it writes.

Parity (notes-p2 §1, §5, §8.1): qam trains on its own P1 tables (`qam data` on the warehouse of an oracle train
config) with `DataLoader` + `Trainer.fit`, and every per-epoch history value of every (fold, seed), the selected
epoch and every tensor of the selected weights equal what the oracle `train` stage captured from v27. Both sides
run on CPU with PARITY_THREADS torch threads (T18); qam gets them through QAM_THREADS, as a user would.
"""
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch

from qam.common.errors import ConfigError
from qam.model.architectures.base import Model
from qam.model.dataloader import DataLoader
from qam.model.runtime import resolve_device, seed_all
from qam.model.trainer import HISTORY_SCHEMA, Trainer, _Seed, make_day_weights
from tests.oracle.parity import PARITY_THREADS, assert_bitexact, run_units
from tests.qam_model_env import THREADS_BEFORE_FIT, Trained

TRAIN_IDS = ("train_wide", "train_degenerate")


@pytest.fixture(autouse=True)
def _pinned_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(PARITY_THREADS)
    yield
    torch.set_num_threads(before)


@pytest.fixture
def trained(qam_trained):
    """trained(config_id) -> Trained: `qam data` then Trainer.fit on CPU, once per config and session."""
    return qam_trained


def _oracle_runs(out: Path) -> list[tuple[str, int]]:
    meta = json.loads((out / "meta.json").read_text())
    return [(fold, int(seed)) for fold in meta["folds"] for seed in meta["seeds"]]


def _oracle_hist(out: Path, fold: str, seed: int) -> dict:
    return json.loads((out / f"hist_{fold}_s{seed}.json").read_text())


def _history(t: Trained) -> pl.DataFrame:
    return pl.read_parquet(t.run_path / "history.parquet")


@pytest.mark.parametrize("config_id", TRAIN_IDS)
def test_history_vs_oracle(trained, oracle_train, config_id):
    t, out = trained(config_id), oracle_train(config_id)
    history = _history(t)
    assert history.schema == pl.Schema(HISTORY_SCHEMA)
    runs = _oracle_runs(out)
    assert history.select("fold", "seed").unique(maintain_order=True).rows() == runs  # every seed, in run order
    for fold, seed in runs:
        oracle = _oracle_hist(out, fold, seed)
        ours = history.filter((pl.col("fold") == fold) & (pl.col("seed") == seed))
        where = f"{fold}_s{seed}"
        assert ours["epoch"].to_list() == [int(e["epoch"]) for e in oracle["hist"]], where
        for column in ("train_loss", "val_ic", "val_tail_ic", "val_score", "lr"):
            expected = np.array([e[column] for e in oracle["hist"]], dtype=np.float64)
            assert_bitexact(ours[column].to_numpy(), expected, f"{where} {column}")
        selected = ours.filter(pl.col("selected"))["epoch"].to_list()
        assert selected == [oracle["best_epoch"]], where
    by_key = {(r.fold, r.seed): r for r in t.results}
    assert list(by_key) == runs
    for fold, seed in runs:
        oracle, result = _oracle_hist(out, fold, seed), by_key[(fold, seed)]
        assert (result.best_epoch, result.best_score) == (oracle["best_epoch"], oracle["best_score"])
        assert result.epochs == len(oracle["hist"])


@pytest.mark.parametrize("config_id", TRAIN_IDS)
def test_best_state_vs_oracle(trained, oracle_train, config_id):
    t, out = trained(config_id), oracle_train(config_id)
    for fold, seed in _oracle_runs(out):
        path = t.run_path / "models" / fold / f"seed_{seed}.pt"
        ours = torch.load(path, weights_only=True)
        oracle = torch.load(out / f"best_{fold}_s{seed}.pt", weights_only=True)
        assert list(ours) == list(oracle), f"{fold}_s{seed} keys"
        for name, value in oracle.items():
            assert ours[name].dtype == value.dtype and ours[name].device.type == "cpu", name
            assert torch.equal(ours[name], value), f"{fold}_s{seed} {name}"
        result = next(r for r in t.results if (r.fold, r.seed) == (fold, seed))
        assert result.path == path


def test_degenerate_fold_steps_on_zero_loss(trained, oracle_train):
    # Review Focus 2 (T1, T4): fold_01 of the default synth config has no date with MIN_CROSS_SECTION valid names.
    # Every batch's loss is a finite 0 and still steps AdamW (weight decay), every epoch scores the -1.5
    # sentinel, the first epoch is kept (strict >), and patience stops the loop.
    t = trained("train_degenerate")
    seed = t.exp.training.seed
    h = _history(t).filter(pl.col("fold") == "fold_01")
    assert h["train_loss"].to_list() == [0.0] * h.height
    assert h["val_score"].to_list() == [-1.5] * h.height
    assert h["val_ic"].to_list() == h["val_tail_ic"].to_list() == [-1.0] * h.height
    assert h.filter(pl.col("selected"))["epoch"].to_list() == [1]
    assert h.height == min(1 + t.exp.training.patience, t.exp.training.max_epochs)
    seed_all(seed)
    init = Model.load(t.exp.architecture.name, t.exp.architecture.params, inputs=t.loader.model_inputs).state_dict()
    oracle_init = torch.load(oracle_train("train_degenerate") / f"init_fold_01_s{seed}.pt", weights_only=True)
    assert all(torch.equal(init[k], oracle_init[k]) for k in oracle_init)
    best = torch.load(t.run_path / "models" / "fold_01" / f"seed_{seed}.pt", weights_only=True)
    # The gradient of a zero loss is 0, so Adam's update is 0, but AdamW's decoupled weight decay still shrinks
    # every weight: each tensor moved, except those initialized to all zeros (biases, LayerNorm shifts).
    for name, value in init.items():
        assert torch.equal(best[name], value) == (not value.any()), name


def _block_dates(fold, calendar) -> dict:
    """First and last date and row count of each block, written out independently of the trainer's helper."""
    return {
        block: {
            "first": str(calendar[rows[0]]),
            "last": str(calendar[rows[-1]]),
            "rows": len(rows),
        }
        for block, rows in (("train", fold.train), ("val", fold.val), ("test", fold.test))
    }


def test_model_json_contents(trained):
    t = trained("train_wide")
    doc = json.loads((t.run_path / "model.json").read_text())
    exp, loader = t.exp, t.loader
    inputs = loader.model_inputs
    calendar = np.asarray(loader.tables.features["calendar"])
    assert doc == {
        "architecture": {"name": exp.architecture.name, "params": exp.architecture.params},
        "calibration": {"name": exp.calibration.name, "params": exp.calibration.params},
        "inputs": {"n_features": inputs.n_features, "market_dims": inputs.market_dims, "lookback": inputs.lookback},
        "features": list(loader.tables.features_manifest["names"]),
        "market_dims": loader.tables.features_manifest["market_dims"],
        "batch_dates": exp.training.batch_dates,
        "lookback": exp.inputs.lookback,
        "max_missing": exp.inputs.max_missing,
        "tables": dict(loader.tables.keys),
        "data_run_id": loader.data_run_id,
        "folds": [f.name for f in loader.folds()],
        "fold_dates": {f.name: _block_dates(f, calendar) for f in loader.folds()},
        "seeds": [exp.training.seed + s for s in range(exp.training.n_seeds)],
        # The data run's period (not the YAML's) and what trained the bits (a predictor warns when they differ).
        "period": {"start": loader.period.start.isoformat(), "end": loader.period.end.isoformat()},
        "runtime": {"device": "cpu", "threads": PARITY_THREADS},
    }
    assert len(doc["features"]) == inputs.n_features == 34 and doc["market_dims"] == inputs.market_dims
    for fold in doc["folds"]:
        assert sorted(p.name for p in (t.run_path / "models" / fold).iterdir()) == [
            f"seed_{s}.pt" for s in doc["seeds"]
        ]


def test_device_and_threads_from_settings(trained, monkeypatch):
    # The fixture set torch to THREADS_BEFORE_FIT, QAM_THREADS to PARITY_THREADS and QAM_DEVICE to cpu.
    t = trained("train_degenerate")
    assert t.trainer.threads == PARITY_THREADS != THREADS_BEFORE_FIT
    assert t.trainer.device == torch.device("cpu") == t.loader.device
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device("auto") == torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        with pytest.raises(ConfigError, match="QAM_DEVICE"):
            resolve_device("cuda")
    # The loader's device is the training device; one that disagrees with QAM_DEVICE is refused.
    monkeypatch.setenv("QAM_DEVICE", "cuda")
    if not torch.cuda.is_available():
        with pytest.raises(ConfigError, match="QAM_DEVICE"):
            Trainer(t.exp, {}, "x").fit(t.loader, t.run_path / "unused")
    monkeypatch.setenv("QAM_DEVICE", "cpu")
    meta_loader = DataLoader(t.exp, t.loader.tables, data_run_id="x", period=t.loader.period, device="meta")
    with pytest.raises(ConfigError, match="device"):
        Trainer(t.exp, {}, "x").fit(meta_loader, t.run_path / "unused")


def test_refused_loader_leaves_threads_unchanged(trained, monkeypatch):
    # The device check comes first: a refused fit must not have switched torch to QAM_THREADS.
    t = trained("train_degenerate")
    monkeypatch.setenv("QAM_DEVICE", "cpu")
    monkeypatch.setenv("QAM_THREADS", str(PARITY_THREADS + 1))
    meta_loader = DataLoader(t.exp, t.loader.tables, data_run_id="x", period=t.loader.period, device="meta")
    with pytest.raises(ConfigError, match="device"):
        Trainer(t.exp, {}, "x").fit(meta_loader, t.run_path / "unused")
    assert torch.get_num_threads() == PARITY_THREADS


def test_day_weights_vs_oracle(tmp_path):
    train = np.arange(60, 248, dtype=np.int64)
    out = run_units(
        {
            "dw": {"dw_train": train, "dw_total": 400, "dw_halflife": 1500},
            "dwoff": {"dw_train": train, "dw_total": 400, "dw_halflife": 0},
        },
        workdir=tmp_path,
    )
    cpu = torch.device("cpu")
    assert_bitexact(make_day_weights(train, 400, 1500, cpu).numpy(), out["dw"]["day_weights"], "halflife 1500")
    # qam's null is v27's falsy halflife: every row weighs 1.
    assert_bitexact(make_day_weights(train, 400, None, cpu).numpy(), out["dwoff"]["day_weights"], "no halflife")


def test_history_written_after_each_fold(trained, tmp_path, monkeypatch):
    # A crash in a late fold keeps the history of the folds before it (the file is rewritten after every fold).
    t = trained("train_degenerate")
    first, second = t.loader.folds()[:2]
    row = {"epoch": 1, "train_loss": 0.5, "val_ic": 0.1, "val_tail_ic": 0.2, "val_score": 0.2, "lr": 1e-3}

    def train_one(self, loader, fold, seed, day_weights):
        if fold.name == second.name:
            raise RuntimeError(f"{fold.name} crashed")
        return _Seed({"w": torch.zeros(1)}, [{**row, "selected": True}], 1, 0.2)

    monkeypatch.setattr(Trainer, "_train_one", train_one)
    monkeypatch.setenv("QAM_DEVICE", "cpu")
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(RuntimeError, match=f"{second.name} crashed"):
        Trainer(t.exp, {}, t.name).fit(t.loader, run)
    history = pl.read_parquet(run / "history.parquet")
    assert history.schema == pl.Schema(HISTORY_SCHEMA)
    seeds = [t.exp.training.seed + s for s in range(t.exp.training.n_seeds)]
    assert history.select("fold", "seed").rows() == [(first.name, s) for s in seeds]
    assert not (run / "model.json").exists()  # written once every fold is trained
    assert not [p.name for p in run.iterdir() if p.name.endswith(".tmp")]
