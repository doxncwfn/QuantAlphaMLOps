"""Predictor: v27's predict_with_alpha and the output part of run_experiment, bit for bit on CPU.

Parity (notes-p2 §6, §8.1): the Predictor reloads the weights a qam training run saved (themselves bit-exact with
v27's selected states, test_trainer) and predicts each fold's test block. Its raw per-seed scores, masks, rows and
gate alpha equal what the oracle captured from predict_with_alpha, and its predictions and gate-alpha frames equal
v27's predictions_<exp>.parquet and gate_alpha_<exp>.parquet (DataFrame.equals and schema).
"""
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
import yaml

from qam.common.errors import ConfigError
from qam.model.calibration.base import Calibrator
from qam.model.predictor import (
    GATE_ALPHA_FILE,
    PREDICTIONS_FILE,
    PREDICTIONS_SCHEMA,
    Predictor,
    SeedPrediction,
    average_seeds,
    fold_frames,
)
from tests.oracle.parity import PARITY_THREADS, TRAIN_CONFIGS, assert_bitexact

TRAIN_IDS = ("train_wide", "train_degenerate")
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _pinned_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(PARITY_THREADS)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def predicted(qam_trained):
    """predicted(config_id) -> (Trained, Predictor, predictions, gate alpha), once per config and module."""
    cache: dict = {}

    def get(config_id: str):
        if config_id not in cache:
            before = torch.get_num_threads()
            t = qam_trained(config_id)
            torch.set_num_threads(PARITY_THREADS)
            predictor = Predictor.from_run(t.run_path)
            preds, gate = predictor.predict(t.loader)
            torch.set_num_threads(before)
            cache[config_id] = (t, predictor, preds, gate)
        return cache[config_id]

    return get


def _oracle_file(out: Path, kind: str, config_id: str) -> pl.DataFrame:
    return pl.read_parquet(out / "alpha" / f"{kind}_{TRAIN_CONFIGS[config_id].experiment}.parquet")


def _assert_frames_bitexact(ours: pl.DataFrame, oracle: pl.DataFrame, where: str) -> None:
    assert ours.schema == oracle.schema, where
    assert ours.equals(oracle), where
    for column in oracle.columns:  # equals treats NaN as equal; pin the bits as well
        if oracle[column].dtype.is_numeric():
            assert_bitexact(ours[column].to_numpy(), oracle[column].to_numpy(), f"{where} {column}")


@pytest.mark.parametrize("config_id", TRAIN_IDS)
def test_predictions_vs_oracle(predicted, oracle_train, config_id):
    t, predictor, preds, _ = predicted(config_id)
    out = oracle_train(config_id)
    oracle = _oracle_file(out, "predictions", config_id)
    assert preds.schema == pl.Schema(PREDICTIONS_SCHEMA)
    _assert_frames_bitexact(preds, oracle, f"{config_id} predictions")
    # Every scored slot is a row, NaN label included (T14); the label is raw_1d in every experiment (T13).
    assert preds["label"].is_nan().any()

    # Before calibration and averaging: every (fold, seed) equals v27's predict_with_alpha output.
    meta = json.loads((out / "meta.json").read_text())
    cut = json.loads((out / "folds.json").read_text())["cut"]
    folds = {f.name: f for f in t.loader.folds()}
    assert list(folds) == meta["folds"] == predictor.doc["folds"]
    assert predictor.doc["seeds"] == meta["seeds"]
    for fold in meta["folds"]:
        for seed in meta["seeds"]:
            raw = np.load(out / f"raw_{fold}_s{seed}.npz")
            ours = predictor.predict_seed(t.loader, folds[fold], seed)
            where = f"{config_id} {fold}_s{seed}"
            assert_bitexact(ours.scores.numpy(), raw["scores"], f"{where} scores")
            assert_bitexact(ours.mask.numpy(), raw["mask"], f"{where} mask")
            assert_bitexact(ours.rows - cut, raw["rows"], f"{where} rows")
            assert_bitexact(ours.alpha, raw["alpha"], f"{where} alpha")


@pytest.mark.parametrize("config_id", TRAIN_IDS)
def test_gate_alpha_vs_oracle(predicted, oracle_train, config_id):
    t, _, _, gate = predicted(config_id)
    oracle = _oracle_file(oracle_train(config_id), "gate_alpha", config_id)
    assert gate is not None
    assert gate.columns == ["date", *t.loader.tables.features_manifest["names"]]
    assert gate.schema["date"] == pl.Date and all(gate.schema[c] == pl.Float32 for c in gate.columns[1:])
    assert gate["date"].is_unique().all() and gate["date"].is_sorted()
    _assert_frames_bitexact(gate, oracle, f"{config_id} gate alpha")


def test_reload_in_fresh_process_is_exact(predicted, tmp_path):
    # Review Focus 3: a new process with only the run dir, the tables and an experiment whose batch_dates was
    # edited after training predicts the same bits: the chunk size comes from model.json (T17).
    t, predictor, preds, gate = predicted("train_wide")
    trained_chunk = predictor.doc["batch_dates"]
    edited_chunk = trained_chunk // 2
    exp_dir = tmp_path / "experiments"
    exp_dir.mkdir()
    doc = yaml.safe_load((t.root / "experiments" / f"{t.name}.yaml").read_text())
    doc["training"]["batch_dates"] = edited_chunk
    (exp_dir / f"{t.name}.yaml").write_text(yaml.safe_dump(doc, default_flow_style=False, sort_keys=False))
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "from qam.common import config as cfg\n"
        "from qam.common.config import load_experiment\n"
        "from qam.model.dataloader import DataLoader\n"
        "from qam.model.experiment import ModelExperiment\n"
        "from qam.model.predictor import Predictor\n"
        "exp_dir, name, run_path, out_dir, chunk = sys.argv[1:]\n"
        "cfg.EXPERIMENT_DIRS = {t: exp_dir for t in ('data', 'train', 'portfolio')}\n"
        "exp, _ = load_experiment('train', name, ModelExperiment)\n"
        "assert exp.training.batch_dates == int(chunk), exp.training.batch_dates\n"
        "preds, gate = Predictor.from_run(Path(run_path)).predict(DataLoader.from_experiment(exp, name))\n"
        "Predictor.write(Path(out_dir), preds, gate)\n"
    )
    env = {
        **os.environ,
        "QAM_DATA_ROOT": str(t.root / "data"),
        "QAM_RUNS_ROOT": str(t.root / "runs"),
        "QAM_WAREHOUSE": str(t.warehouse),
        "QAM_DEVICE": "cpu",
        "QAM_THREADS": str(PARITY_THREADS),
    }
    args = [str(exp_dir), t.name, str(t.run_path), str(out_dir), str(edited_chunk)]
    done = subprocess.run(
        [sys.executable, "-c", script, *args], cwd=REPO, env=env, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    _assert_frames_bitexact(pl.read_parquet(out_dir / PREDICTIONS_FILE), preds, "fresh process predictions")
    _assert_frames_bitexact(pl.read_parquet(out_dir / GATE_ALPHA_FILE), gate, "fresh process gate alpha")

    # The test has teeth: chunking the test block by the edited batch_dates changes the scores.
    edited = Predictor({**predictor.doc, "batch_dates": edited_chunk}, predictor.states)
    edited_preds, _ = edited.predict(t.loader)
    assert not np.array_equal(edited_preds["score"].to_numpy(), preds["score"].to_numpy())


def _seed(scores, mask, alpha, rows=(0, 1)) -> SeedPrediction:
    scores = torch.tensor(scores, dtype=torch.float32)
    k = scores.shape[1]
    return SeedPrediction(
        scores=scores,
        mask=torch.tensor(mask, dtype=torch.bool),
        y_1d=torch.zeros_like(scores),
        y_1d_mask=torch.tensor(mask, dtype=torch.bool),
        rows=np.array(rows, dtype=np.int64),
        cols=torch.arange(k).repeat(len(rows), 1),
        alpha=None if alpha is None else np.array(alpha, dtype=np.float32),
    )


def test_two_seed_average_order(predicted):
    # Review Focus 5. v27 calibrates each seed, sums the seeds in seed order, then divides in place; it averages
    # the raw gate alpha the same way; the rows are the last seed's mask (TR:313-328).
    identity = Calibrator.load("identity", {})
    big = np.float32(1e8)
    # f32 sums that depend on the order: (1e8 + -1e8) + 1 = 1, but (1 + -1e8) + 1e8 = 0.
    seeds = [_seed([[v, 0.0]], [[True, True]], [[v]], rows=(0,)) for v in (big, -big, np.float32(1.0))]
    scores, alpha = average_seeds(seeds, identity)
    assert scores[0, 0].item() == np.float32(1.0) / np.float32(3.0)
    assert alpha[0, 0] == np.float32(1.0) / np.float32(3.0)
    reversed_scores, _ = average_seeds(seeds[::-1], identity)
    assert reversed_scores[0, 0].item() == 0.0

    # Rows follow the last seed's mask; the label is raw_1d where the last seed's label mask holds, else NaN.
    first = _seed([[1.0, 2.0, 3.0]], [[True, True, True]], None, rows=(5,))
    last = _seed([[1.0, 2.0, 3.0]], [[True, False, True]], None, rows=(5,))
    calendar = np.array(["2024-01-01"] * 6, dtype="datetime64[D]")
    frame, gate_frame = fold_frames("fold_01", [first, last], identity, calendar, np.array([10, 20, 30]), ["f"])
    assert gate_frame is None
    assert frame["security_id"].to_list() == [10, 30]
    assert frame.schema == pl.Schema(PREDICTIONS_SCHEMA)

    # On the trained two-seed run: z-score each seed, then average; not average, then z-score.
    t, predictor, preds, gate = predicted("train_wide")
    zscore = Calibrator.load("cs_zscore", {})
    fold = t.loader.folds()[0]
    s0, s1 = (predictor.predict_seed(t.loader, fold, seed) for seed in predictor.doc["seeds"])
    ours = preds.filter(pl.col("fold") == fold.name)["score"].to_numpy()
    rows, slots = np.nonzero(s1.mask.numpy())
    per_seed = ((zscore(s0.scores, s0.mask) + zscore(s1.scores, s1.mask)) / 2).numpy()[rows, slots]
    pooled = zscore((s0.scores + s1.scores) / 2, s1.mask).numpy()[rows, slots]
    assert_bitexact(ours, per_seed, "z-score per seed, then average")
    assert not np.array_equal(ours, pooled)
    alpha = gate.filter(pl.col("date").is_in(t.loader.tables.features["calendar"][fold.test].tolist()))
    assert_bitexact(alpha.drop("date").to_numpy(), (s0.alpha + s1.alpha) / 2, "raw alpha averaged")


def test_feature_mismatch_rejected(predicted, tmp_path):
    t, predictor, _, _ = predicted("train_degenerate")
    names = list(predictor.doc["features"])
    swapped = [names[1], names[0], *names[2:]]
    for change, match in (
        ({"features": swapped}, "features"),
        ({"market_dims": predictor.doc["market_dims"] + 1}, "market_dims"),
        ({"lookback": predictor.doc["lookback"] + 1}, "lookback"),
        ({"max_missing": predictor.doc["max_missing"] + 1}, "max_missing"),
    ):
        with pytest.raises(ConfigError, match=match):
            Predictor({**predictor.doc, **change}, predictor.states).predict(t.loader)

    # From a run dir: a model.json naming other features is refused before anything is predicted.
    run = tmp_path / "run"
    shutil.copytree(t.run_path / "models", run / "models")
    doc = json.loads((t.run_path / "model.json").read_text())
    (run / "model.json").write_text(json.dumps({**doc, "features": swapped}))
    with pytest.raises(ConfigError, match="features"):
        Predictor.from_run(run).predict(t.loader)
    # A missing weight file names itself.
    (run / "models" / doc["folds"][0] / f"seed_{doc['seeds'][0]}.pt").unlink()
    with pytest.raises(ConfigError, match=f"seed_{doc['seeds'][0]}.pt"):
        Predictor.from_run(run)


def test_fold_blocks_must_match_the_trained_ones(predicted):
    # Reloaded weights must score the test rows they were trained for: another splits section or a data run with
    # another period_end would move the blocks, and could put training rows of the weights in the test block.
    t, predictor, _, _ = predicted("train_degenerate")
    calendar = np.asarray(t.loader.tables.features["calendar"])
    first, second = t.loader.folds()[:2]
    dates = predictor.doc["fold_dates"]

    shifted = json.loads(json.dumps(dates))
    shifted[first.name]["test"]["first"] = str(calendar[first.test[1]])
    with pytest.raises(ConfigError, match=f"{first.name}.*test"):
        Predictor({**predictor.doc, "fold_dates": shifted}, predictor.states).predict(t.loader)

    # Trained on rows up to the second fold's last test date: its train block overlaps the current test block.
    overlap = json.loads(json.dumps(dates))
    overlap[second.name]["train"]["last"] = str(calendar[second.test[-1]])
    with pytest.raises(ConfigError, match=f"{second.name}.*train"):
        Predictor({**predictor.doc, "fold_dates": overlap}, predictor.states).predict(t.loader)

    # A trained fold the current splits do not have.
    extra = {**predictor.doc, "folds": [*predictor.doc["folds"], "fold_99"]}
    with pytest.raises(ConfigError, match="fold_99"):
        Predictor(extra, predictor.states).predict(t.loader)


def test_inputs_mismatch_alone_rejected(predicted):
    t, predictor, _, _ = predicted("train_degenerate")
    inputs = {**predictor.doc["inputs"], "n_features": predictor.doc["inputs"]["n_features"] + 1}
    with pytest.raises(ConfigError, match="inputs"):
        Predictor({**predictor.doc, "inputs": inputs}, predictor.states).predict(t.loader)


def test_other_tables_warn_and_predict(predicted, caplog):
    t, predictor, preds, _ = predicted("train_degenerate")
    tables = {kind: f"{key}_older" for kind, key in predictor.doc["tables"].items()}
    with caplog.at_level(logging.WARNING, logger="qam"):
        ours, _ = Predictor({**predictor.doc, "tables": tables}, predictor.states).predict(t.loader)
    assert any("predicting on tables" in r.message and "_older" in r.message for r in caplog.records)
    assert ours.equals(preds)


@pytest.mark.parametrize("key", ["architecture", "calibration", "fold_dates", "data_run_id", "tables", "runtime"])
def test_model_json_missing_key_rejected(predicted, tmp_path, key):
    # A run written by older code (before `calibration` or `fold_dates` existed) is named, not a KeyError later.
    t, *_ = predicted("train_degenerate")
    run = tmp_path / "run"
    shutil.copytree(t.run_path / "models", run / "models")
    doc = json.loads((t.run_path / "model.json").read_text())
    del doc[key]
    (run / "model.json").write_text(json.dumps(doc))
    with pytest.raises(ConfigError, match=f"model.json.*{key}"):
        Predictor.from_run(run)


def test_predictions_schema_is_the_only_authority():
    # P3 reads predictions.parquet by PREDICTIONS_SCHEMA; no second, stale description of the frame.
    import qam.common.types as types

    assert not hasattr(types, "Predictions")
    assert PREDICTIONS_SCHEMA == {
        "date": pl.Date,
        "security_id": pl.Int64,
        "score": pl.Float32,
        "label": pl.Float32,
        "fold": pl.String,
    }


def test_label_is_raw_1d_of_the_same_row(predicted):
    # The PREDICTIONS_SCHEMA comment's timing: `label` at date t is raw_1d[t] (the return realized on day t), not
    # shifted; a row's label is NaN exactly where raw_1d is (predictions only hold scored slots).
    t, _, preds, _ = predicted("train_degenerate")
    y = t.loader.tables.targets
    calendar, ids, raw = np.asarray(y["calendar"]), np.asarray(y["ids"]), np.asarray(y["raw_1d"])
    row_of = {d: i for i, d in enumerate(calendar.astype("datetime64[D]").tolist())}
    col_of = {int(s): j for j, s in enumerate(ids.tolist())}
    rows = np.array([row_of[d] for d in preds["date"].to_list()])
    cols = np.array([col_of[s] for s in preds["security_id"].to_list()])
    label = preds["label"].to_numpy()
    assert np.isfinite(label).any()
    assert_bitexact(label, raw[rows, cols], "label = raw_1d[t]")
    assert not np.array_equal(label, raw[rows - 1, cols], equal_nan=True)  # not the previous day's return


def test_other_threads_warn_and_predict(predicted, caplog, monkeypatch):
    # Trained with PARITY_THREADS: another thread count may change the scores' last bits, so the prediction runs
    # and says so. The training device and threads come from model.json.
    t, predictor, preds, _ = predicted("train_degenerate")
    assert predictor.doc["runtime"] == {"device": "cpu", "threads": PARITY_THREADS}

    def runtime_warnings():
        return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and "trained" in r.getMessage()]

    monkeypatch.setenv("QAM_THREADS", str(PARITY_THREADS))
    with caplog.at_level(logging.WARNING, logger="qam"):
        predictor.predict(t.loader)
    assert not runtime_warnings()

    monkeypatch.setenv("QAM_THREADS", str(PARITY_THREADS + 1))
    with caplog.at_level(logging.WARNING, logger="qam"):
        ours, _ = predictor.predict(t.loader)
    assert torch.get_num_threads() == PARITY_THREADS + 1
    (warning,) = runtime_warnings()
    assert f"{PARITY_THREADS + 1} torch threads" in warning and f"{PARITY_THREADS} torch threads" in warning
    assert ours.schema == preds.schema and ours.select("date", "security_id", "fold").equals(
        preds.select("date", "security_id", "fold")
    )
