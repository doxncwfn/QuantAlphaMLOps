"""Predictor: reload a training run's selected weights and score each fold's test block.

v27's `predict_with_alpha` and the output part of `run_experiment` (training/trainer.py:210-253, 310-360), op for
op, so that on CPU the frames equal v27's `predictions_<exp>.parquet` and `gate_alpha_<exp>.parquet` (notes-p2 §6):

- per fold and seed: the model in eval mode under no_grad (the transformer fast path, T16), over the test rows in
  chronological chunks of the `batch_dates` the model was trained with, read from model.json and never from the
  experiment (the chunks change the scores, T17); raw scores, feature mask, raw_1d label and gate alpha;
- each seed's scores calibrated on the feature mask, then summed in seed order and divided in place; the raw gate
  alpha averaged the same way (T15);
- one row per scored slot of the last seed's mask, date-major then slot order, NaN label included (T13, T14).
"""
from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import Tensor

from qam.common.errors import ConfigError
from qam.common.settings import settings
from qam.common.types import ModelInputs
from qam.model.architectures.base import Model
from qam.model.calibration.base import Calibrator
from qam.model.dataloader import DataLoader, Fold, block_dates
from qam.model.runtime import apply_threads

log = logging.getLogger(__name__)

PREDICTIONS_FILE = "predictions.parquet"
GATE_ALPHA_FILE = "gate_alpha.parquet"
# v27's predictions schema, the one definition of predictions.parquet (P3 reads it). One row per scored slot.
# `label` is raw_1d in every experiment (T13), NaN where it is not valid. Timing: `label` at date t is raw_1d[t],
# the return realized on day t; `score` at t uses data up to t-1 (the window ends at row t-1, the market series
# are lagged a row). Use `label` as the same-row return of `score`; do not shift it.
PREDICTIONS_SCHEMA = {
    "date": pl.Date,
    "security_id": pl.Int64,
    "score": pl.Float32,
    "label": pl.Float32,
    "fold": pl.String,
}
# model.json keys that must equal the loader's, or the weights would read other inputs than they were trained on.
_INPUT_KEYS = ("lookback", "max_missing")
# Every key predict reads (Trainer._model_doc writes them); a run written by older code lacks some.
MODEL_DOC_KEYS = (
    "architecture",
    "calibration",
    "inputs",
    "features",
    "market_dims",
    "batch_dates",
    "lookback",
    "max_missing",
    "tables",
    "data_run_id",
    "folds",
    "fold_dates",
    "seeds",
    "runtime",
)


@dataclass(frozen=True)
class SeedPrediction:
    """One seed's raw output on a test block (v27 predict_with_alpha), CPU tensors of [n_dates, K]."""

    scores: Tensor  # f32, raw (before calibration); masked slots 0
    mask: Tensor  # bool, the feature mask
    y_1d: Tensor  # f32, raw_1d with NaN as 0
    y_1d_mask: Tensor  # bool, mask & raw_1d not NaN
    rows: np.ndarray  # int64 [n_dates] panel rows
    cols: Tensor  # int64, index into the tables' ids, -1 = padding
    alpha: np.ndarray | None  # f32 [n_dates, F] gate alpha; None for a model without feature weights


def average_seeds(preds: Sequence[SeedPrediction], calibrator: Calibrator) -> tuple[Tensor, np.ndarray | None]:
    """Calibrated scores summed in seed order then divided in place; raw alpha the same way (TR:313-325).

    The order is part of the bits: float sums are not associative, so seeds are never averaged another way.
    """
    acc: Tensor | None = None
    alpha_acc: np.ndarray | None = None
    for p in preds:
        z = calibrator(p.scores, p.mask)
        acc = z if acc is None else acc + z
        if p.alpha is not None:
            alpha_acc = p.alpha if alpha_acc is None else alpha_acc + p.alpha
    if acc is None:
        raise ValueError("no seed to average")
    acc /= len(preds)
    if alpha_acc is not None:
        alpha_acc /= len(preds)
    return acc, alpha_acc


def fold_frames(
    fold: str,
    preds: Sequence[SeedPrediction],
    calibrator: Calibrator,
    calendar: np.ndarray,
    ids: np.ndarray,
    features: Sequence[str],
) -> tuple[pl.DataFrame, pl.DataFrame | None]:
    """The predictions and gate-alpha frames of one fold (v27 run_experiment, TR:326-344).

    Rows, dates, ids and labels come from the last seed, as in v27; every seed sees the same test block and mask.
    """
    scores, alpha = average_seeds(preds, calibrator)
    last = preds[-1]
    mask, y, y_mask = last.mask.numpy(), last.y_1d.numpy(), last.y_1d_mask.numpy()
    rows, slots = np.nonzero(mask)
    frame = pl.DataFrame(
        {
            "date": calendar[last.rows[rows]],
            "security_id": ids[last.cols.numpy()[rows, slots]],
            "score": scores.numpy()[rows, slots],
            "label": np.where(y_mask[rows, slots], y[rows, slots], np.nan),
            "fold": [fold] * len(rows),
        },
        schema=PREDICTIONS_SCHEMA,
    )
    if alpha is None:
        return frame, None
    gate = (
        pl.DataFrame(alpha, schema=list(features), orient="row")
        .with_columns(pl.Series("date", calendar[last.rows]))
        .select(["date", *features])
    )
    return frame, gate


class Predictor:
    """The selected weights of a training run (models/<fold>/seed_<s>.pt) and its model.json."""

    def __init__(self, doc: dict, states: dict[tuple[str, int], dict[str, Tensor]]):
        self.doc = doc
        self.states = states  # (fold, seed) -> state_dict on CPU

    @classmethod
    def from_run(cls, run_path: Path) -> Predictor:
        """Read model.json and load every (fold, seed) weight file it lists (`weights_only`: tensors, no code)."""
        run_path = Path(run_path)
        try:
            doc = json.loads((run_path / "model.json").read_text())
        except (OSError, ValueError) as err:
            raise ConfigError(f"training run {run_path}: unreadable model.json ({err})") from None
        if missing := [k for k in MODEL_DOC_KEYS if k not in doc]:
            raise ConfigError(
                f"training run {run_path}: model.json has no {missing} (written by older code); train it again"
            )
        states = {}
        for fold in doc["folds"]:
            for seed in doc["seeds"]:
                path = run_path / "models" / fold / f"seed_{seed}.pt"
                if not path.is_file():
                    raise ConfigError(f"training run {run_path}: the weights {path} are missing")
                states[(fold, int(seed))] = torch.load(path, map_location="cpu", weights_only=True)
        return cls(doc, states)

    def predict(self, loader: DataLoader) -> tuple[pl.DataFrame, pl.DataFrame | None]:
        """Predictions of every fold's test block (concatenated in fold order) and the gate alpha per test date
        (unique on date, sorted; None when the model has no feature weights)."""
        self._check(loader)
        threads = apply_threads(settings().threads)
        log.info("predicting on %s with %d torch threads", loader.device, threads)
        trained = self.doc["runtime"]
        if (str(loader.device), threads) != (trained["device"], trained["threads"]):
            # Kernels and reduction order depend on both (T9, T18): the scores may differ in their last bits.
            log.warning(
                "predicting on %s with %d torch threads, the model was trained on %s with %d torch threads: the "
                "scores may differ from the training run's in their last bits",
                loader.device, threads, trained["device"], trained["threads"],
            )  # fmt: skip
        calibrator = Calibrator.load(self.doc["calibration"]["name"], self.doc["calibration"]["params"])
        f = loader.tables.features
        calendar, ids, features = np.asarray(f["calendar"]), np.asarray(f["ids"]), list(self.doc["features"])
        folds = {fold.name: fold for fold in loader.folds()}
        frames, gates = [], []
        for name in self.doc["folds"]:
            preds = [self.predict_seed(loader, folds[name], int(seed)) for seed in self.doc["seeds"]]
            frame, gate = fold_frames(name, preds, calibrator, calendar, ids, features)
            frames.append(frame)
            if gate is not None:
                gates.append(gate)
            log.info("%s: %d predictions on %d test dates", name, frame.height, len(folds[name].test))
        predictions = pl.concat(frames, how="vertical")
        if not gates:
            return predictions, None
        return predictions, pl.concat(gates, how="vertical").unique(subset=["date"]).sort("date")

    @torch.no_grad()
    def predict_seed(self, loader: DataLoader, fold: Fold, seed: int) -> SeedPrediction:
        """v27 predict_with_alpha with the weights of (fold, seed): eval mode, no_grad, chronological chunks of
        model.json's batch_dates over the test rows, no subsample."""
        dev = loader.device
        # The default inits draw from the global torch RNG before the weights replace them; nothing after
        # prediction may rely on that RNG state (training reseeds per fold and seed).
        arch = self.doc["architecture"]
        model = Model.load(arch["name"], arch["params"], inputs=ModelInputs(**self.doc["inputs"]))
        model.load_state_dict(self.states[(fold.name, seed)])
        model.to(dev)
        model.eval()
        use_amp = dev.type == "cuda"
        scores, masks, ys, y_masks, rows, cols, alphas = [], [], [], [], [], [], []
        for batch, labels in loader.batches(
            fold.test, shuffle=False, subsample=None, batch_dates=int(self.doc["batch_dates"])
        ):
            with torch.amp.autocast("cuda", enabled=use_amp):
                sc = model(batch)
                al = model.feature_weights(batch)
            y, y_mask = labels["raw_1d"]
            scores.append(sc.float().cpu())
            masks.append(batch.mask.cpu())
            ys.append(y.cpu())
            y_masks.append(y_mask.cpu())
            rows.append(batch.rows.cpu())
            cols.append(batch.cols.cpu())
            if al is not None:
                alphas.append(al.float().cpu())
        return SeedPrediction(
            scores=torch.cat(scores),
            mask=torch.cat(masks),
            y_1d=torch.cat(ys),
            y_1d_mask=torch.cat(y_masks),
            rows=torch.cat(rows).numpy(),
            cols=torch.cat(cols),
            alpha=torch.cat(alphas).numpy() if alphas else None,
        )

    @staticmethod
    def write(run_path: Path, predictions: pl.DataFrame, gate_alpha: pl.DataFrame | None) -> None:
        """predictions.parquet and, when the model has feature weights, gate_alpha.parquet under `run_path`."""
        predictions.write_parquet(Path(run_path) / PREDICTIONS_FILE)
        if gate_alpha is not None:
            gate_alpha.write_parquet(Path(run_path) / GATE_ALPHA_FILE)

    def _check(self, loader: DataLoader) -> None:
        """The loader's tables and windows must be the ones the weights were trained on (ConfigError otherwise)."""
        doc, manifest = self.doc, loader.tables.features_manifest
        rebuild = f"the tables of data run {loader.data_run_id} do not fit this model"
        if list(doc["features"]) != list(manifest["names"]):
            raise ConfigError(f"{rebuild}: model.json features {doc['features']}, tables {list(manifest['names'])}")
        if doc["market_dims"] != manifest["market_dims"] or doc["inputs"] != {
            "n_features": loader.model_inputs.n_features,
            "market_dims": loader.model_inputs.market_dims,
            "lookback": loader.model_inputs.lookback,
        }:
            raise ConfigError(
                f"{rebuild}: model.json market_dims {doc['market_dims']} and inputs {doc['inputs']}, tables "
                f"market_dims {manifest['market_dims']} and inputs {loader.model_inputs}"
            )
        theirs = {"lookback": loader.lookback, "max_missing": loader.max_missing}
        if differ := [k for k in _INPUT_KEYS if doc[k] != theirs[k]]:
            trained = {k: doc[k] for k in _INPUT_KEYS}
            raise ConfigError(
                f"the experiment's inputs {theirs} differ from the trained model's {trained} in {differ}; "
                "predict with the experiment it was trained with"
            )
        folds = {f.name: f for f in loader.folds()}
        if missing := [f for f in doc["folds"] if f not in folds]:
            raise ConfigError(f"the trained folds {missing} are not folds of the experiment's splits ({list(folds)})")
        # Same names are not same rows: edited splits, or a data run with another period end, move the blocks, and
        # the test block could then hold rows these weights were trained or selected on.
        calendar = np.asarray(loader.tables.features["calendar"])
        for name in doc["folds"]:
            now, trained = block_dates(folds[name], calendar), doc["fold_dates"][name]
            if differ := {b: (trained[b], now[b]) for b in now if trained.get(b) != now[b]}:
                detail = "; ".join(f"{b}: trained {t}, now {n}" for b, (t, n) in differ.items())
                raise ConfigError(
                    f"{name}: the experiment's splits and data run {loader.data_run_id} give other blocks than the "
                    f"weights were trained on ({detail}); predict with the splits and data run it was trained with"
                )
        if dict(doc["tables"]) != dict(loader.tables.keys):
            log.warning(
                "predicting on tables %s, the model was trained on %s (data run %s)",
                dict(loader.tables.keys), doc["tables"], doc["data_run_id"],
            )  # fmt: skip
