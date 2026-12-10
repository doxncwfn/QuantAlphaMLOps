"""Trainer: `qam train`. Per fold and seed, train the model and save its selected weights; then predict and evaluate.

`run` is the command: inside a train run (`runs/train/<id>/`) it reads the latest data run's tables (DataLoader),
trains (`fit`), predicts every fold's test block from the saved weights (Predictor: predictions.parquet,
gate_alpha.parquet) and evaluates them (Evaluator: evaluation/). meta.json records the data run, its tables and its
period (the one the tables were built for, which may differ from the YAML's), the device and thread count (they
decide the trained bits, T9/T18) and the selected epoch of every (fold, seed).

`fit` is v27's `run_experiment` training part and `train_one_fold` (training/trainer.py), op for op, so that on CPU
with the same thread count every history value and every selected weight is bit-exact (notes-p2 §1, §5, §7):

- per fold, recency weights of the training rows (`make_day_weights`);
- per seed `training.seed + s`: reseed python, numpy and torch, then build the model (its init draws), AdamW, a
  plateau schedule on the validation score, and v27's GradScaler (a no-op on CPU);
- per epoch: the shuffled training batches, each with zero_grad, forward, loss, and the step even when the loss is
  a finite 0 (T1); a non-finite loss skips the step after the forward, whose dropout draws are spent (T2);
- then the validation block in eval mode under no_grad, in chronological chunks of `batch_dates` (T16, T17),
  scored by the selector on the pooled block; the history row takes the LR before the schedule steps (T6);
- the strictly best score keeps a CPU copy of the weights (T5); `patience` epochs without one stop the seed.

On CUDA it also runs v27's fp16 autocast and loss scaling, which are not reproducible (T9).

`fit` writes under the run path: `models/<fold>/seed_<s>.pt` (state_dict of the selected epoch), `model.json` (what a
predictor needs to rebuild the model and cut the same batches, M11, plus the data run's period and the device and
threads that trained it) and `history.parquet` (every epoch of every seed; v27 kept seed 0 only, T23), rewritten
after every fold so a crash in a late fold keeps the earlier folds' history.
"""
from __future__ import annotations

import json
import logging
import math
import os
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn

from qam.common.errors import ConfigError
from qam.common.io import atomic_write_text
from qam.common.runs import Run
from qam.common.settings import settings
from qam.common.versions import library_versions
from qam.model.architectures.base import Model
from qam.model.dataloader import DataLoader, Fold, block_dates
from qam.model.evaluator import Evaluator
from qam.model.experiment import ModelExperiment
from qam.model.losses.base import Loss
from qam.model.predictor import Predictor
from qam.model.runtime import apply_threads, resolve_device, seed_all
from qam.model.selection.base import Selector

log = logging.getLogger(__name__)

# parity: v27 hard-codes its ReduceLROnPlateau (trainer.py:130-132, notes-p2 T7).
PLATEAU_FACTOR = 0.5
PLATEAU_PATIENCE = 2
PLATEAU_MIN_LR = 1e-5

HISTORY_SCHEMA = {
    "fold": pl.String,
    "seed": pl.Int64,
    "epoch": pl.Int64,
    "train_loss": pl.Float64,
    "val_ic": pl.Float64,
    "val_tail_ic": pl.Float64,
    "val_score": pl.Float64,
    "lr": pl.Float64,
    "selected": pl.Boolean,
}


@dataclass(frozen=True)
class FoldResult:
    """The selected epoch of one (fold, seed) and the file holding its weights."""

    fold: str
    seed: int
    best_epoch: int  # 0 when no epoch scored above -inf (a NaN score every epoch); the last weights are saved
    best_score: float
    epochs: int  # epochs run, early stopping included
    path: Path


def fold_summary(results: list[FoldResult]) -> list[dict]:
    """The selected epoch of every (fold, seed) for meta.json; a best score of -inf (no epoch selected) is null,
    since strict JSON has no infinity."""
    return [
        {
            "fold": r.fold,
            "seed": r.seed,
            "best_epoch": r.best_epoch,
            "best_score": r.best_score if math.isfinite(r.best_score) else None,
            "epochs": r.epochs,
        }
        for r in results
    ]


def make_day_weights(train: np.ndarray, total_rows: int, halflife: int | None, device: torch.device) -> torch.Tensor:
    """f32 weights per panel row: 0.5 ** (rows before the last training row / halflife) on the training rows, 1
    elsewhere (v27 make_day_weights, trainer.py:44-59). No halflife: every row weighs 1.

    Only distances between rows enter, so panel rows give v27's weights on its cut rows.
    """
    w = torch.ones(total_rows, device=device)
    if halflife:
        age = torch.as_tensor(train[-1] - train, dtype=torch.float32, device=device)
        w[torch.as_tensor(train, dtype=torch.long, device=device)] = 0.5 ** (age / halflife)
    return w


@dataclass
class _Seed:
    """One seed's outcome: the weights to save and its history rows."""

    state: dict[str, torch.Tensor]
    history: list[dict]
    best_epoch: int
    best_score: float


class Trainer:
    # The same model experiment `qam data` reads; P2 types its training sections.
    Config = ModelExperiment

    def __init__(self, exp: ModelExperiment, resolved: dict, name: str):
        self.exp, self.resolved, self.name = exp, resolved, name
        self.device: torch.device | None = None  # set by fit; the run's meta records them
        self.threads: int | None = None

    def run(self) -> Path:
        """`qam train`: train, predict the test blocks and evaluate them in a new run dir; returns its path."""
        s = settings()
        device = resolve_device(s.device)
        # Found and checked before the run starts: it is the run's input, and every "run `qam data`" error leaves
        # no failed run behind.
        data_run = DataLoader.data_run(self.exp, self.name)
        with Run.start("train", self.name, self.resolved, inputs=[data_run.name]) as run:
            threads = apply_threads(s.threads)
            # Recorded first, so a run that fails later still says what it read and what it ran on.
            run.set_meta(
                data={"data_run": data_run.name},
                env={**library_versions(), "device": str(device), "threads": threads},
            )
            loader = DataLoader.from_experiment(self.exp, self.name, device=device, data_run=data_run)
            # The data run's period, which `qam data --start/--end` may have moved off the YAML's: P3 reads it here.
            run.set_meta(data={**loader.tables.keys, "data_run": loader.data_run_id, "period": _period(loader)})
            results = self.fit(loader, run.path)
            run.set_meta(training=fold_summary(results))
            predictions, gate_alpha = Predictor.from_run(run.path).predict(loader)
            Predictor.write(run.path, predictions, gate_alpha)
            Evaluator(self.exp).evaluate(predictions, loader, run.path / "evaluation")
        return run.path

    def fit(self, loader: DataLoader, run_path: Path) -> list[FoldResult]:
        """Train every fold and seed on the loader's tables and write the outputs under `run_path`."""
        s = settings()
        self.device = resolve_device(s.device)
        if loader.device != self.device:
            # v27 trains where its data lives (trainer.py:124); a loader elsewhere is a caller error. Checked
            # before the threads are set, so a refused call leaves torch as it was.
            raise ConfigError(f"the DataLoader is on device {loader.device}, QAM_DEVICE gives {self.device}")
        self.threads = apply_threads(s.threads)
        log.info("training %s on %s with %d torch threads", self.name, self.device, self.threads)
        folds = loader.folds()
        tr = self.exp.training
        seeds = [tr.seed + s for s in range(tr.n_seeds)]
        n_rows = len(loader.tables.features["calendar"])  # every fold has training rows (walk_forward_folds)
        results, history = [], []
        for fold in folds:
            day_weights = make_day_weights(fold.train, n_rows, tr.time_decay_halflife, self.device)
            for seed in seeds:
                out = self._train_one(loader, fold, seed, day_weights)
                path = run_path / "models" / fold.name / f"seed_{seed}.pt"
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(out.state, path)
                history += [{"fold": fold.name, "seed": seed, **row} for row in out.history]
                results.append(FoldResult(fold.name, seed, out.best_epoch, out.best_score, len(out.history), path))
                log.info(
                    "%s seed %d: epoch %d of %d selected, val score %.6f",
                    fold.name, seed, out.best_epoch, len(out.history), out.best_score,
                )  # fmt: skip
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
            write_history(history, run_path / "history.parquet")
        atomic_write_text(run_path / "model.json", json.dumps(self._model_doc(loader, folds, seeds), indent=2) + "\n")
        return results

    def _train_one(self, loader: DataLoader, fold: Fold, seed: int, day_weights: torch.Tensor) -> _Seed:
        """v27 train_one_fold (trainer.py:108-206) on one fold and seed."""
        exp, tr, dev = self.exp, self.exp.training, self.device
        use_amp = dev.type == "cuda"
        seed_all(seed)
        # Built on CPU, then moved, as v27 does: the init draws come from the CPU generator on every device.
        model = Model.load(exp.architecture.name, exp.architecture.params, inputs=loader.model_inputs).to(dev)
        loss_fn = Loss.load(exp.loss.name, exp.loss.params)
        selector = Selector.load(exp.selection.name, exp.selection.params)
        opt = torch.optim.AdamW(model.parameters(), lr=tr.lr, weight_decay=tr.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="max", factor=PLATEAU_FACTOR, patience=PLATEAU_PATIENCE, min_lr=PLATEAU_MIN_LR
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_score, best_epoch, wait = -np.inf, 0, 0
        best_state: dict[str, torch.Tensor] | None = None
        history: list[dict] = []
        for epoch in range(1, tr.max_epochs + 1):
            model.train()
            total = torch.zeros((), device=dev)
            n_batches = 0
            batches = loader.batches(
                fold.train, shuffle=tr.shuffle, subsample=tr.subsample_stocks, batch_dates=tr.batch_dates
            )
            for batch, labels in batches:
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    scores = model(batch)
                y, valid = labels["train"]
                loss = loss_fn(scores.float(), y, valid, day_weights[batch.rows])
                peer_ent = getattr(model, "last_peer_entropy", None)
                ent_lam = getattr(model, "entropy_reg_lambda", 0.0)
                if peer_ent is not None and ent_lam > 0.0:
                    # Negative sign maximizes peer entropy (disperses attention-sink hubs).
                    loss = loss - ent_lam * peer_ent.float()
                if not torch.isfinite(loss):
                    continue
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), tr.grad_clip)
                scaler.step(opt)
                scaler.update()
                total += loss.detach()
                n_batches += 1

            metrics = self._validate(model, loader, fold, selector, use_amp)
            score = metrics["score"]
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": float(total) / max(n_batches, 1),
                    "val_ic": float(metrics.get("val_ic", float("nan"))),
                    "val_tail_ic": float(metrics.get("val_tail_ic", float("nan"))),
                    "val_score": float(score),
                    "lr": float(opt.param_groups[0]["lr"]),
                    "selected": False,
                }
            )
            sched.step(score)
            if score > best_score:
                best_score, best_epoch, wait = score, epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= tr.patience:
                    break

        if best_state is None:
            # v27 then predicts with the last epoch's weights; save those.
            log.warning("%s seed %d: no epoch scored above -inf; keeping the last epoch's weights", fold.name, seed)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            history[best_epoch - 1]["selected"] = True
        return _Seed(best_state, history, best_epoch, float(best_score))

    @torch.no_grad()
    def _validate(
        self, model: Model, loader: DataLoader, fold: Fold, selector: Selector, use_amp: bool
    ) -> dict[str, float]:
        """Selector metrics on the validation block, scored in eval mode in chronological chunks (T16, T17).

        v27 averages per-day metrics computed batch by batch; pooled days give the same per-day vectors (notes-p2 §6).
        """
        model.eval()
        scores, ys, valids = [], [], []
        batches = loader.batches(fold.val, shuffle=False, subsample=None, batch_dates=self.exp.training.batch_dates)
        for batch, labels in batches:
            with torch.amp.autocast("cuda", enabled=use_amp):
                scores.append(model(batch).float())
            y, valid = labels["eval"]
            ys.append(y)
            valids.append(valid)
        if not scores:
            k = loader.tables.features["slots"].shape[1]
            empty = torch.empty((0, k), device=loader.device)
            return dict(selector(empty, empty, empty.bool()))
        return dict(selector(torch.cat(scores), torch.cat(ys), torch.cat(valids)))

    def _model_doc(self, loader: DataLoader, folds: list[Fold], seeds: list[int]) -> dict:
        """model.json (M11): what rebuilds each model and cuts the batches it was trained on, from the same tables."""
        exp, inputs, manifest = self.exp, loader.model_inputs, loader.tables.features_manifest
        calendar = np.asarray(loader.tables.features["calendar"])
        return {
            "architecture": {"name": exp.architecture.name, "params": dict(exp.architecture.params)},
            "calibration": {"name": exp.calibration.name, "params": dict(exp.calibration.params)},
            "inputs": {"n_features": inputs.n_features, "market_dims": inputs.market_dims, "lookback": inputs.lookback},
            "features": list(manifest["names"]),
            "market_dims": manifest["market_dims"],
            "batch_dates": exp.training.batch_dates,
            "lookback": exp.inputs.lookback,
            "max_missing": exp.inputs.max_missing,
            "tables": dict(loader.tables.keys),
            "data_run_id": loader.data_run_id,
            "folds": [f.name for f in folds],
            "fold_dates": {f.name: block_dates(f, calendar) for f in folds},
            "seeds": seeds,
            "period": _period(loader),
            # They decide the trained bits (T9, T18); a predictor on others warns that its scores may differ.
            "runtime": {"device": str(self.device), "threads": self.threads},
        }


def _period(loader: DataLoader) -> dict[str, str]:
    """The data run's period (ISO dates), as the run's records keep it."""
    return {"start": loader.period.start.isoformat(), "end": loader.period.end.isoformat()}


def write_history(rows: list[dict], path: Path) -> None:
    """history.parquet from the rows so far, replaced in one step: a crash while writing keeps the previous file."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        pl.DataFrame(rows, schema=HISTORY_SCHEMA, orient="row").write_parquet(tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
