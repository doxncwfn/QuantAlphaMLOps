"""Model experiments in a temporary qam root: experiment files, env, and `qam data` runs for oracle train configs."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
import yaml

from qam import cli
from qam.common import config as cfg
from qam.common.config import load_experiment
from qam.model.dataloader import DataLoader
from qam.model.experiment import ModelExperiment
from qam.model.trainer import FoldResult, Trainer
from tests.oracle.parity import PARITY_THREADS, TRAIN_CONFIGS, qam_data_section, qam_model_sections, train_overrides

THREADS_BEFORE_FIT = 1  # fit must switch to QAM_THREADS (PARITY_THREADS), or the parity tests fail


def experiment(v27_overrides: dict, *, experiment: str = "risk_t5", n_seeds: int = 1) -> dict:
    """The whole qam model experiment equivalent to v27 with these overrides (run_oracle's form)."""
    return {
        "data": qam_data_section(v27_overrides),
        **qam_model_sections(v27_overrides, experiment=experiment, n_seeds=n_seeds),
    }


def write_experiment(exp_dir: Path, name: str, exp: dict) -> None:
    (exp_dir / f"{name}.yaml").write_text(yaml.safe_dump(exp, default_flow_style=False, sort_keys=False))


def set_env(mp: pytest.MonkeyPatch, root: Path, warehouse: Path | None = None) -> Path:
    """Point the experiment folders, the warehouse, the tables and the runs at `root`; returns the experiment dir."""
    exp_dir = root / "experiments"
    exp_dir.mkdir(exist_ok=True)
    mp.setattr(cfg, "EXPERIMENT_DIRS", {t: str(exp_dir) for t in ("data", "train", "portfolio")})
    mp.setenv("QAM_WAREHOUSE", str(warehouse or root / "no_warehouse.duckdb"))
    mp.setenv("QAM_DATA_ROOT", str(root / "data"))
    mp.setenv("QAM_RUNS_ROOT", str(root / "runs"))
    return exp_dir


def build_data_run(
    mp: pytest.MonkeyPatch, config_id: str, root: Path, warehouse: Path
) -> tuple[ModelExperiment, dict, str]:
    """`qam data` for the qam experiment of an oracle train config, under `root` (env set on `mp`).

    Returns the experiment as `qam train` loads it, its resolved form, and its name.
    """
    run = TRAIN_CONFIGS[config_id]
    exp_dir = set_env(mp, root, warehouse)
    name = f"synth_{config_id}"
    write_experiment(
        exp_dir, name, experiment(train_overrides(config_id), experiment=run.experiment, n_seeds=run.n_seeds)
    )
    assert cli.main(["data", name]) == 0
    exp, resolved = load_experiment("train", name, ModelExperiment)
    return exp, resolved, name


@dataclass(frozen=True)
class Trained:
    """A qam training run of an oracle train config: its data run, loader, trainer and outputs."""

    exp: ModelExperiment
    name: str
    root: Path  # QAM_DATA_ROOT, QAM_RUNS_ROOT and the experiment dir live under it
    warehouse: Path
    loader: DataLoader
    trainer: Trainer
    results: list[FoldResult]
    run_path: Path


def fit_run(config_id: str, root: Path, warehouse: Path) -> Trained:
    """`qam data` then Trainer.fit on CPU with QAM_THREADS = PARITY_THREADS, under `root` (env restored after).

    Torch is set to THREADS_BEFORE_FIT first, so the run only matches the oracle if fit applies QAM_THREADS.
    """
    with pytest.MonkeyPatch.context() as mp:
        exp, resolved, name = build_data_run(mp, config_id, root, warehouse)
        loader = DataLoader.from_experiment(exp, name)
        mp.setenv("QAM_DEVICE", "cpu")
        mp.setenv("QAM_THREADS", str(PARITY_THREADS))
        torch.set_num_threads(THREADS_BEFORE_FIT)
        trainer = Trainer(exp, resolved, name)
        run_path = root / "run"
        run_path.mkdir()
        results = trainer.fit(loader, run_path)
    return Trained(exp, name, root, warehouse, loader, trainer, results, run_path)


@dataclass(frozen=True)
class RoleRuns:
    """Fabricated qam train runs, one per portfolio role, under `root` (see fabricate_role_runs)."""

    root: Path
    warehouse: Path
    experiments: dict[str, str]  # role -> train experiment name
    runs: dict[str, Path]  # role -> runs/train/<id>
    data_runs: dict[str, str]  # role -> the data run id its model.json names

    def env(self, mp: pytest.MonkeyPatch) -> Path:
        """Point qam's experiment dirs, warehouse, tables and runs at `root` (as when the runs were made)."""
        return set_env(mp, self.root, self.warehouse)


def fabricate_role_runs(
    root: Path,
    warehouse: Path,
    v27_overrides: dict,
    predictions: dict[str, Path],
    *,
    prefix: str,
    n_seeds: dict[str, int] | None = None,
) -> RoleRuns:
    """qam train runs for the P3 stage parity tests, carrying predictions instead of trained weights (plan Q12).

    Per role: the experiment `<prefix>_<role>` (training.target per role, v27's `experiments` spec), a real
    `qam data` run on `warehouse`, then a train run dir made by the same `Run` as `qam train` (meta.json done, with
    the data run, its table keys and period; experiment.resolved.yaml), `model.json` as Trainer writes it (folds of
    this data run, runtime cpu / PARITY_THREADS), `predictions.parquet` copied from `predictions[role]` (the oracle's
    v27 file; P2 proved qam's own bit-equal) and `gate_alpha.parquet` when the oracle wrote one next to it. There are
    no `models/`: Predictor.from_run cannot load these runs.
    """
    exps = {
        f"{prefix}_{role}": experiment(v27_overrides, experiment=role, n_seeds=(n_seeds or {}).get(role, 1))
        for role in predictions
    }
    return _fabricate(root, warehouse, {role: f"{prefix}_{role}" for role in predictions}, exps, predictions, True)


def fabricate_nb_role_runs(
    root: Path, warehouse: Path, overrides: dict, predictions: dict[str, Path], *, prefix: str
) -> RoleRuns:
    """fabricate_role_runs for the "v27 fixed" notebook (P5): per role, the shipped `v27pit_<role>` experiment with a
    notebook setup's cell-2 `overrides` (tests.qam_nb298.nb_experiment), saved as `<prefix>_<role>`.

    `predictions[role]` is a file in qam's PREDICTIONS_SCHEMA (`nb_predictions_as_qam` converts the notebook's).
    model.json's `folds` are the predictions' fold names and `fold_dates` is empty: the notebook clamps fold bounds
    that qam's walk_forward_folds rejects (notes-p5 §4; nb_pf_crafted tests from START), and the portfolio stage
    reads only the tables, period and lookback of model.json."""
    from tests.qam_nb298 import nb_experiment

    names = {role: f"{prefix}_{role}" for role in predictions}
    exps = {names[role]: nb_experiment(f"v27pit_{role}", overrides) for role in predictions}
    return _fabricate(root, warehouse, names, exps, predictions, False)


def nb_predictions_as_qam(src: Path, dst: Path) -> Path:
    """The notebook's predictions file (pandas, `date` a timestamp at midnight) in qam's PREDICTIONS_SCHEMA, row order
    kept; the date cast is checked to lose nothing."""
    import polars as pl

    from qam.model.predictor import PREDICTIONS_SCHEMA

    frame = pl.read_parquet(src)
    out = frame.with_columns(pl.col("date").cast(pl.Date)).select(list(PREDICTIONS_SCHEMA)).cast(PREDICTIONS_SCHEMA)
    if not out["date"].cast(frame["date"].dtype).equals(frame["date"]):
        raise ValueError(f"{src}: dates are not whole days")
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(dst)
    return dst


def _fabricate(
    root: Path,
    warehouse: Path,
    names: dict[str, str],
    exps: dict[str, dict],
    predictions: dict[str, Path],
    qam_folds: bool,
) -> RoleRuns:
    """One fabricated train run per role (fabricate_role_runs' docstring) of the experiment `exps[names[role]]`;
    model.json's folds are qam's for this data run, or with `qam_folds` False the predictions' fold names."""
    import shutil

    import polars as pl

    from qam.common.io import atomic_write_text
    from qam.common.runs import Run
    from qam.common.versions import library_versions
    from qam.model.predictor import GATE_ALPHA_FILE, PREDICTIONS_FILE, PREDICTIONS_SCHEMA
    from qam.model.trainer import _period

    experiments, runs, data_runs = {}, {}, {}
    with pytest.MonkeyPatch.context() as mp:
        exp_dir = set_env(mp, root, warehouse)
        for role, src in predictions.items():
            name = names[role]
            write_experiment(exp_dir, name, exps[name])
            assert cli.main(["data", name]) == 0
            exp, resolved = load_experiment("train", name, ModelExperiment)
            data_run = DataLoader.data_run(exp, name)
            loader = DataLoader.from_experiment(exp, name, data_run=data_run)
            trainer = Trainer(exp, resolved, name)
            trainer.device, trainer.threads = torch.device("cpu"), PARITY_THREADS
            preds = pl.read_parquet(src)
            if preds.schema != pl.Schema(PREDICTIONS_SCHEMA):
                raise ValueError(f"{src}: schema {preds.schema} is not qam's {PREDICTIONS_SCHEMA}")
            with Run.start("train", name, resolved, inputs=[data_run.name]) as run:
                run.set_meta(
                    data={**loader.tables.keys, "data_run": loader.data_run_id, "period": _period(loader)},
                    env={**library_versions(), "device": "cpu", "threads": PARITY_THREADS},
                    fabricated_from=str(src),
                )
                seeds = [exp.training.seed + s for s in range(exp.training.n_seeds)]
                if qam_folds:
                    doc = trainer._model_doc(loader, loader.folds(), seeds)
                else:
                    doc = trainer._model_doc(loader, [], seeds)
                    doc["folds"] = preds["fold"].unique().sort().to_list()
                atomic_write_text(run.path / "model.json", json.dumps(doc, indent=2) + "\n")
                shutil.copyfile(src, run.path / PREDICTIONS_FILE)
                gate = Path(src).with_name(f"gate_alpha_{role}.parquet")
                if gate.is_file():
                    shutil.copyfile(gate, run.path / GATE_ALPHA_FILE)
            experiments[role], runs[role], data_runs[role] = name, run.path, loader.data_run_id
    return RoleRuns(root, warehouse, experiments, runs, data_runs)
