"""One directory per command run, never overwritten.

runs/<task>/<UTC>_<experiment>_<hash6>/
  experiment.resolved.yaml   the experiment after overrides, enough to rerun it
  meta.json                  what the run is, where its inputs came from, how it ended
  run.log                    text log (DEBUG); the console gets INFO

Numbers go to parquet/json files written by the executors, never parsed back from run.log.
"""
from __future__ import annotations

import datetime as dt
import importlib.metadata
import json
import logging
import platform
import subprocess
import sys
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from qam.common.config import content_hash
from qam.common.errors import ConfigError
from qam.common.io import atomic_write_text
from qam.common.settings import REPO_ROOT, settings

LOG_FORMAT = "%(asctime)s %(levelname)-5s %(name)s  %(message)s"
log = logging.getLogger("qam.runs")


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def _git() -> dict | None:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return {"sha": sha, "dirty": bool(dirty)}


def _version(dist: str) -> str | None:
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


class Run:
    def __init__(self, task: str, experiment: str, resolved: dict, inputs: Sequence[str]):
        self.task, self.experiment, self.resolved = task, experiment, resolved
        self.inputs = list(inputs)
        self.log = logging.getLogger(f"qam.run.{task}")
        self._handlers: list[logging.Handler] = []
        self._saved_logger: tuple[int, bool] | None = None
        self._wandb: Any = None

    @classmethod
    def start(cls, task: str, experiment: str, resolved: dict, *, inputs: Sequence[str] = ()) -> Run:
        return cls(task, experiment, resolved, inputs)

    def _make_dir(self) -> None:
        root = settings().runs_root / self.task
        root.mkdir(parents=True, exist_ok=True)
        base = f"{self._started:%Y%m%dT%H%M%SZ}_{self.experiment}_{content_hash(self.resolved)[:6]}"
        name, n = base, 1
        while True:
            try:
                (root / name).mkdir()
                break
            except FileExistsError:
                n += 1
                name = f"{base}_{n}"
        self.id, self.path = name, root / name

    def _write_meta(self) -> None:
        atomic_write_text(self.path / "meta.json", json.dumps(self._meta, indent=2) + "\n")

    def set_meta(self, **fields: Any) -> None:
        self._meta.update(fields)
        self._write_meta()

    def _attach_logging(self) -> None:
        logger = logging.getLogger("qam")
        self._saved_logger = (logger.level, logger.propagate)
        logger.setLevel(logging.DEBUG)
        # The run's own console handler prints INFO; propagating too would print each line twice
        # under a root handler (basicConfig) and leak DEBUG into it.
        logger.propagate = False
        fmt = logging.Formatter(LOG_FORMAT)
        console = logging.StreamHandler(sys.stderr)
        console.setLevel(logging.INFO)
        file = logging.FileHandler(self.path / "run.log")
        file.setLevel(logging.DEBUG)
        for handler in (console, file):
            handler.setFormatter(fmt)
            logger.addHandler(handler)
            self._handlers.append(handler)

    def _detach_logging(self) -> None:
        logger = logging.getLogger("qam")
        for handler in self._handlers:
            logger.removeHandler(handler)
            handler.close()
        self._handlers.clear()
        if self._saved_logger is not None:
            level, logger.propagate = self._saved_logger
            logger.setLevel(level)
            self._saved_logger = None

    def __enter__(self) -> Run:
        wandb = None
        if settings().wandb:
            # Imported before the run dir exists, so a missing optional dependency leaves nothing behind.
            import wandb
        self._started = _now()
        self._make_dir()
        self._meta = {
            "run_id": self.id,
            "task": self.task,
            "experiment": self.experiment,
            "status": "running",
            "started": self._started.isoformat(),
            "finished": None,
            "git": None,
            "data": {},
            "inputs": self.inputs,
            "env": {"python": platform.python_version(), "torch": _version("torch")},
            "error": None,
        }
        try:
            self._meta["git"] = _git()
            atomic_write_text(
                self.path / "experiment.resolved.yaml",
                yaml.safe_dump(self.resolved, default_flow_style=False, sort_keys=False),
            )
            self._write_meta()
            self._attach_logging()
            if wandb is not None:
                self._wandb = wandb.init(name=self.id, config=self.resolved, job_type=self.task)
            self.log.info("run %s started", self.id)
        except BaseException:
            # The dir exists: record the failure in it and undo the logging, as __exit__ would.
            self.__exit__(*sys.exc_info())
            raise
        return self

    def log_scalars(self, step: int, **values: float) -> None:
        if self._wandb is not None:
            self._wandb.log(values, step=step)

    def __exit__(self, exc_type, exc, tb) -> bool:
        try:
            if exc is None:
                self._meta["status"] = "done"
                self.log.info("run %s done", self.id)
            else:
                self._meta["status"] = "failed"
                self._meta["error"] = "".join(traceback.format_exception(exc_type, exc, tb))
                self.log.error("run %s failed: %s", self.id, exc)
            self._meta["finished"] = _now().isoformat()
            self._write_meta()
            if self._wandb is not None:
                self._wandb.finish(exit_code=0 if exc is None else 1)
        finally:
            self._detach_logging()
        return False


def latest_done(task: str, experiment: str) -> Path:
    """Newest finished run of an experiment; failed or running runs are never returned."""
    root = settings().runs_root / task
    found = []
    for meta_file in root.glob("*/meta.json"):
        try:
            meta = json.loads(meta_file.read_text())
        except (OSError, ValueError) as err:
            log.warning("skipping run %s: unreadable meta.json (%s)", meta_file.parent.name, err)
            continue
        if not isinstance(meta, dict):
            log.warning("skipping run %s: meta.json is not an object", meta_file.parent.name)
            continue
        if meta.get("experiment") == experiment and meta.get("status") == "done":
            started = meta.get("started")
            if not isinstance(started, str):
                # Runs are ordered by this ISO timestamp; without it the run cannot be placed among the others.
                log.warning("skipping run %s: meta.json has no `started` string (%r)", meta_file.parent.name, started)
                continue
            found.append((started, meta_file.parent.name, meta_file.parent))
    if not found:
        raise ConfigError(f"no finished {task} run of experiment {experiment!r} under {root}")
    return max(found)[2]
