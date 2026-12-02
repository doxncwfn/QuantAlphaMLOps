"""Machine-specific paths and switches. The only place that reads environment variables.

Nothing here is part of an experiment: it never enters a hash or a resolved experiment file.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from qam.common.errors import ConfigError

# Defaults hang off the repo root, not the working directory: run from src/, a relative "data"
# would put tables derived from licensed data in src/data/, outside the git-ignored root data/.
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULTS = {
    "QAM_WAREHOUSE": REPO_ROOT / "data" / "warehouse" / "russell1000.duckdb",
    "QAM_DATA_ROOT": REPO_ROOT / "data",
    "QAM_RUNS_ROOT": REPO_ROOT / "runs",
}
DEVICES = ("auto", "cpu", "cuda")  # auto: CUDA when torch sees one, else CPU (model/runtime.py resolves it)


@dataclass(frozen=True)
class Settings:
    warehouse: Path
    data_root: Path
    runs_root: Path
    wandb: bool
    device: str  # QAM_DEVICE, one of DEVICES; the device decides AMP and reproducibility, never the experiment
    threads: int | None  # QAM_THREADS: torch CPU threads for train and predict; None keeps torch's default


def _path(var: str) -> Path:
    # A relative value set in the environment is the user's choice and follows the working directory.
    return Path(os.environ.get(var) or DEFAULTS[var]).expanduser().resolve()


def _device() -> str:
    value = os.environ.get("QAM_DEVICE") or "auto"
    if value not in DEVICES:
        raise ConfigError(f"QAM_DEVICE={value!r}: choose one of {list(DEVICES)}")
    return value


def _threads() -> int | None:
    # Training bits depend on the thread count (notes-p2 T18), so a run can pin it.
    value = os.environ.get("QAM_THREADS")
    if not value:
        return None
    try:
        threads = int(value)
    except ValueError:
        threads = 0
    if threads < 1:
        raise ConfigError(f"QAM_THREADS={value!r}: a whole number of threads >= 1, or unset")
    return threads


def settings() -> Settings:
    """Read on every call so tests and wrappers (Modal) can set the variables late."""
    return Settings(
        warehouse=_path("QAM_WAREHOUSE"),
        data_root=_path("QAM_DATA_ROOT"),
        runs_root=_path("QAM_RUNS_ROOT"),
        wandb=os.environ.get("QAM_WANDB") == "1",
        device=_device(),
        threads=_threads(),
    )
