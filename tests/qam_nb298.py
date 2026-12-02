"""qam's side of the "v27 fixed" notebook parity tests (oracles/nb_v27_fixed_298035e): `qam data` runs in a temporary
root, and the qam experiment of a notebook setup.

The notebook side (driver, setups, dumps) is tests/oracle/nb298.py. A setup's overrides are cell-2 constants;
`nb_experiment` maps them onto a shipped qam experiment file, as tests/oracle/parity.py's `qam_data_section` and
`qam_model_sections` do for v27's config.
"""
from __future__ import annotations

import datetime as dt
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml

from qam import cli
from qam.common import config as cfg
from tests.test_processor import _env, _read, _runs, _write

NB_BURN_IN_ROWS = 300  # the notebook's `first_idx - 300` (NB:395)

# Cell-2 constant -> the experiment-file paths that carry it, value for value. Not here: TRAIN_SUBSAMPLE (a rule,
# in `nb_experiment`), FEATURE_NORM and EXPERIMENTS (names that differ: the notebook's "rankgauss" is qam's
# rankgauss_mid; a role's targets live in its own file), and the constants with no model-experiment counterpart
# (FEATURE_CLIP, VOL_FLOOR, MIN_STOCKS, HIT_Q are code constants; the rest are portfolio or Colab settings).
NB_YAML_PATHS: dict[str, tuple[tuple[str, ...], ...]] = {
    "START_DATE": (("data", "period", "start"),),
    "TEST_END": (("data", "period", "end"),),
    "K": (("data", "universe", "top_k"),),
    "BUFFER_RATIO": (("data", "universe", "buffer"),),
    "TTL": (("data", "universe", "refresh_days"),),
    "X_WIN": (("data", "universe", "dv_window"),),
    "Y_WIN": (("data", "universe", "history_window"),),
    "MKT_WINDOWS": (("data", "market_state", "params", "windows"),),
    "LOOKBACK": (("inputs", "lookback"),),
    "MAX_MISSING": (("inputs", "max_missing"),),
    "TEST_START": (("splits", "test_start"),),
    "N_FOLDS": (("splits", "n_folds"),),
    "VAL_DAYS": (("splits", "val_days"),),
    "EMBARGO": (("splits", "embargo"),),
    "HIDDEN_DIM": (("architecture", "params", "hidden"),),
    "LSTM_LAYERS": (("architecture", "params", "lstm_layers"),),
    "TFM_LAYERS": (("architecture", "params", "tfm_layers"),),
    "HEADS": (("architecture", "params", "heads"),),
    "DROPOUT": (("architecture", "params", "dropout"),),
    "GATE_TEMP": (("architecture", "params", "gate_temp"),),
    "SOFT_TAU": (("loss", "params", "tau"),),
    "TAIL_Q": (("selection", "params", "tail_q"), ("evaluation", "tail_q")),
    "TAIL_IC_LAMBDA": (("selection", "params", "lam"),),
    "SEED": (("training", "seed"),),
    "N_SEEDS": (("training", "n_seeds"),),
    "MAX_EPOCHS": (("training", "max_epochs"),),
    "PATIENCE": (("training", "patience"),),
    "LR": (("training", "lr"),),
    "WEIGHT_DECAY": (("training", "weight_decay"),),
    "BATCH_DATES": (("training", "batch_dates"),),
    "TIME_DECAY_HALFLIFE": (("training", "time_decay_halflife"),),
}
_DATE_CONSTANTS = ("START_DATE", "TEST_END", "TEST_START")
_IGNORED = ("RESUME",)  # the notebook's dataset-cache switch; qam's table store keys its own cache


def nb_yaml_value(name: str, value: Any) -> Any:
    """A cell-2 constant's value as the experiment file holds it (dates as dates, tuples as lists)."""
    if name in _DATE_CONSTANTS:
        return dt.date.fromisoformat(str(value))
    return list(value) if isinstance(value, (list, tuple)) else value


def get_path(d: Mapping, path: tuple[str, ...]) -> Any:
    for key in path:
        d = d[key]
    return d


def nb_experiment(name: str, overrides: Mapping[str, Any]) -> dict:
    """The shipped model experiment `name` with a notebook setup's cell-2 overrides applied (the file's form)."""
    exp = yaml.safe_load((cfg.PACKAGE_ROOT / "model" / "experiments" / f"{name}.yaml").read_text())
    unknown = set(overrides) - set(NB_YAML_PATHS) - {"TRAIN_SUBSAMPLE", *_IGNORED}
    if unknown:
        raise KeyError(f"no experiment-file path for the notebook constants {sorted(unknown)}")
    for const, value in overrides.items():
        for path in NB_YAML_PATHS.get(const, ()):
            get_path(exp, path[:-1])[path[-1]] = nb_yaml_value(const, value)
    if "TRAIN_SUBSAMPLE" in overrides:
        sub, k = int(overrides["TRAIN_SUBSAMPLE"]), exp["data"]["universe"]["top_k"]
        # The notebook draws a randperm subset only when sub_k < the slot count, as v27 (T12): otherwise qam's null.
        exp["training"]["subsample_stocks"] = sub if sub < k else None
    return exp


def nb_universe_params(meta: dict) -> dict:
    """qam's universe keywords for a notebook run, from its cell-2 constants after the overrides."""
    c = meta["constants"]
    return {
        "top_k": int(c["K"]),
        "buffer": float(c["BUFFER_RATIO"]),
        "refresh_days": int(c["TTL"]),
        "dv_window": int(c["X_WIN"]),
        "history_window": int(c["Y_WIN"]),
        "burn_in_rows": NB_BURN_IN_ROWS,
    }


def data_section(
    start: str, end: str, universe: dict, features: str, windows=(1, 5, 20, 60), normalizer: str = "rankgauss"
) -> dict:
    """A qam `data:` section (tests/test_processor.py's form); the oracle tests that compare r_mkt and raw only
    accept any shipped normalizer."""
    return {
        "period": {"start": start, "end": end},
        "universe": dict(universe),
        "features": {"name": features, "params": {}},
        "market_state": {"name": "v27_mkt7", "params": {"windows": [int(w) for w in windows]}},
        "normalizer": {"name": normalizer},
    }


def nb_data_section(meta: dict, *, normalizer: str = "rankgauss") -> dict:
    """The v27_f34_pit `data:` section of a notebook run (its period, universe and market windows)."""
    c = meta["constants"]
    return data_section(
        c["START_DATE"], c["TEST_END"], nb_universe_params(meta), "v27_f34_pit", c["MKT_WINDOWS"], normalizer
    )


def _run_data(root: Path, warehouse: Path, name: str, write) -> tuple[dict, tuple[dict, dict], tuple[dict, dict]]:
    """(run meta, (features, manifest), (targets, manifest)) of `qam data <name>` through the CLI under `root`,
    after `write(exp_dir)` wrote the experiment file. The tables are read while the env still points at `root`."""
    with pytest.MonkeyPatch.context() as mp:
        exp_dir = _env(mp, root, warehouse)
        write(exp_dir)
        before = set(_runs(root))
        assert cli.main(["data", name]) == 0
        (meta_file,) = set(_runs(root)) - before
        meta = json.loads(meta_file.read_text())
        return meta, _read("features", meta["data"]["features"]), _read("targets", meta["data"]["targets"])


def qam_data(root: Path, warehouse: Path, name: str, section: dict) -> tuple[dict, dict]:
    """(features arrays, manifest) of `qam data <name>` for a `data:` section (with the P2 placeholders)."""
    return _run_data(root, warehouse, name, lambda exp_dir: _write(exp_dir, name, section))[1]


def qam_data_experiment(root: Path, warehouse: Path, name: str, exp: dict) -> tuple[dict, dict, dict]:
    """(run meta, features arrays, targets arrays) of `qam data <name>` for a whole experiment file `exp`."""

    def write(exp_dir: Path) -> None:
        text = yaml.safe_dump(exp, default_flow_style=False, sort_keys=False)
        (exp_dir / f"{name}.yaml").write_text(text)

    meta, (features, _), (targets, _) = _run_data(root, warehouse, name, write)
    return meta, features, targets
