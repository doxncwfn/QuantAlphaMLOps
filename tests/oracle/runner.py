"""Run the frozen v27 oracle on synthetic data, in a subprocess.

v27 reads its config at import time (v27/config.py), so each run gets a fresh interpreter
whose V27_CONFIG points at a config written for that run only.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[2]
ORACLE_ROOT = REPO / "oracles" / "v27_a5ad0d9"
DRIVER = Path(__file__).with_name("driver.py")
SYNTH = Path(__file__).with_name("v27_synth.yaml")


def _merge(base: dict, over: Mapping[str, Any]) -> dict:
    out = copy.deepcopy(base)
    for key, value in over.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def run_oracle(
    stage: str,
    *,
    warehouse: Path,
    workdir: Path,
    overrides: Mapping[str, Any] | None = None,
    args: Mapping[str, Any] | None = None,
    qh_files: Mapping[str, Path] | None = None,
) -> Path:
    """Run one driver stage; `args`, when given, is written to workdir/<stage>_args.json for the stage to read.

    `qh_files` ({file name: source path}), when given, replaces workdir/qh_v7/ with copies of these files: v27's
    portfolio stages read the predictions and the dataset cache from `paths.qh_v7_dir`, not from where its training
    stage wrote them (notes-p3 §2.1).
    """
    # The subprocess runs with cwd=workdir, where a relative path would resolve a second time.
    warehouse, workdir = Path(warehouse).resolve(), Path(workdir).resolve()
    cfg = yaml.safe_load((ORACLE_ROOT / "config" / "v27.yaml").read_text())
    cfg = _merge(cfg, yaml.safe_load(SYNTH.read_text()))
    cfg = _merge(cfg, overrides or {})
    cfg["paths"].update(
        warehouse_path=str(warehouse),
        qh_v7_dir=str(workdir / "qh_v7"),
        output_dir=str(workdir / "v27_out"),
    )
    workdir.mkdir(parents=True, exist_ok=True)
    config_path = workdir / "v27.yaml"
    config_path.write_text(yaml.safe_dump(cfg, default_flow_style=False, sort_keys=False))
    # A reused workdir must not mix this run's arrays with an older run's.
    shutil.rmtree(workdir / "out" / stage, ignore_errors=True)
    # Nor an older run's stage arguments (the train stage refuses to run without its own).
    args_path = workdir / f"{stage}_args.json"
    args_path.unlink(missing_ok=True)
    if args is not None:
        args_path.write_text(json.dumps(dict(args), indent=2))
    if qh_files is not None:
        qh = workdir / "qh_v7"
        shutil.rmtree(qh, ignore_errors=True)
        qh.mkdir()
        for name, src in qh_files.items():
            shutil.copyfile(src, qh / name)
    env = dict(os.environ, PYTHONPATH=str(ORACLE_ROOT), V27_CONFIG=str(config_path))
    # cwd=workdir: any path v27 leaves relative resolves inside the workdir, never the repo's data/.
    proc = subprocess.run(
        [sys.executable, str(DRIVER), stage, str(workdir)],
        env=env,
        capture_output=True,
        text=True,
        cwd=workdir,
    )
    (workdir / f"{stage}.log").write_text(proc.stdout + proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"oracle stage {stage!r} failed:\n{proc.stderr[-4000:]}")
    return workdir / "out" / stage
