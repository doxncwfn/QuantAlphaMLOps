import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from tests.oracle import runner
from tests.oracle.runner import DRIVER, ORACLE_ROOT, run_oracle


@pytest.fixture(scope="module")
def dataset_out(synth_warehouse, tmp_path_factory):
    workdir = tmp_path_factory.mktemp("oracle")
    stale = workdir / "out" / "dataset" / "stale.npy"
    stale.parent.mkdir(parents=True)
    np.save(stale, np.zeros(1))
    return run_oracle("dataset", warehouse=synth_warehouse, workdir=workdir)


def _driver(tmp_path, config):
    # cwd is a scratch dir so that no relative default of v27 can reach the real warehouse.
    env = {k: v for k, v in os.environ.items() if k != "V27_CONFIG"}
    env["PYTHONPATH"] = str(ORACLE_ROOT)
    if config is not None:
        env["V27_CONFIG"] = str(config)
    return subprocess.run(
        [sys.executable, str(DRIVER), "dataset", str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )


def test_dataset_stage_runs(dataset_out):
    meta = json.loads((dataset_out / "meta.json").read_text())
    assert meta["arrays"]["X_dense"]["shape"][-1] == 34
    assert meta["arrays"]["Xn_g"]["dtype"] == "float16"
    assert meta["scalars"]["N"] > 0
    assert len(meta["arrays"]["decision_indices"]["shape"]) == 1
    assert meta["arrays"]["decision_indices"]["shape"][0] > 0


def test_dataset_stage_pins_walk_forward_folds_and_universe(dataset_out):
    folds = json.loads((dataset_out / "meta.json").read_text())["folds"]
    assert len(folds) >= 2
    for fold in folds:
        assert fold["train"] > 0 and fold["val"] > 0 and fold["test"] > 0, fold
    slots = np.load(dataset_out / "slots.npy")
    decisions = np.load(dataset_out / "decision_indices.npy")
    assert (slots[decisions] >= 0).sum(1).min() > 0


def test_run_oracle_clears_stale_outputs(dataset_out):
    assert not (dataset_out / "stale.npy").exists()


def test_run_oracle_runs_inside_the_workdir(tmp_path, monkeypatch):
    seen = {}

    def fake_run(cmd, **kwargs):
        seen.update(kwargs)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    run_oracle("dataset", warehouse=tmp_path / "w.duckdb", workdir=tmp_path / "wd")
    assert seen["cwd"] == tmp_path / "wd"


def test_run_oracle_resolves_relative_paths(tmp_path, monkeypatch):
    # The subprocess runs with cwd=workdir, so a relative workdir or warehouse would resolve twice.
    seen = {}

    def fake_run(cmd, **kwargs):
        seen.update(cmd=cmd, **kwargs)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    monkeypatch.chdir(tmp_path)
    out = run_oracle("dataset", warehouse=Path("w.duckdb"), workdir=Path("wd"))
    assert seen["cwd"] == tmp_path / "wd" and seen["cwd"].is_absolute()
    assert seen["cmd"][-1] == str(tmp_path / "wd")
    assert out == tmp_path / "wd" / "out" / "dataset"
    cfg = yaml.safe_load((tmp_path / "wd" / "v27.yaml").read_text())
    assert cfg["paths"]["warehouse_path"] == str(tmp_path / "w.duckdb")
    assert cfg["paths"]["output_dir"] == str(tmp_path / "wd" / "v27_out")


def test_driver_refuses_default_config(tmp_path):
    proc = _driver(tmp_path, None)
    assert proc.returncode != 0
    assert "V27_CONFIG" in proc.stderr


def test_driver_refuses_a_missing_config_file(tmp_path):
    missing = tmp_path / "nope" / "v27.yaml"
    proc = _driver(tmp_path, missing)
    assert proc.returncode != 0
    assert str(missing) in proc.stderr


def test_driver_refuses_an_empty_config_file(tmp_path):
    empty = tmp_path / "v27.yaml"
    empty.write_text("")
    proc = _driver(tmp_path, empty)
    assert proc.returncode != 0
    assert f"{empty} is empty" in proc.stderr
