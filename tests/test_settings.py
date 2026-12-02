from pathlib import Path

import pytest

from qam.common.errors import ConfigError
from qam.common.settings import settings

QAM_VARS = ("QAM_WAREHOUSE", "QAM_DATA_ROOT", "QAM_RUNS_ROOT", "QAM_WANDB", "QAM_DEVICE", "QAM_THREADS")
REPO = Path(__file__).resolve().parents[1]


def _clear(monkeypatch):
    for var in QAM_VARS:
        monkeypatch.delenv(var, raising=False)


def test_settings_defaults(monkeypatch):
    _clear(monkeypatch)
    s = settings()
    assert s.warehouse == REPO / "data" / "warehouse" / "russell1000.duckdb"
    assert s.data_root == REPO / "data"
    assert s.runs_root == REPO / "runs"
    assert s.wandb is False
    assert s.device == "auto" and s.threads is None


def test_defaults_do_not_follow_the_working_directory(monkeypatch, tmp_path):
    _clear(monkeypatch)
    monkeypatch.chdir(tmp_path)
    s = settings()
    assert (s.warehouse, s.data_root, s.runs_root) == (
        REPO / "data" / "warehouse" / "russell1000.duckdb",
        REPO / "data",
        REPO / "runs",
    )


def test_relative_env_value_resolves_against_the_working_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("QAM_DATA_ROOT", "mydata")
    assert settings().data_root == tmp_path.resolve() / "mydata"


def test_settings_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("QAM_RUNS_ROOT", str(tmp_path / "r"))
    monkeypatch.setenv("QAM_WANDB", "1")
    s = settings()
    assert s.runs_root == tmp_path / "r"
    assert s.wandb is True


def test_settings_wandb_only_on_one(monkeypatch):
    monkeypatch.setenv("QAM_WANDB", "0")
    assert settings().wandb is False


@pytest.mark.parametrize("value", ["auto", "cpu", "cuda"])
def test_settings_device(monkeypatch, value):
    monkeypatch.setenv("QAM_DEVICE", value)
    assert settings().device == value


def test_settings_threads(monkeypatch):
    monkeypatch.setenv("QAM_THREADS", "3")
    assert settings().threads == 3
    monkeypatch.setenv("QAM_THREADS", "")
    assert settings().threads is None


@pytest.mark.parametrize(
    "var, value", [("QAM_DEVICE", "gpu"), ("QAM_DEVICE", "CUDA:0"), ("QAM_THREADS", "0"), ("QAM_THREADS", "four")]
)
def test_settings_reject_bad_device_and_threads(monkeypatch, var, value):
    monkeypatch.setenv(var, value)
    with pytest.raises(ConfigError, match=var):
        settings()
