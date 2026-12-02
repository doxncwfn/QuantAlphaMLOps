import logging
import subprocess
import sys
from pathlib import Path

import pytest

from qam import cli
from qam.common import config as cfg
from qam.common.errors import NotBuiltError
from qam.model.experiment import ModelExperiment
from qam.model.trainer import Trainer
from qam.portfolio.experiment import PortfolioExperiment
from qam.portfolio.simulator import Simulator


@pytest.fixture
def plain_logging(monkeypatch):
    """No logging configured, as on a plain command line, so the CLI adds its own stderr handler.

    pytest puts capture handlers on the root logger (and on non-propagating loggers) around every test call,
    so in-process the CLI would always see a handler; test_cli_prints_errors_once_* check the real thing.
    """
    monkeypatch.setattr(cli.log, "hasHandlers", lambda: False)


@pytest.fixture
def exp_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "EXPERIMENT_DIRS", {t: str(tmp_path) for t in ("data", "train", "portfolio")})
    (tmp_path / "tiny.yaml").write_text("{}\n")
    # `qam train` reads a model experiment: a copy of a shipped one.
    shipped = cfg.PACKAGE_ROOT / "model" / "experiments" / "v27_risk_t5.yaml"
    (tmp_path / "model.yaml").write_text(shipped.read_text())
    return tmp_path


def test_cli_rejects_unknown_task():
    with pytest.raises(SystemExit) as exc:
        cli.main(["evaluate", "x"])
    assert exc.value.code == 2


def test_cli_dates_rejected_for_train():
    with pytest.raises(SystemExit) as exc:
        cli.main(["train", "x", "--start", "2010-01-01"])
    assert exc.value.code == 2


def test_cli_missing_experiment_message(exp_dir, capsys, plain_logging):
    assert cli.main(["train", "nope"]) != 0
    err = capsys.readouterr().err
    assert str(exp_dir) in err and "tiny" in err


def test_cli_dispatches_to_executor(exp_dir, monkeypatch):
    seen = {}

    def fake_run(self):
        seen["exp"], seen["name"] = self.exp, self.name
        return Path("runs/train/x")

    monkeypatch.setattr(Trainer, "run", fake_run)
    assert cli.main(["train", "model"]) == 0
    assert isinstance(seen["exp"], Trainer.Config) and seen["name"] == "model"


def test_cli_reports_an_invalid_portfolio_experiment(exp_dir, capsys, plain_logging):
    # `tiny` is {}: the portfolio schema names what is missing, without a traceback.
    assert cli.main(["portfolio", "tiny"]) != 0
    err = capsys.readouterr().err
    assert "qam portfolio: " in err and "models" in err and "Traceback" not in err


def test_trainer_reads_model_experiments():
    assert Trainer.Config is ModelExperiment


def test_simulator_reads_portfolio_experiments():
    assert Simulator.Config is PortfolioExperiment
    # Kept for stages a later phase adds: the CLI reports it like a ConfigError.
    assert issubclass(NotBuiltError, NotImplementedError)


def test_train_on_a_shipped_experiment_without_data_run(tmp_path, monkeypatch, capsys, plain_logging):
    # The shipped experiment loads (its `data` section is no extra field); training needs its tables first.
    monkeypatch.setenv("QAM_RUNS_ROOT", str(tmp_path / "runs"))
    assert cli.main(["train", "v27_risk_t5"]) == 1
    err = capsys.readouterr().err
    assert "qam train: " in err and "run `qam data v27_risk_t5`" in err
    assert not (tmp_path / "runs" / "train").exists()


@pytest.mark.parametrize("error", [NotImplementedError("half-written variant"), RuntimeError("bug")])
def test_cli_lets_other_errors_through_with_their_traceback(exp_dir, monkeypatch, error):
    def fail(self):
        raise error

    monkeypatch.setattr(Trainer, "run", fail)
    with pytest.raises(type(error)):
        cli.main(["train", "model"])


def test_cli_error_goes_through_logging_and_its_handler_is_removed(exp_dir, capsys, plain_logging):
    qam, qam_cli = logging.getLogger("qam"), logging.getLogger("qam.cli")
    before = (list(qam.handlers), list(qam_cli.handlers))
    assert cli.main(["portfolio", "tiny"]) != 0
    assert "qam portfolio: " in capsys.readouterr().err
    assert (qam.handlers, qam_cli.handlers) == before


def test_cli_uses_existing_qam_handlers_instead_of_its_own(exp_dir, capsys):
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    qam = logging.getLogger("qam")
    qam.addHandler(handler)
    try:
        assert cli.main(["portfolio", "tiny"]) != 0
    finally:
        qam.removeHandler(handler)
    assert [r.name for r in records] == ["qam.cli"] and "models" in records[0].getMessage()
    assert capsys.readouterr().err == ""


_PLAIN = """
import logging, sys
from qam.common import config
config.EXPERIMENT_DIRS = {t: sys.argv[1] for t in ("data", "train", "portfolio")}
if sys.argv[2] == "basicConfig":
    logging.basicConfig(format="root: %(message)s")
elif sys.argv[2] == "qam_handler":
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("qamh: %(message)s"))
    logging.getLogger("qam").addHandler(handler)
from qam import cli
sys.exit(cli.main(["portfolio", "tiny"]))
"""


@pytest.mark.parametrize("setup", ["plain", "basicConfig", "qam_handler"])
def test_cli_prints_errors_once(exp_dir, setup):
    # A real process: on a plain command line the CLI's handler prints; otherwise only the configured one does.
    proc = subprocess.run(
        [sys.executable, "-c", _PLAIN, str(exp_dir), setup], capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 1
    lines = [line for line in proc.stderr.splitlines() if "tiny.yaml" in line]
    prefix = {"plain": "qam portfolio: ", "basicConfig": "root: ", "qam_handler": "qamh: "}[setup]
    assert len(lines) == 1 and lines[0].startswith(prefix), proc.stderr
