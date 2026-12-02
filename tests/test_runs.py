import datetime as dt
import json
import logging
import sys
import types

import pytest
import yaml

from qam.common import runs
from qam.common.errors import ConfigError
from qam.common.runs import Run, latest_done

RESOLVED = {"data": {"period": {"start": "2010-01-01"}}, "loss": {"name": "dummy", "params": {"tau": 0.1}}}


@pytest.fixture(autouse=True)
def runs_root(tmp_path, monkeypatch):
    monkeypatch.setenv("QAM_RUNS_ROOT", str(tmp_path / "runs"))
    return tmp_path / "runs"


def freeze(monkeypatch, when):
    monkeypatch.setattr(runs, "_now", lambda: when)


def meta(path):
    return json.loads((path / "meta.json").read_text())


def test_run_dir_layout(runs_root):
    with Run.start("train", "exp_a", RESOLVED) as run:
        pass
    assert run.path.parent == runs_root / "train"
    assert run.path.name.split("_")[-1] == run.id.split("_")[-1]
    for f in ("experiment.resolved.yaml", "meta.json", "run.log"):
        assert (run.path / f).exists()
    m = meta(run.path)
    assert m["status"] == "done" and m["task"] == "train" and m["experiment"] == "exp_a"
    assert m["finished"] is not None and m["error"] is None


def test_failed_run_kept():
    with pytest.raises(RuntimeError, match="boom"):
        with Run.start("train", "exp_a", RESOLVED) as run:
            raise RuntimeError("boom")
    m = meta(run.path)
    assert m["status"] == "failed"
    assert "boom" in m["error"]


def test_same_second_no_overwrite(monkeypatch):
    freeze(monkeypatch, dt.datetime(2026, 12, 1, 9, 30, 0, tzinfo=dt.timezone.utc))
    with Run.start("train", "exp_a", RESOLVED) as a:
        pass
    with Run.start("train", "exp_a", RESOLVED) as b:
        pass
    assert a.path != b.path and a.path.exists() and b.path.exists()


def test_latest_done_skips_failed(monkeypatch):
    freeze(monkeypatch, dt.datetime(2026, 12, 1, 9, 0, 0, tzinfo=dt.timezone.utc))
    with Run.start("train", "exp_a", RESOLVED) as done:
        pass
    freeze(monkeypatch, dt.datetime(2026, 12, 1, 10, 0, 0, tzinfo=dt.timezone.utc))
    with pytest.raises(RuntimeError):
        with Run.start("train", "exp_a", RESOLVED):
            raise RuntimeError("x")
    with Run.start("train", "exp_b", RESOLVED):
        pass
    assert latest_done("train", "exp_a") == done.path
    with pytest.raises(ConfigError, match="exp_c"):
        latest_done("train", "exp_c")


def test_resolved_yaml_block_style():
    with Run.start("train", "exp_a", RESOLVED) as run:
        pass
    assert "{" not in (run.path / "experiment.resolved.yaml").read_text()


def test_run_log_has_debug_and_console_info(capsys):
    with Run.start("train", "exp_a", RESOLVED) as run:
        run.log.debug("dbg-marker")
        run.log.info("info-marker")
    text = (run.path / "run.log").read_text()
    assert "dbg-marker" in text and "info-marker" in text
    err = capsys.readouterr().err
    assert "info-marker" in err and "dbg-marker" not in err


def test_handlers_removed_after_run():
    before = len(logging.getLogger("qam").handlers)
    with Run.start("train", "exp_a", RESOLVED):
        pass
    assert len(logging.getLogger("qam").handlers) == before


def test_wandb_off_by_default(monkeypatch):
    monkeypatch.delenv("QAM_WANDB", raising=False)
    monkeypatch.delitem(sys.modules, "wandb", raising=False)
    with Run.start("train", "exp_a", RESOLVED) as run:
        run.log_scalars(0, loss=1.0)
    assert "wandb" not in sys.modules


def test_set_meta_merges():
    with Run.start("portfolio", "suite", RESOLVED, inputs=["r1"]) as run:
        run.set_meta(data={"features": "abc"})
    m = meta(run.path)
    assert m["data"] == {"features": "abc"} and m["inputs"] == ["r1"]


def test_meta_and_resolved_written_atomically(monkeypatch):
    written = []
    real = runs.atomic_write_text

    def spy(path, text):
        written.append(path.name)
        real(path, text)

    monkeypatch.setattr(runs, "atomic_write_text", spy)
    with Run.start("train", "exp_a", RESOLVED):
        pass
    assert set(written) == {"meta.json", "experiment.resolved.yaml"}


def test_missing_wandb_fails_before_anything_is_on_disk(monkeypatch, runs_root):
    monkeypatch.setenv("QAM_WANDB", "1")
    monkeypatch.setitem(sys.modules, "wandb", None)  # makes `import wandb` raise ImportError
    with pytest.raises(ImportError):
        with Run.start("train", "exp_a", RESOLVED):
            pass
    assert not (runs_root / "train").exists()


def test_failure_while_writing_the_resolved_file_is_recorded(monkeypatch, runs_root):
    def bad_dump(*args, **kwargs):
        raise yaml.YAMLError("cannot represent")

    monkeypatch.setattr(runs.yaml, "safe_dump", bad_dump)
    with pytest.raises(yaml.YAMLError):
        with Run.start("train", "exp_a", RESOLVED):
            pass
    (run_dir,) = (runs_root / "train").iterdir()
    m = meta(run_dir)
    assert m["status"] == "failed" and "cannot represent" in m["error"]


def test_failure_after_logging_is_attached_detaches_it(monkeypatch, runs_root):
    def init(**kwargs):
        raise RuntimeError("wandb offline")

    monkeypatch.setenv("QAM_WANDB", "1")
    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(init=init))
    qam = logging.getLogger("qam")
    before = len(qam.handlers)
    with pytest.raises(RuntimeError, match="wandb offline"):
        with Run.start("train", "exp_a", RESOLVED):
            pass
    (run_dir,) = (runs_root / "train").iterdir()
    m = meta(run_dir)
    assert m["status"] == "failed" and "wandb offline" in m["error"]
    assert len(qam.handlers) == before


def test_logger_level_and_propagate_restored():
    qam = logging.getLogger("qam")
    old = qam.level
    qam.setLevel(logging.WARNING)
    try:
        with Run.start("train", "exp_a", RESOLVED):
            during = (qam.level, qam.propagate)
        assert during == (logging.DEBUG, False)
        assert (qam.level, qam.propagate) == (logging.WARNING, True)
    finally:
        qam.setLevel(old)


def test_latest_done_skips_a_broken_meta(caplog, runs_root):
    with Run.start("train", "exp_a", RESOLVED) as good:
        pass
    broken = runs_root / "train" / "20991231T000000Z_exp_a_broken"
    broken.mkdir()
    (broken / "meta.json").write_text('{"experiment": "exp_a", "sta')
    with caplog.at_level(logging.WARNING, logger="qam"):
        assert latest_done("train", "exp_a") == good.path
    assert any(broken.name in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("started", ["missing", 123, None], ids=["missing", "not_a_string", "null"])
def test_latest_done_skips_a_meta_without_a_started_string(caplog, runs_root, started):
    # A done meta written by hand or by other code may lack `started`: skipped with a warning, never a KeyError.
    with Run.start("train", "exp_a", RESOLVED) as good:
        pass
    bad = runs_root / "train" / "20991231T000000Z_exp_a_nostart"
    bad.mkdir()
    doc = {"experiment": "exp_a", "status": "done"}
    if started != "missing":
        doc["started"] = started
    (bad / "meta.json").write_text(json.dumps(doc))
    with caplog.at_level(logging.WARNING, logger="qam"):
        assert latest_done("train", "exp_a") == good.path
    assert any(bad.name in r.getMessage() and "started" in r.getMessage() for r in caplog.records)
