import copy
import datetime as dt
import logging
import pickle

import pytest
import yaml

from qam.common import config as cfg
from qam.common.config import Strict, VariantSpec, content_hash, experiment_path, load_experiment
from qam.common.errors import ConfigError
from qam.common.variant import Variant


class TLoss(Variant):
    pass


class TDummy(TLoss):
    name = "dummy"

    def __init__(self, tau: float):
        self.tau = tau


class TNested(TLoss):
    name = "nested"

    def __init__(self, widths: list, opts: dict):
        self.widths, self.opts = widths, opts


class Period(Strict):
    start: dt.date
    end: dt.date


class Data(Strict):
    period: Period


class Exp(Strict):
    data: Data
    loss: VariantSpec.of(TLoss)


GOOD = """\
data:
  period:
    start: 2010-01-01
    end: 2020-12-31
loss:
  name: dummy
  params:
    tau: 0.1
"""


@pytest.fixture
def exp_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(cfg, "EXPERIMENT_DIRS", {"data": str(tmp_path), "train": str(tmp_path)})
    return tmp_path


def write(exp_dir, name, text):
    (exp_dir / f"{name}.yaml").write_text(text)


def test_valid_experiment_loads_frozen(exp_dir):
    write(exp_dir, "good", GOOD)
    exp, resolved = load_experiment("train", "good", Exp)
    assert exp.loss.params == {"tau": 0.1}
    assert resolved["data"]["period"]["start"] == "2010-01-01"
    with pytest.raises(Exception):
        exp.loss = None


NESTED = """\
data:
  period:
    start: 2010-01-01
    end: 2020-12-31
loss:
  name: nested
  params:
    widths:
      - 8
      - 16
    opts:
      a: 1
"""


def test_unknown_key_rejected(exp_dir):
    write(exp_dir, "bad", GOOD + "purge: 6\n")
    with pytest.raises(ConfigError, match="purge"):
        load_experiment("train", "bad", Exp)


def test_unknown_top_level_key_lists_the_allowed_keys(exp_dir):
    write(exp_dir, "bad", GOOD + "purge: 6\n")
    with pytest.raises(ConfigError) as err:
        load_experiment("train", "bad", Exp)
    assert "['data', 'loss']" in str(err.value)


def test_unknown_nested_key_lists_the_allowed_keys_there(exp_dir):
    write(exp_dir, "bad", GOOD.replace("    end: 2020-12-31\n", "    end: 2020-12-31\n    ned: 2021-01-01\n"))
    with pytest.raises(ConfigError) as err:
        load_experiment("train", "bad", Exp)
    msg = str(err.value)
    assert "ned" in msg and "data.period" in msg and "['end', 'start']" in msg


@pytest.mark.parametrize(
    "text,key",
    [
        (GOOD + "loss:\n  name: dummy\n", "loss"),
        (GOOD.replace("    tau: 0.1\n", "    tau: 0.1\n    tau: 0.2\n"), "tau"),
    ],
    ids=["top-level", "nested"],
)
def test_duplicate_key_rejected(exp_dir, text, key):
    write(exp_dir, "dup", text)
    with pytest.raises(ConfigError, match=f"duplicate key '{key}'"):
        load_experiment("train", "dup", Exp)


def test_malformed_yaml_names_the_file(exp_dir):
    write(exp_dir, "broken", "data:\n  period: [2010\n")
    with pytest.raises(ConfigError) as err:
        load_experiment("train", "broken", Exp)
    assert str(exp_dir / "broken.yaml") in str(err.value)


@pytest.mark.parametrize("name", ["../escape", "a/b", ".", "..", "", "x y", "good\n"])
def test_bad_experiment_names_rejected(tmp_path, monkeypatch, name):
    exps = tmp_path / "exps"
    exps.mkdir()
    (tmp_path / "escape.yaml").write_text(GOOD)
    monkeypatch.setattr(cfg, "EXPERIMENT_DIRS", {"train": str(exps)})
    with pytest.raises(ConfigError, match="experiment name"):
        experiment_path("train", name)


def test_dotted_experiment_name_accepted(exp_dir):
    write(exp_dir, "v27.risk_t5-a", GOOD)
    assert experiment_path("train", "v27.risk_t5-a") == exp_dir / "v27.risk_t5-a.yaml"


def test_params_are_read_only_and_resolved_stays_plain(exp_dir):
    write(exp_dir, "nested", NESTED)
    exp, resolved = load_experiment("train", "nested", Exp)
    with pytest.raises(TypeError):
        exp.loss.params["tau"] = 9
    with pytest.raises(TypeError):
        exp.loss.params["opts"]["a"] = 2
    with pytest.raises(AttributeError):
        exp.loss.params["widths"].append(32)
    assert resolved["loss"] == yaml.safe_load(NESTED)["loss"]
    assert type(resolved["loss"]["params"]["widths"]) is list
    assert type(resolved["loss"]["params"]["opts"]) is dict
    assert exp.model_dump(mode="json") == resolved


def test_loaded_experiment_pickles_and_deep_copies(exp_dir):
    # Spawned DataLoader workers and remote runners pickle the experiment.
    write(exp_dir, "nested", NESTED)
    exp, _ = load_experiment("train", "nested", Exp)
    for clone in (pickle.loads(pickle.dumps(exp)), copy.deepcopy(exp)):
        assert clone == exp
        with pytest.raises(TypeError):
            clone.loss.params["opts"]["a"] = 2


def test_default_params_are_read_only():
    with pytest.raises(TypeError):
        VariantSpec(name="dummy").params["tau"] = 1


def test_variant_param_typo_rejected(exp_dir):
    write(exp_dir, "typo", GOOD.replace("tau:", "tua:"))
    with pytest.raises(ConfigError, match="tua"):
        load_experiment("train", "typo", Exp)


def test_cli_dates_only_for_data(exp_dir):
    write(exp_dir, "good", GOOD)
    with pytest.raises(ConfigError, match="data"):
        load_experiment("train", "good", Exp, start=dt.date(2011, 1, 1))


def test_cli_date_override_warns(exp_dir, caplog):
    write(exp_dir, "good", GOOD)
    with caplog.at_level(logging.WARNING, logger="qam"):
        exp, resolved = load_experiment("data", "good", Exp, end=dt.date(2021, 6, 30))
    assert exp.data.period.end == dt.date(2021, 6, 30)
    assert resolved["data"]["period"]["end"] == "2021-06-30"
    assert any("2020-12-31" in r.message and "2021-06-30" in r.message for r in caplog.records)
    # Recorded on the experiment, so an executor can log it again inside its run without re-reading the file.
    assert cfg.overrides(exp) == (cfg.Override("end", dt.date(2020, 12, 31), dt.date(2021, 6, 30)),)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="qam"):
        cfg.log_overrides(cfg.overrides(exp))
    assert [r.getMessage() for r in caplog.records] == [
        "--end 2021-06-30 differs from the experiment (2020-12-31); using the command line"
    ]


def test_same_date_on_command_line_is_no_override(exp_dir, caplog):
    write(exp_dir, "good", GOOD)
    with caplog.at_level(logging.WARNING, logger="qam"):
        exp, _ = load_experiment("data", "good", Exp, start=dt.date(2010, 1, 1))
    assert cfg.overrides(exp) == () and not caplog.records
    exp, _ = load_experiment("data", "good", Exp)
    assert cfg.overrides(exp) == ()


def test_missing_experiment_lists_available(exp_dir):
    write(exp_dir, "good", GOOD)
    with pytest.raises(ConfigError, match="good"):
        experiment_path("train", "nope")


def test_unknown_task_rejected():
    with pytest.raises(ConfigError, match="task"):
        experiment_path("evaluate", "x")


def test_content_hash_stable():
    a = {"b": 1, "a": dt.date(2020, 1, 1)}
    b = {"a": "2020-01-01", "b": 1}
    assert content_hash(a) == content_hash(b)
    assert content_hash(a) != content_hash({"a": "2020-01-02", "b": 1})
