"""`qam data` end to end: the model-experiment schema, the three v27 experiment files, DataProcessor and its tables.

Parity: the tables are uncut (every panel row); the oracle's data stage cuts the first `cut` rows. The oracle arrays
come from the `dataset_trace` stage, whose `Xn`, `M`, `slots`, `Y_*`, `sigma_prev` and `bad_cs` equal the `dataset`
stage's `Xn_g`, `M_g`, `slots`, ... and whose `X_full[cut:]` equals `X_dense`, for each config used here
(tests/test_oracle_trace.py::test_trace_has_every_array runs both stages for default, padding, robust and mkt15).
`sigma_prev` and `risk_*` compare from `cut + 1` (the oracle's shift has no row before `cut`); qam's `bad_cs`
counts from panel row 0, the oracle's from `cut`, so they differ by the constant `bad_cs[cut]`.
"""
import datetime as dt
import hashlib
import inspect
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import yaml

from qam import cli
from qam.common import config as cfg
from qam.common import types as types_mod
from qam.common.cache import TableStore
from qam.common.config import content_hash, load_experiment
from qam.common.errors import ConfigError
from qam.data_processing.feature_sets.base import FeatureSet
from qam.data_processing import prices as prices_mod
from qam.data_processing.feature_sets.v27_f34 import V27F34
from qam.data_processing.market_states.v27_mkt7 import V27Mkt7
from qam.data_processing.processor import DataProcessor
from qam.model.experiment import ModelExperiment
from tests.fixtures.synth_warehouse import build_synth_warehouse
from tests.oracle.parity import TRACE_CONFIGS, assert_bitexact, qam_data_section, trace_overrides

SHIPPED = ("v27_raw_t1", "v27_risk_t1", "v27_risk_t5")
TARGETS = {  # experiment -> (training.target, evaluation.target)
    "v27_raw_t1": ("raw_1d", "raw_1d"),
    "v27_risk_t1": ("risk_1d", "raw_1d"),
    "v27_risk_t5": ("risk_5d", "raw_5d"),
}
P2_SECTIONS = ("inputs", "splits", "architecture", "loss", "selection", "calibration", "training", "evaluation")
VERSIONS = ("torch", "numpy", "pandas", "duckdb", "python", "platform")
FEATURE_ARRAYS = (
    "calendar", "ids", "raw", "normalized", "market", "slots", "membership", "bad_cs",
    "refresh_row", "until_row", "refresh_sid", "burn_refresh_row", "burn_refresh_sid", "r_mkt",
)  # fmt: skip
TARGET_ARRAYS = ("raw_1d", "risk_1d", "raw_5d", "risk_5d", "sigma_prev", "calendar", "ids")


def _p2_sections() -> dict:
    """The P2 placeholder sections of a shipped experiment, so tmp experiments look like real ones."""
    raw = yaml.safe_load((cfg.PACKAGE_ROOT / "model" / "experiments" / "v27_risk_t5.yaml").read_text())
    return {k: raw[k] for k in P2_SECTIONS}


def _experiment(data: dict) -> dict:
    data = json.loads(json.dumps(data))
    # Dates as dates, so the file reads like a hand-written one (unquoted ISO dates).
    data["period"] = {k: dt.date.fromisoformat(v) for k, v in data["period"].items()}
    return {"data": data, **_p2_sections()}


def _write(exp_dir: Path, name: str, data: dict) -> None:
    text = yaml.safe_dump(_experiment(data), default_flow_style=False, sort_keys=False)
    (exp_dir / f"{name}.yaml").write_text(text)


def _env(mp: pytest.MonkeyPatch, root: Path, warehouse: Path) -> Path:
    exp_dir = root / "experiments"
    exp_dir.mkdir(exist_ok=True)
    mp.setattr(cfg, "EXPERIMENT_DIRS", {t: str(exp_dir) for t in ("data", "train", "portfolio")})
    mp.setenv("QAM_WAREHOUSE", str(warehouse))
    mp.setenv("QAM_DATA_ROOT", str(root / "data"))
    mp.setenv("QAM_RUNS_ROOT", str(root / "runs"))
    return exp_dir


def _runs(root: Path) -> list[Path]:
    return sorted((root / "runs" / "data").glob("*/meta.json"), key=lambda p: p.stat().st_mtime_ns)


def _tables(root: Path, kind: str) -> set[str]:
    folder = root / "data" / kind
    return {p.name for p in folder.iterdir() if p.is_dir()} if folder.exists() else set()


@dataclass(frozen=True)
class Built:
    root: Path
    meta: dict
    features: dict[str, np.ndarray]
    features_manifest: dict
    targets: dict[str, np.ndarray]
    targets_manifest: dict


def _read(kind: str, key: str) -> tuple[dict, dict]:
    arrays, manifest = TableStore(kind).read(key)
    return {k: np.asarray(v) for k, v in arrays.items()}, manifest


@pytest.fixture(scope="module")
def built(request, tmp_path_factory):
    """built(config_id) -> Built: `qam data` run once per trace config through cli.main."""
    cache: dict[str, Built] = {}

    def get(config_id: str) -> Built:
        if config_id not in cache:
            root = tmp_path_factory.mktemp(f"qam_{config_id}")
            warehouse = request.getfixturevalue(TRACE_CONFIGS[config_id].warehouse)
            with pytest.MonkeyPatch.context() as mp:
                exp_dir = _env(mp, root, warehouse)
                _write(exp_dir, f"synth_{config_id}", qam_data_section(trace_overrides(config_id)))
                assert cli.main(["data", f"synth_{config_id}"]) == 0
                (meta_file,) = _runs(root)
                meta = json.loads(meta_file.read_text())
                features, fm = _read("features", meta["data"]["features"])
                targets, tm = _read("targets", meta["data"]["targets"])
            cache[config_id] = Built(root, meta, features, fm, targets, tm)
        return cache[config_id]

    return get


def _oracle(trace: Path, name: str) -> np.ndarray:
    return np.load(trace / f"{name}.npy", allow_pickle=False)


# ---- schema and experiment files ----


def test_experiment_files_validate():
    loaded = {name: load_experiment("data", name, ModelExperiment) for name in SHIPPED}
    datas = [resolved["data"] for _, resolved in loaded.values()]
    assert datas[0] == datas[1] == datas[2]
    exp, resolved = loaded["v27_risk_t5"]
    assert exp.data.period.start == dt.date(2000, 7, 1) and exp.data.period.end == dt.date(2024, 12, 31)
    assert resolved["data"]["universe"] == {
        "top_k": 1000, "buffer": 0.10, "refresh_days": 60, "dv_window": 20, "history_window": 30, "burn_in_rows": 0,
    }  # fmt: skip
    assert resolved["data"]["market_state"] == {"name": "v27_mkt7", "params": {"windows": [1, 5, 20, 60]}}
    assert resolved["data"]["features"] == {"name": "v27_f34", "params": {}}
    assert resolved["data"]["normalizer"] == {"name": "rankgauss"}
    for name, (train_target, eval_target) in TARGETS.items():
        resolved = loaded[name][1]
        assert resolved["training"]["target"] == train_target and resolved["evaluation"]["target"] == eval_target
        assert all(resolved[k] for k in P2_SECTIONS), name
    # Only the two targets differ between the files.
    strip = [{k: v for k, v in r.items() if k not in ("training", "evaluation")} for _, r in loaded.values()]
    assert strip[0] == strip[1] == strip[2]


def test_experiment_files_are_block_yaml():
    for name in SHIPPED:
        text = (cfg.PACKAGE_ROOT / "model" / "experiments" / f"{name}.yaml").read_text()
        assert "{" not in text, name


def test_p2_sections_are_optional_placeholders():
    exp = ModelExperiment.model_validate({"data": _experiment(qam_data_section({}))["data"]})
    assert all(getattr(exp, k) is None for k in P2_SECTIONS)


@pytest.mark.parametrize(
    "universe, field",
    [
        ({"history_window": 0, "dv_window": 0}, "history_window"),
        ({"dv_window": 31, "history_window": 30}, "dv_window"),
        ({"refresh_days": 0}, "refresh_days"),
        ({"top_k": 0}, "top_k"),
    ],
    ids=["history_window>=1", "dv_window<=history_window", "refresh_days>=1", "top_k>=1"],
)
def test_universe_schema_rejects(tmp_path, monkeypatch, universe, field):
    data = qam_data_section({})
    data["universe"].update(universe)
    exp_dir = _env(monkeypatch, tmp_path, tmp_path / "unused.duckdb")
    _write(exp_dir, "bad", data)
    with pytest.raises(ConfigError, match=field):
        load_experiment("data", "bad", ModelExperiment)


def test_period_end_before_start_rejected(tmp_path, monkeypatch):
    data = qam_data_section({})
    data["period"] = {"start": "2018-01-02", "end": "2017-01-02"}
    exp_dir = _env(monkeypatch, tmp_path, tmp_path / "unused.duckdb")
    _write(exp_dir, "bad", data)
    with pytest.raises(ConfigError, match="period"):
        load_experiment("data", "bad", ModelExperiment)


def test_normalizer_name_checked(tmp_path, monkeypatch):
    data = qam_data_section({})
    data["normalizer"] = {"name": "zscore"}
    exp_dir = _env(monkeypatch, tmp_path, tmp_path / "unused.duckdb")
    _write(exp_dir, "bad", data)
    with pytest.raises(ConfigError, match="normalizer"):
        load_experiment("data", "bad", ModelExperiment)


# ---- end to end vs the oracle ----


@pytest.mark.parametrize("config_id", ["default", "padding", "robust", "mkt15"])
def test_end_to_end_vs_oracle(built, oracle_trace, config_id):
    b = built(config_id)
    trace = oracle_trace(config_id)
    f, t = b.features, b.targets
    cut = int(_oracle(trace, "cut"))
    assert b.features_manifest["first_idx"] == int(_oracle(trace, "first_idx"))
    assert b.features_manifest["last_idx"] == int(_oracle(trace, "last_idx"))
    assert sorted(f) == sorted(FEATURE_ARRAYS) and sorted(t) == sorted(TARGET_ARRAYS)

    assert_bitexact(f["calendar"], _oracle(trace, "full_calendar"), "calendar")
    assert_bitexact(t["calendar"], f["calendar"], "targets calendar")
    assert_bitexact(f["ids"], _oracle(trace, "active_ids"), "ids")
    assert_bitexact(t["ids"], f["ids"], "targets ids")
    assert_bitexact(f["refresh_row"], _oracle(trace, "u_refresh_row"), "refresh_row")
    assert_bitexact(f["until_row"], _oracle(trace, "u_until_row"), "until_row")
    assert_bitexact(f["refresh_sid"], _oracle(trace, "u_sid"), "refresh_sid")

    # X_dense = X_full[cut:]; the uncut rows match too.
    assert_bitexact(f["raw"], _oracle(trace, "X_full"), "raw (X_full)")
    assert_bitexact(f["raw"][cut:], _oracle(trace, "X_full")[cut:], "raw[cut:] (X_dense)")
    assert_bitexact(f["normalized"][cut:], _oracle(trace, "Xn"), "normalized (Xn_g)")
    assert_bitexact(f["market"][cut:], _oracle(trace, "M"), "market (M_g)")
    assert_bitexact(f["slots"][cut:], _oracle(trace, "slots"), "slots")
    assert_bitexact(f["membership"][cut:], _oracle(trace, "mem"), "membership")
    assert (f["slots"][:cut] == -1).all() and not f["membership"][:cut].any()

    # bad_cs: [D_panel + 1, N] from panel row 0; window differences equal the oracle's.
    o_bad = _oracle(trace, "bad_cs")
    assert f["bad_cs"].shape == (len(f["calendar"]) + 1, len(f["ids"]))
    assert_bitexact(f["bad_cs"][cut:] - f["bad_cs"][cut], o_bad, "bad_cs offset")
    lookback = 60
    windows = f["bad_cs"][cut + lookback :] - f["bad_cs"][cut:-lookback]
    assert_bitexact(windows, o_bad[lookback:] - o_bad[:-lookback], "bad_cs windows")

    for name in ("raw_1d", "raw_5d"):
        assert_bitexact(t[name][cut:], _oracle(trace, f"Y_{name}"), name)
    for name in ("risk_1d", "risk_5d"):
        assert_bitexact(t[name][cut + 1 :], _oracle(trace, f"Y_{name}")[1:], name)
    assert_bitexact(t["sigma_prev"][cut + 1 :], _oracle(trace, "sigma_prev")[1:], "sigma_prev")


def test_padding_config_pads(built):
    # Review Focus 4: fewer eligible names than top_k at some refresh; pad slots are -1 and never members.
    f = built("padding").features
    assert (f["refresh_sid"] == -1).any()
    n_real = (f["slots"] >= 0).sum(axis=1)
    assert_bitexact(f["membership"].sum(axis=1), n_real, "members per row")


# ---- tables, runs, reuse ----


def test_run_meta_records_table_keys(built):
    b = built("default")
    meta = b.meta
    assert meta["status"] == "done" and meta["task"] == "data" and meta["experiment"] == "synth_default"
    assert set(meta["data"]) == {"features", "targets"}
    assert _tables(b.root, "features") == {meta["data"]["features"]}
    assert _tables(b.root, "targets") == {meta["data"]["targets"]}
    assert b.features_manifest["key"] == meta["data"]["features"]
    assert b.targets_manifest["key"] == meta["data"]["targets"]
    assert meta["env"]["device"] == "cpu"
    assert all(meta["env"][v] for v in VERSIONS)


def test_manifest_records_versions(built, synth_warehouse):
    b = built("default")
    st = synth_warehouse.stat()
    for manifest in (b.features_manifest, b.targets_manifest):
        assert manifest["warehouse"] == {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    for manifest in (b.features_manifest, b.targets_manifest):
        assert set(VERSIONS) <= set(manifest["versions"])
        assert all(isinstance(manifest["versions"][v], str) and manifest["versions"][v] for v in VERSIONS)
    fm = b.features_manifest
    assert tuple(fm["names"]) == V27F34.NAMES and fm["market_dims"] == 28
    assert fm["arrays"]["raw"]["dtype"] == "float32" and fm["arrays"]["normalized"]["dtype"] == "float16"
    assert fm["arrays"]["bad_cs"]["dtype"] == "int64" and fm["arrays"]["slots"]["dtype"] == "int32"


def test_manifests_record_provenance(built, synth_warehouse):
    # spec + code re-hash to the key, so a table can be traced back to exactly what built it.
    b = built("default")
    for kind, manifest in (("features", b.features_manifest), ("targets", b.targets_manifest)):
        assert manifest["run_id"] == b.meta["run_id"]
        assert content_hash({"spec": manifest["spec"], "code": manifest["code"]}) == manifest["key"]
        # The key is still TableStore.key's: recording provenance changed no key.
        files = [cfg.PACKAGE_ROOT / f for f in manifest["code"]]
        assert TableStore(kind).key(manifest["spec"], files) == manifest["key"]
        for file, digest in manifest["code"].items():
            source = (cfg.PACKAGE_ROOT / file).read_bytes()
            assert hashlib.sha256(source).hexdigest() == digest, file
    st = synth_warehouse.stat()
    identity = {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    (resolved_file,) = (b.root / "runs" / "data").glob("*/experiment.resolved.yaml")
    resolved = yaml.safe_load(resolved_file.read_text())
    assert b.features_manifest["spec"] == {"data": resolved["data"], "warehouse": identity}
    data = resolved["data"]
    assert b.targets_manifest["spec"] == {
        "period": data["period"], "universe": data["universe"],
        "warmup_calendar_days": V27F34.WARMUP_CALENDAR_DAYS, "warehouse": identity,
    }  # fmt: skip
    assert "data_processing/targets.py" in b.targets_manifest["code"]
    assert "data_processing/feature_sets/v27_f34.py" in b.features_manifest["code"]


def test_rebuild_reuses_tables(tmp_path, monkeypatch, synth_warehouse):
    exp_dir = _env(monkeypatch, tmp_path, synth_warehouse)
    data = qam_data_section({})
    _write(exp_dir, "exp", data)

    def run() -> dict:
        before = set(_runs(tmp_path))
        assert cli.main(["data", "exp"]) == 0
        (new,) = set(_runs(tmp_path)) - before
        return json.loads(new.read_text())["data"]

    first = run()
    tables = (_tables(tmp_path, "features"), _tables(tmp_path, "targets"))
    stamps = {p: p.stat().st_mtime_ns for p in (tmp_path / "data").rglob("manifest.json")}
    second = run()
    assert second == first
    assert (_tables(tmp_path, "features"), _tables(tmp_path, "targets")) == tables
    assert {p: p.stat().st_mtime_ns for p in (tmp_path / "data").rglob("manifest.json")} == stamps
    log_text = sorted((tmp_path / "runs" / "data").glob("*/run.log"))
    assert any("reusing features table" in p.read_text() for p in log_text)
    assert any("reusing targets table" in p.read_text() for p in log_text)

    data["market_state"]["params"]["windows"] = [1, 5]
    _write(exp_dir, "exp", data)
    windows = run()
    assert windows["features"] != first["features"] and windows["targets"] == first["targets"]

    data["universe"]["top_k"] = 30
    _write(exp_dir, "exp", data)
    top_k = run()
    assert top_k["features"] not in (first["features"], windows["features"])
    assert top_k["targets"] != first["targets"]
    assert len(_tables(tmp_path, "features")) == 3 and len(_tables(tmp_path, "targets")) == 2


def _warnings(meta_file: Path) -> list[str]:
    # The run's handlers take qam's records (propagate off), so they are read from run.log, not caplog.
    return [line for line in (meta_file.parent / "run.log").read_text().splitlines() if " WARNING " in line]


def test_reuse_warns_when_environment_differs(tmp_path, monkeypatch, synth_warehouse):
    exp_dir = _env(monkeypatch, tmp_path, synth_warehouse)
    _write(exp_dir, "exp", qam_data_section({}))
    assert cli.main(["data", "exp"]) == 0
    first = json.loads(_runs(tmp_path)[0].read_text())["data"]
    edited = {"features": {"torch": "0.0.1", "platform": "OtherOS-1.0"}, "targets": {"numpy": "0.0.2"}}
    current = {}
    for kind, changes in edited.items():
        path = tmp_path / "data" / kind / first[kind] / "manifest.json"
        manifest = json.loads(path.read_text())
        current.update(manifest["versions"])
        manifest["versions"].update(changes)
        path.write_text(json.dumps(manifest))
    assert cli.main(["data", "exp"]) == 0
    second = _runs(tmp_path)[-1]
    assert json.loads(second.read_text())["data"] == first  # still reused
    warnings = _warnings(second)
    text = "\n".join(warnings)
    assert len(warnings) == 3, text
    (torch_line,) = [w for w in warnings if "torch" in w]
    assert f"features table {first['features']}" in torch_line
    assert "torch 0.0.1" in torch_line and f"torch {current['torch']}" in torch_line
    (platform_line,) = [w for w in warnings if "platform" in w]
    assert "OtherOS-1.0" in platform_line and current["platform"] in platform_line
    (numpy_line,) = [w for w in warnings if "numpy" in w]
    assert f"targets table {first['targets']}" in numpy_line and "numpy 0.0.2" in numpy_line
    assert "pandas" not in text and "duckdb" not in text and "python" not in text


def test_reuse_with_same_environment_does_not_warn(tmp_path, monkeypatch, synth_warehouse):
    exp_dir = _env(monkeypatch, tmp_path, synth_warehouse)
    _write(exp_dir, "exp", qam_data_section({}))
    assert cli.main(["data", "exp"]) == 0
    assert cli.main(["data", "exp"]) == 0
    second = _runs(tmp_path)[-1]
    assert "reusing features table" in (second.parent / "run.log").read_text()
    assert _warnings(second) == []


# ---- failures and logging ----


def test_empty_period_is_config_error(tmp_path, monkeypatch, synth_warehouse, caplog):
    # 2018-03-03 is a Saturday: the business-day calendar has no row in the period.
    exp_dir = _env(monkeypatch, tmp_path, synth_warehouse)
    data = qam_data_section({})
    data["period"] = {"start": "2018-03-03", "end": "2018-03-04"}
    _write(exp_dir, "empty", data)
    assert cli.main(["data", "empty"]) == 1
    assert "no trading day" in caplog.text
    (meta_file,) = _runs(tmp_path)
    meta = json.loads(meta_file.read_text())
    assert meta["status"] == "failed" and "ConfigError" in meta["error"]
    assert _tables(tmp_path, "features") == set() and _tables(tmp_path, "targets") == set()


def test_processor_rejects_empty_period_directly(tmp_path, monkeypatch, synth_warehouse):
    exp_dir = _env(monkeypatch, tmp_path, synth_warehouse)
    data = qam_data_section({})
    data["period"] = {"start": "2018-03-03", "end": "2018-03-03"}
    _write(exp_dir, "empty", data)
    exp, resolved = load_experiment("data", "empty", ModelExperiment)
    with pytest.raises(ConfigError, match="no trading day"):
        DataProcessor(exp, resolved, "empty").run()


def test_short_panel_is_config_error(tmp_path, monkeypatch, synth_warehouse, caplog):
    # The synthetic calendar starts on 2015-01-02, so this period's panel is shorter than v27_f34's 252 rows.
    exp_dir = _env(monkeypatch, tmp_path, synth_warehouse)
    data = qam_data_section({})
    data["period"] = {"start": "2015-06-01", "end": "2015-09-30"}
    _write(exp_dir, "short", data)
    rows = len(prices_mod.load_prices(synth_warehouse, dt.date(2015, 6, 1), dt.date(2015, 9, 30), 550).calendar)
    assert rows < V27F34.MIN_PANEL_ROWS == 252
    assert cli.main(["data", "short"]) == 1
    assert "2015-06-01" in caplog.text and "2015-09-30" in caplog.text
    assert f"{rows} rows" in caplog.text and "252" in caplog.text
    (meta_file,) = _runs(tmp_path)
    assert "ConfigError" in json.loads(meta_file.read_text())["error"]
    assert _tables(tmp_path, "features") == set() and _tables(tmp_path, "targets") == set()


def test_short_panel_checked_before_universe(tmp_path, monkeypatch, synth_warehouse):
    from qam.data_processing import processor as processor_mod

    def no_universe(*args, **kwargs):
        raise AssertionError("universe selection ran on a short panel")

    monkeypatch.setattr(processor_mod.universe_mod, "select", no_universe)
    exp_dir = _env(monkeypatch, tmp_path, synth_warehouse)
    data = qam_data_section({})
    data["period"] = {"start": "2015-06-01", "end": "2015-09-30"}
    _write(exp_dir, "short", data)
    with pytest.raises(ConfigError, match="minimum 252"):
        _processor("short").run()


def test_override_warning_reaches_run_log(tmp_path, monkeypatch, synth_warehouse):
    # The override makes the period empty, so the run stops right after logging; the warning must be in run.log.
    exp_dir = _env(monkeypatch, tmp_path, synth_warehouse)
    _write(exp_dir, "exp", qam_data_section({}))
    assert cli.main(["data", "exp", "--start", "2018-03-03", "--end", "2018-03-03"]) == 1
    (meta_file,) = _runs(tmp_path)
    text = (meta_file.parent / "run.log").read_text()
    assert "--start 2018-03-03 differs from the experiment" in text
    assert "--end 2018-03-03 differs from the experiment" in text


def test_market_state_requirements_checked_before_any_work(tmp_path, monkeypatch, synth_warehouse, caplog):
    exp_dir = _env(monkeypatch, tmp_path, synth_warehouse)
    _write(exp_dir, "exp", qam_data_section({}))
    monkeypatch.setattr(V27Mkt7, "REQUIRES", (*V27Mkt7.REQUIRES, "not_a_feature"))
    assert cli.main(["data", "exp"]) == 1
    assert "not_a_feature" in caplog.text
    assert _runs(tmp_path) == [] and not (tmp_path / "data").exists()


# ---- table keys ----


def _processor(name: str = "exp", **override) -> DataProcessor:
    exp, resolved = load_experiment("data", name, ModelExperiment, **override)
    return DataProcessor(exp, resolved, name)


def test_keys_follow_the_warehouse_file(tmp_path, monkeypatch, synth_warehouse):
    # A re-pulled or different warehouse must never reuse tables built from another one.
    exp_dir = _env(monkeypatch, tmp_path, synth_warehouse)
    _write(exp_dir, "exp", qam_data_section({}))
    base = _processor().table_keys()
    assert _processor().table_keys() == base

    other = build_synth_warehouse(tmp_path / "seed1.duckdb", seed=1)
    monkeypatch.setenv("QAM_WAREHOUSE", str(other))
    seed1 = _processor().table_keys()
    assert seed1[0] != base[0] and seed1[1] != base[1]

    st = other.stat()
    os.utime(other, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    touched = _processor().table_keys()
    assert touched[0] != seed1[0] and touched[1] != seed1[1]
    # The path itself is not hashed: the same file reached through another path keeps its keys.
    monkeypatch.setenv("QAM_WAREHOUSE", str(tmp_path / "." / "seed1.duckdb"))
    assert _processor().table_keys() == touched


def test_missing_warehouse_is_config_error(tmp_path, monkeypatch, caplog):
    exp_dir = _env(monkeypatch, tmp_path, tmp_path / "missing.duckdb")
    _write(exp_dir, "exp", qam_data_section({}))
    assert cli.main(["data", "exp"]) == 1
    assert "missing.duckdb" in caplog.text
    assert _runs(tmp_path) == []


def test_table_code_files(tmp_path, monkeypatch, synth_warehouse):
    exp_dir = _env(monkeypatch, tmp_path, synth_warehouse)
    _write(exp_dir, "exp", qam_data_section({}))
    inputs = _processor().table_inputs()
    code = {kind: {Path(f).resolve().relative_to(cfg.PACKAGE_ROOT).as_posix() for f in files}
            for kind, (_, files) in inputs.items()}  # fmt: skip
    shared = {
        "data_processing/prices.py", "data_processing/universe.py", "data_processing/transforms.py",
        "data_processing/processor.py",
    }  # fmt: skip
    assert code["features"] == shared | {
        "data_processing/feature_sets/v27_f34.py", "data_processing/market_states/v27_mkt7.py",
    }  # fmt: skip
    assert code["targets"] == shared | {"data_processing/targets.py"}


def _edit_file(monkeypatch, module) -> None:
    """Simulate an edit of `module`'s source: the key hashing reads one more line in that file."""
    target, real = Path(inspect.getfile(module)).resolve(), Path.read_bytes

    def read_bytes(self: Path) -> bytes:
        data = real(self)
        return data + b"\n# edited\n" if self.resolve() == target else data

    monkeypatch.setattr(Path, "read_bytes", read_bytes)


def test_types_edit_keeps_both_keys(tmp_path, monkeypatch, synth_warehouse):
    # types.py holds only dataclasses that P2/P3 keep extending; an edit there must not rebuild the tables.
    exp_dir = _env(monkeypatch, tmp_path, synth_warehouse)
    _write(exp_dir, "exp", qam_data_section({}))
    base = _processor().table_keys()
    with monkeypatch.context() as mp:
        _edit_file(mp, types_mod)
        assert _processor().table_keys() == base
    # Control: the same simulated edit on a hashed file changes both keys.
    with monkeypatch.context() as mp:
        _edit_file(mp, prices_mod)
        edited = _processor().table_keys()
        assert edited[0] != base[0] and edited[1] != base[1]


def test_other_feature_set_code_keeps_targets_key(tmp_path, monkeypatch, synth_warehouse):
    # A feature set in another file (other code bytes, same warmup) changes only the features key.
    monkeypatch.setattr(FeatureSet, "_registry", dict(FeatureSet._registry))

    class EditedF34(V27F34):
        name = "edited_f34"

    exp_dir = _env(monkeypatch, tmp_path, synth_warehouse)
    data = qam_data_section({})
    _write(exp_dir, "exp", data)
    data["features"]["name"] = "edited_f34"
    _write(exp_dir, "edited", data)
    v27, edited = _processor("exp"), _processor("edited")
    assert Path(__file__).resolve() in {Path(f).resolve() for f in edited.table_inputs()["features"][1]}
    assert edited.table_keys()[0] != v27.table_keys()[0]
    assert edited.table_keys()[1] == v27.table_keys()[1]


# ---- the --start/--end override inside the run ----


def test_override_relogged_without_rereading_the_file(tmp_path, monkeypatch, synth_warehouse):
    exp_dir = _env(monkeypatch, tmp_path, synth_warehouse)
    _write(exp_dir, "exp", qam_data_section({}))
    processor = _processor(start=dt.date(2018, 3, 3), end=dt.date(2018, 3, 3))
    (exp_dir / "exp.yaml").write_text("data: [broken\n")  # the run must not need the file again
    with pytest.raises(ConfigError, match="no trading day"):
        processor.run()
    (meta_file,) = _runs(tmp_path)
    text = (meta_file.parent / "run.log").read_text()
    assert "--start 2018-03-03 differs from the experiment (2016-07-01)" in text
    assert "--end 2018-03-03 differs from the experiment (2019-03-01)" in text


def test_no_override_warning_without_override(built):
    (log_file,) = (built("default").root / "runs" / "data").glob("*/run.log")
    text = log_file.read_text()
    assert "run " in text and "differs from the experiment" not in text
