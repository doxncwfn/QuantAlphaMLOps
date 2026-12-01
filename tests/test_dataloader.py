"""DataLoader: the tables of the latest finished data run (option B), decision rows, folds and batches.

Parity (notes-p2 §2, §3, §10): qam rows are panel rows of the uncut P1 tables, v27's are cut rows, so
qam row = oracle row + `cut`; `cols` index the same ids in both (the table ids equal v27's active_ids).
The batch tensors are compared with tensors rebuilt from the oracle `dataset` stage arrays (Xn_g, M_g, bad_cs_g,
Y_*) of the same v27 config, at the oracle's own rows and cols, with v27's batch_sampler ops.

The option-B checks run on fake data runs: real `Run` dirs and `TableStore` tables with small synthetic arrays.
"""
import datetime as dt
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from qam.common.cache import TableStore
from qam.common.config import load_experiment
from qam.common.errors import ConfigError
from qam.common.runs import Run
from qam.common.settings import settings
from qam.data_processing.processor import DataProcessor
from qam.data_processing.targets import TARGET_HORIZONS, TARGET_NAMES
from qam.model.architectures.base import Model
from qam.model.dataloader import DataLoader, purge_rows, walk_forward_folds
from qam.model.experiment import ModelExperiment
from qam.model.runtime import seed_all
from tests.oracle.parity import (
    PARITY_THREADS,
    TRAIN_CONFIGS,
    assert_bitexact,
    qam_model_sections,
    train_overrides,
    v27_config,
)
from tests.oracle.runner import run_oracle
from tests.qam_model_env import build_data_run
from tests.qam_model_env import experiment as _experiment
from tests.qam_model_env import set_env as _env
from tests.qam_model_env import write_experiment as _write

TRAIN_IDS = ("train_wide", "train_degenerate")


@pytest.fixture(autouse=True)
def _pinned_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(PARITY_THREADS)
    yield
    torch.set_num_threads(before)


# ---- real tables: `qam data` on the warehouse of an oracle train config ----


@pytest.fixture(scope="module")
def real(request, tmp_path_factory):
    """real(config_id) -> (ModelExperiment, DataLoader) on qam tables equivalent to that oracle train config."""
    cache: dict = {}

    def get(config_id: str):
        if config_id not in cache:
            warehouse = request.getfixturevalue(TRAIN_CONFIGS[config_id].warehouse)
            with pytest.MonkeyPatch.context() as mp:
                loaded, _, name = build_data_run(mp, config_id, tmp_path_factory.mktemp(f"qam_{config_id}"), warehouse)
                cache[config_id] = (loaded, DataLoader.from_experiment(loaded, name))
        return cache[config_id]

    return get


DATASET_ARRAYS = ("calendar", "active_ids", "decision_indices", "Xn_g", "M_g", "bad_cs_g", "slots_g") + tuple(
    f"Y_{t}" for t in TARGET_NAMES
)


@pytest.fixture(scope="module")
def oracle_dataset(request, tmp_path_factory):
    """oracle_dataset(config_id) -> the v27 `dataset` stage arrays of that train config (cut rows)."""
    cache: dict = {}

    def get(config_id: str) -> dict[str, np.ndarray]:
        if config_id not in cache:
            run = TRAIN_CONFIGS[config_id]
            out = run_oracle(
                "dataset",
                warehouse=request.getfixturevalue(run.warehouse),
                workdir=tmp_path_factory.mktemp(f"dataset_{config_id}"),
                overrides=train_overrides(config_id),
            )
            cache[config_id] = {n: np.load(out / f"{n}.npy", allow_pickle=False) for n in DATASET_ARRAYS}
        return cache[config_id]

    return get


def _oracle_folds(out: Path) -> dict:
    return json.loads((out / "folds.json").read_text())


def _dates(calendar: np.ndarray, rows: np.ndarray) -> list[str]:
    return [str(d) for d in np.datetime_as_string(calendar[rows], unit="D")]


@pytest.mark.parametrize("config_id", TRAIN_IDS)
def test_decision_rows_vs_oracle(real, oracle_train, config_id):
    _, loader = real(config_id)
    doc = _oracle_folds(oracle_train(config_id))
    expected = np.asarray(doc["decision_rows"], dtype=np.int64) + doc["cut"]
    assert_bitexact(loader.decision_rows, expected, "decision_rows")


@pytest.mark.parametrize("config_id", TRAIN_IDS)
def test_folds_vs_oracle(real, oracle_train, config_id):
    exp, loader = real(config_id)
    doc = _oracle_folds(oracle_train(config_id))
    calendar = loader.tables.features["calendar"]
    folds = loader.folds()
    assert [f.name for f in folds] == [f["name"] for f in doc["folds"]]
    for ours, theirs in zip(folds, doc["folds"], strict=True):
        for part in ("train", "val", "test"):
            rows = getattr(ours, part)
            assert rows.dtype == np.int64
            assert _dates(calendar, rows) == theirs[part], (ours.name, part)
    # The test block ends at the data run's period end (v27's test_end).
    assert loader.period_end == exp.data.period.end
    last = _row_of(calendar, exp.data.period.end)
    assert folds[-1].test[-1] == loader.decision_rows[loader.decision_rows <= last][-1]


def _row_of(calendar: np.ndarray, day: dt.date) -> int:
    return int(np.searchsorted(calendar, np.datetime64(day, "D"), side="right")) - 1


@pytest.mark.parametrize(
    "experiment, purge", [("raw_t1", 2), ("risk_t1", 2), ("risk_t5", 6)], ids=["raw_t1:2", "risk_t1:2", "risk_t5:6"]
)
def test_purge_derivation(experiment, purge):
    sections = qam_model_sections({}, experiment=experiment)
    derived = purge_rows(sections["training"]["target"], sections["evaluation"]["target"])
    assert derived == purge == int(v27_config({})["experiments"][experiment]["purge"])


def test_target_horizons():
    assert TARGET_HORIZONS == {"raw_1d": 1, "risk_1d": 1, "raw_5d": 5, "risk_5d": 5}
    assert set(TARGET_HORIZONS) == set(TARGET_NAMES)


_CALENDAR = pd.bdate_range("2017-01-02", periods=120).values.astype("datetime64[D]")
_DECISION = np.arange(10, 120, dtype=np.int64)


@pytest.mark.parametrize(
    "test_start, val_days",
    [(_CALENDAR[20], 400), (_CALENDAR[40], 400), (_CALENDAR[40], 15)],
    ids=["hist_end<0", "train_end<0", "val_start<purge"],
)
def test_negative_fold_raises(test_start, val_days):
    # v27 slices decision_idx[:-k] there (T10): training on almost every row, val and test included.
    with pytest.raises(ConfigError, match="fold_01"):
        walk_forward_folds(
            _DECISION, _CALENDAR, test_start=test_start, test_end=_CALENDAR[-1],
            n_folds=1, purge=6, embargo=5, val_days=val_days,
        )  # fmt: skip


@pytest.mark.parametrize("test_pos, train_rows", [(37, 0), (38, 1)], ids=["train_end=0", "train_end=1"])
def test_empty_training_block_raises(test_pos, train_rows):
    # Test block at decision position p: hist_end = p - 6 - 5, val_start = hist_end - 20, train_end = val_start - 6.
    # train_end 0 leaves no training row (v27 would fail in make_day_weights); 1 is the first fold that trains.
    kwargs = dict(test_end=_CALENDAR[-1], n_folds=1, purge=6, embargo=5, val_days=20)
    test_start = _CALENDAR[_DECISION[test_pos]]
    if train_rows == 0:
        with pytest.raises(ConfigError, match="fold_01"):
            walk_forward_folds(_DECISION, _CALENDAR, test_start=test_start, **kwargs)
    else:
        (fold,) = walk_forward_folds(_DECISION, _CALENDAR, test_start=test_start, **kwargs)
        np.testing.assert_array_equal(fold.train, _DECISION[:1])
        np.testing.assert_array_equal(fold.val, _DECISION[7:27])


def test_walk_forward_folds_rule():
    # Positions in the decision rows (notes-p2 §2): test from position 70; hist_end = 70 - 6 - 5 = 59;
    # val = [39, 59); train = [0, 33). The extra test row of array_split goes to the earlier fold.
    folds = walk_forward_folds(
        _DECISION, _CALENDAR, test_start=_CALENDAR[80], test_end=_CALENDAR[-1],
        n_folds=2, purge=6, embargo=5, val_days=20,
    )  # fmt: skip
    first, second = folds
    assert (first.name, second.name) == ("fold_01", "fold_02")
    np.testing.assert_array_equal(first.test, _DECISION[70:90])
    np.testing.assert_array_equal(first.val, _DECISION[39:59])
    np.testing.assert_array_equal(first.train, _DECISION[:33])
    np.testing.assert_array_equal(second.test, _DECISION[90:110])
    np.testing.assert_array_equal(second.val, _DECISION[59:79])
    np.testing.assert_array_equal(second.train, _DECISION[:53])
    # A test end inside the calendar cuts the last block; more folds than test rows skip the empty ones.
    short = walk_forward_folds(
        _DECISION, _CALENDAR, test_start=_CALENDAR[80], test_end=_CALENDAR[81],
        n_folds=3, purge=6, embargo=5, val_days=20,
    )  # fmt: skip
    assert [f.name for f in short] == ["fold_01", "fold_02"]
    assert [len(f.test) for f in short] == [1, 1]


# ---- batches ----


def _expected_batch(ds: dict, rows: np.ndarray, cols: np.ndarray, exp: ModelExperiment) -> dict[str, torch.Tensor]:
    """v27's iter_batches (batch_sampler.py:34-61) on the oracle's arrays, at the oracle's rows and cols."""
    lookback, max_missing = exp.inputs.lookback, exp.inputs.max_missing
    t = torch.as_tensor(rows, dtype=torch.long)
    c = torch.as_tensor(cols)
    safe, real = c.clamp(min=0), c >= 0
    bad = torch.from_numpy(ds["bad_cs_g"])
    mask = real & (bad[t[:, None], safe] - bad[(t - lookback)[:, None], safe] <= max_missing)
    window = t[:, None, None] + torch.arange(-lookback, 0)[None, None, :]
    x = torch.from_numpy(ds["Xn_g"])[window, safe[:, :, None]].float().masked_fill(~mask[:, :, None, None], 0.0)
    out = {"x": x, "mask": mask, "market": torch.from_numpy(ds["M_g"])[t]}
    for role, target in (("train", exp.training.target), ("eval", exp.evaluation.target), ("raw_1d", "raw_1d")):
        y = torch.where(real, torch.from_numpy(ds[f"Y_{target}"])[t[:, None], safe], float("nan"))
        out[f"{role}.y"] = torch.nan_to_num(y, nan=0.0)
        out[f"{role}.valid"] = mask & ~torch.isnan(y)
    return out


@pytest.mark.parametrize("config_id", TRAIN_IDS)
def test_batches_vs_oracle(real, oracle_train, oracle_dataset, config_id):
    """Every train batch of every (fold, seed, epoch): rows and cols equal the oracle's; epoch 1's tensors too.

    The batch order depends on more than the DataLoader. v27 reseeds (seed_all) and builds the model before the
    first shuffle; the model init draws from the torch generator that randperm (the stock subsample) draws from,
    and every train forward draws dropout masks from it between two randperm calls. So the test does what v27's
    loop does to the generators: seed_all, build the same model, and run one train-mode forward per batch. The
    forward's draws depend on tensor shapes only, never on the weights, so no backward or optimizer step is needed
    (val, loss and AdamW draw nothing). The numpy shuffle sees only the seed: nothing else uses numpy's generator.
    """
    exp, loader = real(config_id)
    out = oracle_train(config_id)
    ds = oracle_dataset(config_id)
    cut = _oracle_folds(out)["cut"]
    meta = json.loads((out / "meta.json").read_text())
    assert_bitexact(loader.tables.features["ids"], ds["active_ids"], "ids")
    assert_bitexact(loader.decision_rows, ds["decision_indices"].astype(np.int64) + cut, "decision_rows")
    tr = exp.training
    folds = {f.name: f for f in loader.folds()}
    assert list(folds) == meta["folds"]
    n_randperm_seen = 0
    for fold in meta["folds"]:
        for seed in meta["seeds"]:
            key = f"{fold}_s{seed}"
            with np.load(out / f"batches_{key}.npz") as npz:
                oracle = {k: npz[k] for k in npz.files}
            bounds = np.concatenate([[0], np.cumsum(oracle["batch_size"])])
            seed_all(seed)
            model = Model.load(exp.architecture.name, exp.architecture.params, inputs=loader.model_inputs)
            model.train()
            n = 0
            for epoch in range(1, int(oracle["epoch"].max()) + 1):
                batches = loader.batches(
                    folds[fold].train, shuffle=tr.shuffle, subsample=tr.subsample_stocks, batch_dates=tr.batch_dates
                )
                for batch, labels in batches:
                    where = f"{key} batch {n}"
                    assert int(oracle["epoch"][n]) == epoch, where
                    rows = oracle["date_index"][bounds[n] : bounds[n + 1]]
                    cols = oracle["cols"][bounds[n] : bounds[n + 1]]
                    assert_bitexact(batch.rows.numpy(), rows + cut, f"{where} rows")
                    assert_bitexact(batch.cols.numpy(), cols, f"{where} cols")
                    if epoch == 1:
                        expected = _expected_batch(ds, rows, cols, exp)
                        got = {"x": batch.x, "mask": batch.mask, "market": batch.market}
                        for role, (y, valid) in labels.items():
                            got[f"{role}.y"], got[f"{role}.valid"] = y, valid
                        assert set(got) == set(expected)
                        for name, value in expected.items():
                            assert_bitexact(got[name].numpy(), value.numpy(), f"{where} {name}")
                        assert batch.x.is_contiguous()
                    model(batch)  # the dropout draws v27's forward makes before the next randperm
                    n += 1
            assert n == len(oracle["batch_size"]), key
            n_randperm_seen += int(oracle["n_randperm"])
    if config_id == "train_wide":
        assert tr.subsample_stocks is not None and n_randperm_seen > 0  # the subsample path was exercised
    else:
        assert tr.subsample_stocks is None and n_randperm_seen == 0


def test_subsample_noop_draws_nothing(real):
    # Q9 / T12: a subsample of K or more slots keeps every slot in order and draws no randperm.
    _, loader = real("train_degenerate")
    slots = loader.tables.features["slots"]
    k = slots.shape[1]
    rows = loader.decision_rows[:20]
    for subsample in (None, k, k + 5):
        torch.manual_seed(0)
        before = torch.get_rng_state()
        cols = [b.cols for b, _ in loader.batches(rows, shuffle=False, subsample=subsample, batch_dates=8)]
        assert torch.equal(torch.get_rng_state(), before), subsample
        assert_bitexact(torch.cat(cols).numpy(), slots[rows].astype(np.int64), f"cols subsample={subsample}")
    torch.manual_seed(0)
    torch.randperm(k)
    after_one = torch.get_rng_state()
    torch.manual_seed(0)
    batches = list(loader.batches(rows[:8], shuffle=False, subsample=k - 1, batch_dates=8))
    assert torch.equal(torch.get_rng_state(), after_one)  # one randperm(K) per batch
    (batch, labels), = batches
    assert batch.cols.shape == (8, k - 1) and all(y.shape == (8, k - 1) for y, _ in labels.values())


def test_shuffle_permutes_a_copy_once(real):
    _, loader = real("train_degenerate")
    rows = loader.decision_rows[:37].copy()
    kept = rows.copy()
    np.random.seed(5)
    batches = loader.batches(rows, shuffle=True, subsample=None, batch_dates=16)
    seen = np.concatenate([b.rows.numpy() for b, _ in batches])
    state = np.random.get_state()[1]
    np.random.seed(5)
    expected = kept.copy()
    np.random.shuffle(expected)
    np.testing.assert_array_equal(rows, kept)  # the caller's rows are not shuffled in place
    np.testing.assert_array_equal(seen, expected)
    np.testing.assert_array_equal(np.random.get_state()[1], state)
    # Without shuffle: chronological chunks of batch_dates, no numpy draw.
    np.random.seed(5)
    seeded = np.random.get_state()[1]
    chunks = [b.rows.numpy() for b, _ in loader.batches(rows, shuffle=False, subsample=None, batch_dates=16)]
    assert [len(c) for c in chunks] == [16, 16, 5]
    np.testing.assert_array_equal(np.concatenate(chunks), kept)
    np.testing.assert_array_equal(np.random.get_state()[1], seeded)


def test_batches_refuse_rows_without_a_full_window(real):
    # A row before `lookback` would index negative window rows, which torch wraps around to the panel's end.
    exp, loader = real("train_degenerate")
    with pytest.raises(ValueError, match="lookback"):
        next(loader.batches(np.array([exp.inputs.lookback - 1]), shuffle=False, subsample=None, batch_dates=4))


def test_model_inputs(real):
    exp, loader = real("train_wide")
    f = loader.tables.features
    assert loader.model_inputs.n_features == f["normalized"].shape[2] == len(loader.tables.features_manifest["names"])
    assert loader.model_inputs.market_dims == f["market"].shape[1]
    assert loader.model_inputs.lookback == exp.inputs.lookback


# ---- option B: fake data runs ----

_D, _N, _F, _K, _M = 130, 6, 3, 4, 2
_FAKE_WAREHOUSE = {"size": 1, "mtime_ns": 1}


def _fake_arrays(seed: int = 0, *, ids_shift: int = 0, calendar_shift: int = 0) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    calendar = pd.bdate_range("2016-01-04", periods=_D).values.astype("datetime64[D]")
    calendar = calendar + np.timedelta64(calendar_shift, "D")
    ids = np.arange(100, 100 + _N, dtype=np.int64) + ids_shift
    slots = np.full((_D, _K), -1, dtype=np.int32)
    slots[40:] = rng.integers(0, _N, size=(_D - 40, _K)).astype(np.int32)
    features = {
        "calendar": calendar,
        "ids": ids,
        "normalized": rng.standard_normal((_D, _N, _F)).astype(np.float16),
        "market": rng.standard_normal((_D, _M)).astype(np.float32),
        "slots": slots,
        "bad_cs": np.zeros((_D + 1, _N), dtype=np.int64),
    }
    targets = {t: rng.standard_normal((_D, _N)).astype(np.float32) for t in TARGET_NAMES}
    targets.update(calendar=calendar, ids=ids)
    return features, targets


def _fake_exp(**data_changes) -> dict:
    exp = _experiment({})
    for path, value in data_changes.items():
        section, field = path.split("__")
        exp["data"][section][field] = value
    return exp


def _fake_data_run(
    name: str,
    exp: dict,
    *,
    features: dict | None = None,
    targets: dict | None = None,
    stale_code: bool = False,
    fail: bool = False,
) -> str:
    """A data run as DataProcessor leaves it: a Run dir whose meta names two TableStore tables."""
    model = ModelExperiment.model_validate(exp)
    resolved = model.model_dump(mode="json")
    default_f, default_t = _fake_arrays()
    arrays = {"features": features or default_f, "targets": targets or default_t}
    inputs = DataProcessor(model, resolved, name).table_inputs(_FAKE_WAREHOUSE)
    keys = {}
    run = Run.start("data", name, resolved)
    try:
        with run:
            for kind, (spec, files) in inputs.items():
                code = TableStore.code_hashes(files)
                if stale_code:
                    code = {**code, next(iter(code)): "0" * 64}
                key = f"{kind}_{run.id}"
                TableStore(kind).write(
                    key, arrays[kind], {"warehouse": _FAKE_WAREHOUSE, "spec": spec, "code": code, "run_id": run.id}
                )
                keys[kind] = key
            run.set_meta(data=keys)
            if fail:
                raise RuntimeError("build failed")
    except RuntimeError:
        assert fail
    return run.id


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    exp_dir = _env(monkeypatch, tmp_path)
    return exp_dir


def _load(exp_dir: Path, name: str, exp: dict) -> ModelExperiment:
    _write(exp_dir, name, exp)
    return load_experiment("train", name, ModelExperiment)[0]


def test_finds_latest_done_data_run(fake_env):
    exp = _fake_exp()
    first = _fake_data_run("x", exp)
    second = _fake_data_run("x", exp, features=_fake_arrays(1)[0], targets=_fake_arrays(1)[1])
    _fake_data_run("x", exp, fail=True)  # newer, but failed
    _fake_data_run("other", exp)  # newer, but another experiment
    assert first != second
    loader = DataLoader.from_experiment(_load(fake_env, "x", exp), "x")
    assert loader.data_run_id == second
    assert loader.tables.keys == {"features": f"features_{second}", "targets": f"targets_{second}"}
    np.testing.assert_array_equal(loader.tables.features["normalized"], _fake_arrays(1)[0]["normalized"])
    assert loader.period_end == dt.date.fromisoformat(exp["data"]["period"]["end"])
    expected_rows = np.arange(max(40, exp["inputs"]["lookback"]), _D, dtype=np.int64)
    assert_bitexact(loader.decision_rows, expected_rows, "decision_rows")


def test_no_data_run_is_config_error(fake_env):
    exp = _fake_exp()
    _fake_data_run("x", exp, fail=True)
    with pytest.raises(ConfigError, match="qam data x"):
        DataLoader.from_experiment(_load(fake_env, "x", exp), "x")


@pytest.mark.parametrize(
    "change", [{"universe__top_k": 30}, {"normalizer__name": "robust"}], ids=["universe", "normalizer"]
)
def test_rejects_mismatched_data_section(fake_env, change):
    _fake_data_run("x", _fake_exp(**change))
    with pytest.raises(ConfigError, match=r"qam data x"):
        DataLoader.from_experiment(_load(fake_env, "x", _fake_exp()), "x")


@pytest.mark.parametrize("which", ["failed", "other_experiment", "train_run", "missing"])
def test_given_data_run_must_be_a_done_data_run_of_the_experiment(fake_env, which):
    # `qam train` passes the data run it found before its own run started; any other dir is refused.
    exp = _fake_exp()
    loaded = _load(fake_env, "x", exp)
    runs = settings().runs_root
    if which == "failed":
        path = runs / "data" / _fake_data_run("x", exp, fail=True)
    elif which == "other_experiment":
        path = runs / "data" / _fake_data_run("other", exp)
    elif which == "train_run":
        _fake_data_run("x", exp)
        with Run.start("train", "x", {}) as run:
            pass
        path = run.path
    else:
        path = runs / "data" / "no_such_run"
    with pytest.raises(ConfigError, match="finished data run"):
        DataLoader.from_experiment(loaded, "x", data_run=path)


def test_given_data_run_is_the_one_read(fake_env):
    exp = _fake_exp()
    first = _fake_data_run("x", exp)
    _fake_data_run("x", exp, features=_fake_arrays(1)[0], targets=_fake_arrays(1)[1])  # newer
    loaded = _load(fake_env, "x", exp)
    assert DataLoader.data_run(loaded, "x").name != first
    loader = DataLoader.from_experiment(loaded, "x", data_run=settings().runs_root / "data" / first)
    assert loader.data_run_id == first and loader.tables.keys["features"] == f"features_{first}"


def test_period_override_warns_and_sets_end(fake_env, caplog):
    # Review Focus 1: `qam data x --end <day>` builds tables for another period; training uses that period's end.
    # The fake calendar (2016-01-04 .. 2016-07-01) runs past the overridden end, so the folds must stop at it.
    start, end = dt.date(2016, 3, 1), dt.date(2016, 6, 15)
    exp = _fake_exp(period__start=start.isoformat())  # the YAML's end, 2019-03-01, is past the calendar
    exp["splits"].update(test_start="2016-05-16", val_days=10)
    _fake_data_run("x", _fake_exp(period__start=start.isoformat(), period__end=end.isoformat()))
    with caplog.at_level(logging.WARNING, logger="qam"):
        loader = DataLoader.from_experiment(_load(fake_env, "x", exp), "x")
    assert loader.period_end == end
    assert (loader.period.start, loader.period.end) == (start, end)
    calendar = np.asarray(loader.tables.features["calendar"])
    last_test = calendar[loader.folds()[-1].test[-1]]
    assert last_test <= np.datetime64(end) < calendar[-1]
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING and "period" in r.getMessage()]
    assert len(warnings) == 1 and end.isoformat() in warnings[0].getMessage()
    # The data run's meta has no record of overrides, so the warning names both causes.
    assert "--start/--end override" in warnings[0].getMessage()
    assert "without rerunning `qam data`" in warnings[0].getMessage()


def test_same_period_does_not_warn(fake_env, caplog):
    exp = _fake_exp()
    _fake_data_run("x", exp)
    with caplog.at_level(logging.WARNING, logger="qam"):
        DataLoader.from_experiment(_load(fake_env, "x", exp), "x")
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.parametrize("shift", ["ids", "calendar"])
def test_tables_alignment_checked(fake_env, shift):
    exp = _fake_exp()
    features = _fake_arrays()[0]
    targets = _fake_arrays(**{f"{shift}_shift": 1})[1]
    _fake_data_run("x", exp, features=features, targets=targets)
    with pytest.raises(ConfigError, match=shift):
        DataLoader.from_experiment(_load(fake_env, "x", exp), "x")


def test_missing_table_is_config_error(fake_env):
    exp = _fake_exp()
    run_id = _fake_data_run("x", exp)
    TableStore("targets").path(f"targets_{run_id}").joinpath("manifest.json").unlink()
    with pytest.raises(ConfigError, match="targets table"):
        DataLoader.from_experiment(_load(fake_env, "x", exp), "x")


def test_code_change_warns_but_loads(fake_env, caplog):
    exp = _fake_exp()
    run_id = _fake_data_run("x", exp, stale_code=True)
    with caplog.at_level(logging.WARNING, logger="qam"):
        loader = DataLoader.from_experiment(_load(fake_env, "x", exp), "x")
    assert loader.data_run_id == run_id
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(messages) == 2 and all("code" in m for m in messages)


def test_no_fold_is_config_error(fake_env):
    # A test start after the last decision row leaves no test block: say which two dates disagree.
    exp = _fake_exp()
    _fake_data_run("x", exp)
    exp["splits"]["test_start"] = "2030-01-02"
    loader = DataLoader.from_experiment(_load(fake_env, "x", exp), "x")
    with pytest.raises(ConfigError, match=r"splits.test_start 2030-01-02.*period_end"):
        loader.folds()


def test_targets_shared_by_roles_are_copied_once(fake_env, monkeypatch):
    # raw_t1 trains and evaluates on raw_1d, which is also the predictions' label: one copy serves the three roles.
    exp = _experiment({}, experiment="raw_t1")
    _fake_data_run("x", exp)
    loaded = _load(fake_env, "x", exp)
    copies = []
    real_array = np.array

    def counting(obj, *a, **k):
        copies.append(getattr(obj, "shape", None))
        return real_array(obj, *a, **k)

    first = DataLoader.from_experiment(loaded, "x")
    monkeypatch.setattr(np, "array", counting)
    loader = DataLoader(loaded, first.tables, data_run_id=first.data_run_id, period=first.period)
    monkeypatch.undo()
    assert loader._y["train"] is loader._y["eval"] is loader._y["raw_1d"]
    assert copies.count((_D, _N)) == 1  # the target; the features arrays have other shapes


def test_batches_live_on_the_loader_device(fake_env):
    # v27 keeps the data on the training device (target_builder.py:125-133) and draws randperm there. The meta
    # device stands in for CUDA: every batch tensor is on it, and the CPU generator draws nothing.
    exp = _fake_exp()
    _fake_data_run("x", exp)
    loaded = _load(fake_env, "x", exp)
    cpu = DataLoader.from_experiment(loaded, "x")
    assert cpu.device == torch.device("cpu")
    loader = DataLoader.from_experiment(loaded, "x", device="meta")
    assert loader.device == torch.device("meta")
    torch.manual_seed(0)
    before = torch.get_rng_state()
    batches = list(loader.batches(loader.decision_rows[:10], shuffle=False, subsample=_K - 1, batch_dates=4))
    assert torch.equal(torch.get_rng_state(), before)
    assert len(batches) == 3
    for batch, labels in batches:
        tensors = [batch.x, batch.market, batch.mask, batch.rows, batch.cols]
        tensors += [t for pair in labels.values() for t in pair]
        assert all(t.device.type == "meta" for t in tensors)
        assert batch.cols.shape == (len(batch.rows), _K - 1)


def test_missing_p2_section_is_config_error(fake_env):
    exp = _fake_exp()
    _fake_data_run("x", exp)
    del exp["splits"]
    with pytest.raises(ConfigError, match="splits"):
        DataLoader.from_experiment(_load(fake_env, "x", exp), "x")


# ---- schema ----


def test_p2_sections_typed():
    exp, _ = load_experiment("train", "v27_risk_t5", ModelExperiment)
    assert exp.inputs.lookback == 60 and exp.inputs.max_missing == 2
    assert exp.splits.test_start == dt.date(2010, 1, 1) and exp.splits.n_folds == 14
    assert exp.training.target == "risk_5d" and exp.evaluation.target == "raw_5d"
    assert exp.training.subsample_stocks is None and exp.training.time_decay_halflife == 1500
    assert exp.architecture.name == "gated_lstm_transformer" and exp.loss.params == {"tau": 0.1}
    assert exp.selection.name == "ic_plus_tail" and exp.calibration.name == "cs_zscore"


@pytest.mark.parametrize(
    "section, field, value, match",
    [
        ("training", "target", "raw_2d", "raw_2d"),
        ("evaluation", "target", "alpha", "alpha"),
        ("architecture", "params", {"hidden": 8}, "missing params"),
        ("loss", "name", "mse", "unknown Loss"),
        ("training", "batch_dates", 0, "batch_dates"),
        ("training", "extra_key", 1, "extra_key"),
        ("training", "seed", -1, "seed"),  # numpy's legacy seed must be >= 0
        ("training", "seed", 2**32, "seed"),  # ... and < 2**32
    ],
    ids=["train-target", "eval-target", "arch-params", "loss-name", "batch_dates", "extra", "seed", "seed-2**32"],
)
def test_p2_schema_rejects(fake_env, section, field, value, match):
    exp = _fake_exp()
    exp[section][field] = value
    _write(fake_env, "bad", exp)
    with pytest.raises(ConfigError, match=match):
        load_experiment("train", "bad", ModelExperiment)


def test_last_seed_below_2_32(fake_env):
    # Seeds run seed .. seed + n_seeds - 1, each a numpy legacy seed.
    exp = _fake_exp()
    exp["training"]["seed"], exp["training"]["n_seeds"] = 2**32 - 1, 1
    assert _load(fake_env, "ok", exp).training.seed == 2**32 - 1
    exp["training"]["n_seeds"] = 2
    _write(fake_env, "bad", exp)
    with pytest.raises(ConfigError, match="n_seeds"):
        load_experiment("train", "bad", ModelExperiment)
