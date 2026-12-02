"""Universe burn-in (`universe.burn_in_rows`) and the panel-wide membership, bit-exact against the "v27 fixed"
notebook's build_or_load_dataset (oracles/nb_v27_fixed_298035e; notes-p5 §3.1-§3.3).

The notebook starts its refreshes up to 300 rows before START (no earlier than Y_WIN + 1) and carries the hysteresis
through them (D1). qam's `select` returns the main refreshes in the v27 fields and the burn-in ones apart;
`panel_membership` spans both, over every panel id (the notebook's `mem_all`).
"""
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from qam.common import config as cfg
from qam.common.config import load_experiment
from qam.common.errors import ConfigError
from qam.data_processing.prices import load_prices, period_rows
from qam.data_processing.universe import panel_membership, select
from qam.model.experiment import ModelExperiment
from tests.oracle.nb298 import NB_SETUPS, load_npz
from tests.oracle.parity import TRACE_CONFIGS, assert_bitexact, qam_data_section, trace_overrides
from tests.qam_nb298 import nb_universe_params

WARMUP_DAYS = 550  # the notebook's INTERVAL 550 DAY, as v27's
SETUPS = ("nb_aligned", "nb_unaligned")
V27_FIELDS = ("ids", "slots", "refresh_row", "until_row", "refresh_sid", "membership")


@pytest.fixture(scope="module")
def built(request):
    """built(setup) -> (Prices, Universe, notebook meta, trace.npz, cache.npz, u_rows), one build per setup."""
    cache = {}

    def get(setup):
        if setup not in cache:
            out = request.getfixturevalue(setup)
            warehouse = request.getfixturevalue(NB_SETUPS[setup].warehouse)
            meta = json.loads((out / "meta.json").read_text())
            start, end = (date.fromisoformat(NB_SETUPS[setup].overrides[k]) for k in ("START_DATE", "TEST_END"))
            prices = load_prices(warehouse, start, end, WARMUP_DAYS)
            first, last = period_rows(prices.calendar, start, end)
            assert (first, last) == (meta["trace"]["first_idx"], meta["trace"]["last_idx"])
            universe = select(prices, first, last, **nb_universe_params(meta))
            nb = (load_npz(out / "trace.npz"), load_npz(out / "cache.npz"), pd.read_parquet(out / "u_rows.parquet"))
            cache[setup] = (prices, universe, meta, *nb)
        return cache[setup]

    return get


def test_nb_universe_params_are_the_notebooks():
    # The values the plan maps (K from the setup; TTL 60, buffer 0.10, X_WIN 20, Y_WIN 30 from cell 2).
    meta = {"constants": {"K": 60, "BUFFER_RATIO": 0.1, "TTL": 60, "X_WIN": 20, "Y_WIN": 30}}
    assert nb_universe_params(meta) == {
        "top_k": 60, "buffer": 0.1, "refresh_days": 60, "dv_window": 20, "history_window": 30, "burn_in_rows": 300,
    }  # fmt: skip


@pytest.mark.parametrize("setup", SETUPS)
def test_refreshes_vs_notebook(built, setup):
    prices, u, meta, trace, _, u_rows = built(setup)
    k = u.refresh_sid.shape[1]
    first = meta["trace"]["first_idx"]
    assert (u.burn_refresh_row < first).all() and (u.refresh_row >= first).all()
    assert u.burn_refresh_row.tolist() == list(range(meta["trace"]["pit_start_idx"], first, 60))
    rows = np.concatenate([u.burn_refresh_row, u.refresh_row])
    assert_bitexact(rows, trace["refreshes"].astype(np.int64), "refreshes")
    # u_rows: one row per (refresh, slot), in refresh then slot order; pads carry sid -1.
    assert u_rows["slot"].tolist() == list(range(k)) * len(rows)
    nb_sid = u_rows["sid"].to_numpy().astype(np.int64).reshape(len(rows), k)
    assert_bitexact(np.concatenate([u.burn_refresh_sid, u.refresh_sid]), nb_sid, "refresh_sid")
    # The main refreshes' until, as panel rows (the last is calendar[last_idx] + 1 day).
    until = np.searchsorted(prices.calendar, u_rows["until"].to_numpy().astype("datetime64[D]")[::k])
    assert_bitexact(u.until_row, until[len(u.burn_refresh_row) :].astype(np.int64), "until_row")


@pytest.mark.parametrize("setup", SETUPS)
def test_ids_are_active_ids(built, setup):
    _, u, _, _, nb_cache, _ = built(setup)
    assert_bitexact(u.ids, nb_cache["active_ids"], "ids")


@pytest.mark.parametrize("setup", SETUPS)
def test_slots_vs_notebook(built, setup):
    _, u, meta, _, nb_cache, _ = built(setup)
    first, cut = meta["trace"]["first_idx"], meta["trace"]["cut"]
    assert (u.slots[:first] == -1).all()
    assert_bitexact(u.slots[cut:], nb_cache["slots"], "slots")


@pytest.mark.parametrize("setup", SETUPS)
def test_panel_membership_is_mem_all(built, setup):
    prices, u, meta, trace, _, _ = built(setup)
    mem = panel_membership(u, prices)
    assert_bitexact(mem, trace["mem_all"], "mem_all")
    assert not mem[: meta["trace"]["pit_start_idx"]].any()
    # From the first main refresh on, the panel membership is the universe's own, over the panel's columns.
    cols = np.searchsorted(prices.ids, u.ids)
    first = meta["trace"]["first_idx"]
    assert_bitexact(mem[first:, cols], u.membership[first:], "membership")


@pytest.mark.parametrize("config_id", ("default", "padding"))
def test_burn_in_zero_is_v27(request, oracle_trace, config_id):
    """burn_in_rows 0: every v27 field equals v27's dump, and the burn-in arrays are empty."""
    warehouse = request.getfixturevalue(TRACE_CONFIGS[config_id].warehouse)
    section = qam_data_section(trace_overrides(config_id))
    assert section["universe"]["burn_in_rows"] == 0
    start, end = (date.fromisoformat(section["period"][k]) for k in ("start", "end"))
    prices = load_prices(warehouse, start, end, WARMUP_DAYS)
    first, last = period_rows(prices.calendar, start, end)
    u = select(prices, first, last, **section["universe"])
    trace = oracle_trace(config_id)
    cut = int(np.load(trace / "cut.npy"))
    oracle = {
        "ids": np.load(trace / "active_ids.npy"),
        "refresh_row": np.load(trace / "u_refresh_row.npy"),
        "until_row": np.load(trace / "u_until_row.npy"),
        "refresh_sid": np.load(trace / "u_sid.npy"),
    }
    for name, want in oracle.items():
        assert_bitexact(getattr(u, name), want, name)
    assert_bitexact(u.slots[cut:], np.load(trace / "slots.npy"), "slots")
    assert_bitexact(u.membership[cut:], np.load(trace / "mem.npy"), "membership")
    assert u.burn_refresh_row.dtype == np.int64 and u.burn_refresh_row.shape == (0,)
    assert u.burn_refresh_sid.dtype == np.int64 and u.burn_refresh_sid.shape == (0, u.refresh_sid.shape[1])
    # Without burn-in, the panel membership is the universe's membership spread over the panel's columns.
    mem = panel_membership(u, prices)
    cols = np.searchsorted(prices.ids, u.ids)
    assert_bitexact(mem[:, cols], u.membership, "membership")
    assert not np.delete(mem, cols, axis=1).any()


def test_burn_in_starts_after_history_window(synth_warehouse):
    """The first burn-in refresh is never before history_window + 1 (the notebook's max(Y_WIN + 1, ...))."""
    prices = load_prices(synth_warehouse, date(2016, 7, 1), date(2017, 3, 1), WARMUP_DAYS)
    first, last = period_rows(prices.calendar, date(2016, 7, 1), date(2017, 3, 1))
    kw = dict(top_k=20, buffer=0.1, refresh_days=60, dv_window=20, history_window=30)
    deep = select(prices, first, last, burn_in_rows=10_000, **kw)
    assert deep.burn_refresh_row.tolist() == list(range(31, first, 60))
    short = select(prices, first, last, burn_in_rows=61, **kw)
    assert short.burn_refresh_row.tolist() == [first - 61, first - 1]


def _write_data_only(tmp_path: Path, monkeypatch, universe: dict) -> None:
    exp_dir = tmp_path / "experiments"
    exp_dir.mkdir()
    monkeypatch.setattr(cfg, "EXPERIMENT_DIRS", {t: str(exp_dir) for t in ("data", "train", "portfolio")})
    data = qam_data_section({})
    data["universe"] = universe
    data["period"] = {k: date.fromisoformat(v) for k, v in data["period"].items()}
    (exp_dir / "bad.yaml").write_text(yaml.safe_dump({"data": data}, default_flow_style=False, sort_keys=False))


def test_yaml_without_burn_in_rows_rejected(tmp_path, monkeypatch):
    universe = {k: v for k, v in qam_data_section({})["universe"].items() if k != "burn_in_rows"}
    _write_data_only(tmp_path, monkeypatch, universe)
    with pytest.raises(ConfigError, match="burn_in_rows"):
        load_experiment("data", "bad", ModelExperiment)


def test_negative_burn_in_rows_rejected(tmp_path, monkeypatch):
    _write_data_only(tmp_path, monkeypatch, {**qam_data_section({})["universe"], "burn_in_rows": -1})
    with pytest.raises(ConfigError, match="burn_in_rows"):
        load_experiment("data", "bad", ModelExperiment)


def test_shipped_v27_experiments_have_no_burn_in():
    for name in ("v27_raw_t1", "v27_risk_t1", "v27_risk_t5"):
        exp, _ = load_experiment("data", name, ModelExperiment)
        assert exp.data.universe.burn_in_rows == 0, name
