"""v27_f34_pit: v27's 34 features with the point-in-time `r_mkt` of the "v27 fixed" notebook
(oracles/nb_v27_fixed_298035e; notes-p5 §3.1, §3.3 items 3-4, §3.5, §8.5).

`r_mkt` averages, on each panel row, the ids that hold a slot of a refresh (burn-in included) on that row, over the
uncut all-ids panel; v27_f34 averages every universe id, future members included (B2). The oracle tests run `qam data`
through the CLI on the notebook's own setups and compare the features table with the notebook's dump.
"""
import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from qam.common.config import PACKAGE_ROOT
from qam.common.errors import ConfigError
from qam.data_processing.feature_sets import v27_f34 as v27_f34_mod
from qam.data_processing.feature_sets.base import FeatureSet
from qam.data_processing.feature_sets.v27_f34 import V27F34
from qam.data_processing.feature_sets.v27_f34_pit import V27F34Pit
from qam.data_processing.prices import load_prices
from tests.oracle.nb298 import NB_SETUPS, load_npz
from tests.oracle.parity import assert_bitexact
from tests.qam_nb298 import data_section, nb_data_section, qam_data
from tests.test_processor import _edit_file, _env, _processor, _write

SETUPS = ("nb_aligned", "nb_unaligned")
# notes-p5 §8.5: the notebook's second run ended 2018-10-18 instead of 2019-03-01.
APPEND_START, APPEND_ENDS = "2016-07-01", ("2018-10-18", "2019-03-01")
# The notebook's midrank RankGauss: tied values share one midrank, so the later end's extra columns cannot move them.
# v27's rankgauss breaks ties by an unstable argsort over the whole row, so those (non-member) columns reorder tied
# members: 6179 cells of dist_high_20, dist_low_20 and four others differ, every one tied.
APPEND_NORMALIZER = "rankgauss_mid"
APPEND_UNIVERSE = {
    "top_k": 60, "buffer": 0.1, "refresh_days": 60, "dv_window": 20, "history_window": 30, "burn_in_rows": 300,
}  # fmt: skip


@pytest.fixture(scope="module")
def built(request, tmp_path_factory):
    """built(setup) -> (features arrays, manifest, notebook meta, trace.npz, cache.npz): one qam run per setup."""
    cache = {}

    def get(setup):
        if setup not in cache:
            out = request.getfixturevalue(setup)
            warehouse = request.getfixturevalue(NB_SETUPS[setup].warehouse)
            meta = json.loads((out / "meta.json").read_text())
            root = tmp_path_factory.mktemp(f"qam_{setup}")
            features, manifest = qam_data(root, warehouse, setup, nb_data_section(meta))
            cache[setup] = (features, manifest, meta, load_npz(out / "trace.npz"), load_npz(out / "cache.npz"))
        return cache[setup]

    return get


def test_variant_contract():
    fs = FeatureSet.load("v27_f34_pit")
    assert isinstance(fs, V27F34Pit) and fs.name == "v27_f34_pit"
    assert V27F34Pit.NAMES == V27F34.NAMES
    assert V27F34Pit.WARMUP_CALENDAR_DAYS == 550 and V27F34Pit.MIN_PANEL_ROWS == 252
    FeatureSet.check("v27_f34_pit", {})


def test_build_without_panel_rejected(synth_warehouse):
    prices = load_prices(synth_warehouse, date(2016, 7, 1), date(2017, 3, 1), 550)
    with pytest.raises(ConfigError, match="panel"):
        V27F34Pit().build(prices)


@pytest.mark.parametrize("setup", SETUPS)
def test_r_mkt_vs_notebook(built, setup):
    f, manifest, meta, trace, _ = built(setup)
    assert manifest["first_idx"] == meta["trace"]["first_idx"]
    assert_bitexact(f["calendar"], trace["calendar"].astype("datetime64[D]"), "calendar")
    nb = trace["r_mkt_pit_1d"]
    assert nb.shape in ((len(f["calendar"]),), (len(f["calendar"]), 1))
    assert_bitexact(f["r_mkt"], nb.reshape(-1), "r_mkt")
    # Rows before the first burn-in refresh have no member: exactly the first pit_start_idx rows are NaN.
    nan_rows = np.flatnonzero(np.isnan(f["r_mkt"]))
    assert nan_rows.tolist() == list(range(meta["trace"]["pit_start_idx"]))


@pytest.mark.parametrize("setup", SETUPS)
def test_raw_vs_notebook(built, setup):
    f, manifest, meta, _, nb_cache = built(setup)
    assert manifest["names"] == meta["FEATURES"] == list(V27F34.NAMES)
    assert_bitexact(f["ids"], nb_cache["active_ids"], "ids")
    assert_bitexact(f["raw"][meta["trace"]["cut"] :], nb_cache["X_dense"], "raw[cut:] (X_dense)")


@pytest.mark.parametrize("setup", SETUPS)
def test_burn_in_refreshes_in_table(built, setup):
    f, _, meta, trace, _ = built(setup)
    first = meta["trace"]["first_idx"]
    assert f["burn_refresh_row"].tolist() == list(range(meta["trace"]["pit_start_idx"], first, 60))
    rows = np.concatenate([f["burn_refresh_row"], f["refresh_row"]])
    assert_bitexact(rows, trace["refreshes"].astype(np.int64), "refreshes")
    assert f["burn_refresh_sid"].dtype == np.int64
    assert f["burn_refresh_sid"].shape == (len(f["burn_refresh_row"]), f["refresh_sid"].shape[1])


# ---- append stability (notes-p5 §8.5) ----


@pytest.fixture(scope="module")
def appended(tmp_path_factory, synth_warehouse_wide):
    """{features: (short, long)} features tables of the same start and two ends, for v27_f34_pit and v27_f34."""
    root = tmp_path_factory.mktemp("qam_append")
    # Every id of the longer panel is already in the shorter one, so both r_mkt reductions see the same columns
    # (a new column changes the low bits of torch.nanmean, notes-p5 §2).
    panels = [load_prices(synth_warehouse_wide, date.fromisoformat(APPEND_START), date.fromisoformat(e), 550)
              for e in APPEND_ENDS]  # fmt: skip
    assert_bitexact(panels[0].ids, panels[1].ids, "panel ids")
    out = {}
    for fs in ("v27_f34_pit", "v27_f34"):
        out[fs] = tuple(
            qam_data(root, synth_warehouse_wide, f"{fs}_{i}", _append_section(fs, end))[0]
            for i, end in enumerate(APPEND_ENDS)
        )
    return out


def _append_section(features: str, end: str) -> dict:
    return data_section(APPEND_START, end, APPEND_UNIVERSE, features, normalizer=APPEND_NORMALIZER)


def _common(short: dict, long: dict) -> tuple[int, np.ndarray]:
    """(shared rows, columns of the short table's ids in the long table)."""
    rows = len(short["calendar"])
    assert_bitexact(long["calendar"][:rows], short["calendar"], "calendar prefix")
    assert set(short["ids"]) < set(long["ids"])  # the later end adds universe ids
    return rows, np.searchsorted(long["ids"], short["ids"])


def test_append_stable(appended):
    short, long = appended["v27_f34_pit"]
    rows, cols = _common(short, long)
    assert_bitexact(long["r_mkt"][:rows], short["r_mkt"], "r_mkt")
    assert_bitexact(long["raw"][:rows, cols], short["raw"], "raw")
    assert_bitexact(long["normalized"][:rows, cols], short["normalized"], "normalized")
    # v27_mkt7's np.nanmean runs over the universe columns; the later end's extra ids reorder the sum (notes §8.5):
    # right in value, not in bits. The z-scores have unit scale, so the absolute bound is rtol at that scale; rtol
    # alone fails on cells near 0 (both here and in the notebook's run, cells differ by up to 1.25e-5).
    np.testing.assert_allclose(long["market"][:rows], short["market"], rtol=1e-4, atol=1e-4)


def test_v27_f34_is_not_append_stable(appended):
    """B2: v27_f34's r_mkt averages every universe id, so a later end changes beta_60 on the shared past."""
    short, long = appended["v27_f34"]
    rows, cols = _common(short, long)
    beta = V27F34.NAMES.index("beta_60")
    assert not np.array_equal(long["raw"][:rows, cols, beta], short["raw"][:, :, beta], equal_nan=True)
    # v27_f34 computes no point-in-time r_mkt and has no burn-in: the table's arrays say so.
    for f in (short, long):
        assert f["r_mkt"].dtype == np.float32 and f["r_mkt"].shape == f["calendar"].shape
        assert np.isnan(f["r_mkt"]).all()


# ---- table keys ----


def test_parent_edit_rekeys_pit_tables(tmp_path, monkeypatch, synth_warehouse):
    """The features key hashes every feature-set file of the MRO up to FeatureSet: editing v27_f34.py, which
    v27_f34_pit inherits its formulas from, must rebuild the v27_f34_pit features table."""
    exp_dir = _env(monkeypatch, tmp_path, synth_warehouse)
    _write(exp_dir, "exp", data_section(APPEND_START, APPEND_ENDS[1], APPEND_UNIVERSE, "v27_f34_pit"))
    files = {Path(p).resolve().relative_to(PACKAGE_ROOT).as_posix() for p in _processor().table_inputs()["features"][1]}
    sets = {f for f in files if f.startswith("data_processing/feature_sets/")}
    assert sets == {"data_processing/feature_sets/v27_f34_pit.py", "data_processing/feature_sets/v27_f34.py"}
    base = _processor().table_keys()
    with monkeypatch.context() as mp:
        _edit_file(mp, v27_f34_mod)
        edited = _processor().table_keys()
    assert edited[0] != base[0] and edited[1] == base[1]
