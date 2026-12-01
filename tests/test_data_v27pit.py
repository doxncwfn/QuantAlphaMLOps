"""The three v27pit model experiments and their data stage, whole-table, against the "v27 fixed" notebook's nb_data
dump (oracles/nb_v27_fixed_298035e; notes-p5 §3.3 items 1-7, §4, §9.1).

`qam data v27pit_<role>` runs on the shipped experiment file with the setup's cell-2 overrides applied
(tests/qam_nb298.py::nb_experiment). Every array of the features and targets tables is compared with the notebook's
on the rows it keeps (from `cut`). Exceptions, all from the layouts (notes-p5 §4): `sigma_prev` and `risk_*` compare
from `cut + 1` (the notebook's shift has no row before `cut`); `bad_cs` counts from panel row 0, the notebook's from
`cut`, so they differ by the constant `bad_cs[cut]` and their window differences are equal; decision rows are the
notebook's plus `cut`. The per-array tests of Tasks 2-4 cover the same arrays through `data:` sections built in the
tests; this one goes through the shipped files.
"""
import json

import numpy as np
import pytest

from qam.common.config import PACKAGE_ROOT, load_experiment
from qam.model.dataloader import decision_rows
from qam.model.experiment import ModelExperiment
from tests.oracle.nb298 import NB_SETUPS, load_npz
from tests.oracle.parity import assert_bitexact
from tests.qam_nb298 import (
    NB_BURN_IN_ROWS,
    NB_YAML_PATHS,
    get_path,
    nb_experiment,
    nb_yaml_value,
    qam_data_experiment,
)
from tests.test_processor import FEATURE_ARRAYS, TARGET_ARRAYS

ROLES = ("raw_t1", "risk_t1", "risk_t5")
PIT = {role: f"v27pit_{role}" for role in ROLES}
SETUPS = ("nb_aligned", "nb_unaligned")
TARGETS = {  # experiment -> (training.target, evaluation.target), the notebook's EXPERIMENTS
    "v27pit_raw_t1": ("raw_1d", "raw_1d"),
    "v27pit_risk_t1": ("risk_1d", "raw_1d"),
    "v27pit_risk_t5": ("risk_5d", "raw_5d"),
}
# What the v27pit files change in v27's (their header comments): the notebook's data stage, nothing else.
PIT_DATA = {
    ("data", "universe", "burn_in_rows"): (0, NB_BURN_IN_ROWS),
    ("data", "features", "name"): ("v27_f34", "v27_f34_pit"),
    ("data", "normalizer", "name"): ("rankgauss", "rankgauss_mid"),
}


def _file(name: str) -> str:
    return (PACKAGE_ROOT / "model" / "experiments" / f"{name}.yaml").read_text()


@pytest.fixture(scope="module")
def built(request, tmp_path_factory):
    """built(setup) -> {experiment: (run meta, features, targets)}, notebook meta, trace.npz, cache.npz, DS.npz.

    The three experiments run in one root: the second and third reuse the first one's tables.
    """
    cache = {}

    def get(setup):
        if setup not in cache:
            out = request.getfixturevalue(setup)
            warehouse = request.getfixturevalue(NB_SETUPS[setup].warehouse)
            root = tmp_path_factory.mktemp(f"v27pit_{setup}")
            runs = {
                name: qam_data_experiment(root, warehouse, name, nb_experiment(name, NB_SETUPS[setup].overrides))
                for name in PIT.values()
            }
            meta = json.loads((out / "meta.json").read_text())
            cache[setup] = (runs, meta, *(load_npz(out / f"{n}.npz") for n in ("trace", "cache", "DS")))
        return cache[setup]

    return get


# ---- the experiment files ----


def test_files_differ_only_in_targets():
    loaded = {name: load_experiment("data", name, ModelExperiment)[1] for name in TARGETS}
    stripped = []
    for name, (train_target, eval_target) in TARGETS.items():
        r = loaded[name]
        assert (r["training"].pop("target"), r["evaluation"].pop("target")) == (train_target, eval_target)
        stripped.append(r)
    assert stripped[0] == stripped[1] == stripped[2]


@pytest.mark.parametrize("role", ROLES)
def test_files_are_v27s_with_the_notebooks_data_stage(role):
    _, pit = load_experiment("data", PIT[role], ModelExperiment)
    _, v27 = load_experiment("data", f"v27_{role}", ModelExperiment)
    for path, (old, new) in PIT_DATA.items():
        assert (get_path(v27, path), get_path(pit, path)) == (old, new), path
        get_path(pit, path[:-1])[path[-1]] = old
    assert pit == v27


@pytest.mark.parametrize("name", TARGETS)
def test_files_are_block_yaml_with_a_header(name):
    text = _file(name)
    assert "{" not in text
    header = text.split("\ndata:\n")[0].splitlines()
    assert header and all(line.startswith("#") for line in header)
    assert "oracles/nb_v27_fixed_298035e" in header[0]


@pytest.mark.parametrize("setup", SETUPS)
def test_files_carry_the_notebooks_values(request, setup):
    """Each value of a file equals the notebook's cell-2 constant (after the setup's overrides, which
    nb_experiment applies), so every value the setup does not override is the notebook's own."""
    meta = json.loads((request.getfixturevalue(setup) / "meta.json").read_text())
    c = meta["constants"]
    for name, (train_target, eval_target) in TARGETS.items():
        exp = nb_experiment(name, NB_SETUPS[setup].overrides)
        for const, paths in NB_YAML_PATHS.items():
            for path in paths:
                assert get_path(exp, path) == nb_yaml_value(const, c[const]), (name, const, path)
        role = c["EXPERIMENTS"][name.removeprefix("v27pit_")]
        assert (role["target"], role["eval_target"]) == (train_target, eval_target)
        assert exp["data"]["universe"]["burn_in_rows"] == NB_BURN_IN_ROWS
        assert c["FEATURE_NORM"] == "rankgauss" and exp["data"]["normalizer"]["name"] == "rankgauss_mid"
        # TRAIN_SUBSAMPLE >= K: the notebook never draws a randperm subset (qam's null).
        assert c["TRAIN_SUBSAMPLE"] >= c["K"] and exp["training"]["subsample_stocks"] is None
        assert exp["training"]["grad_clip"] == 1.0 and exp["training"]["shuffle"] is True  # NB:879, 888


def test_nb_experiment_overrides():
    exp = nb_experiment("v27pit_risk_t5", NB_SETUPS["nb_train3"].overrides)
    assert exp["data"]["universe"]["top_k"] == 60 and exp["training"]["subsample_stocks"] == 50
    assert exp["architecture"]["params"]["hidden"] == 16 and exp["training"]["lr"] == 0.003
    assert str(exp["splits"]["test_start"]) == "2017-09-01" and exp["splits"]["n_folds"] == 3
    with pytest.raises(KeyError, match="FEATURE_CLIP"):
        nb_experiment("v27pit_risk_t5", {"FEATURE_CLIP": 2.0})


# ---- qam data vs nb_data ----


@pytest.mark.parametrize("setup", SETUPS)
def test_same_tables_for_the_three_roles(built, setup):
    runs = built(setup)[0]
    keys = {name: (meta["data"]["features"], meta["data"]["targets"]) for name, (meta, _, _) in runs.items()}
    assert len(set(keys.values())) == 1, keys


@pytest.mark.parametrize("setup", SETUPS)
def test_features_table_vs_notebook(built, setup):
    runs, meta, trace, nb_cache, ds = built(setup)
    _, f, _ = runs["v27pit_raw_t1"]
    cut, first = meta["trace"]["cut"], meta["trace"]["first_idx"]
    assert sorted(f) == sorted(FEATURE_ARRAYS)

    assert_bitexact(f["calendar"], trace["calendar"].astype("datetime64[D]"), "calendar (uncut)")
    assert_bitexact(f["calendar"][cut:], ds["calendar"], "calendar[cut:]")
    assert_bitexact(f["ids"], ds["active_ids"], "ids")
    assert_bitexact(f["r_mkt"], trace["r_mkt_pit_1d"].reshape(-1), "r_mkt")
    assert_bitexact(f["raw"][cut:], nb_cache["X_dense"], "raw[cut:] (X_dense)")
    assert_bitexact(f["normalized"][cut:], ds["Xn_g"], "normalized[cut:] (Xn_g)")
    assert_bitexact(f["market"][cut:], ds["M_g"], "market[cut:] (M_g)")

    # Slots and membership: the notebook's, from cut; none before. Membership is setup_dataset's mem (NB:649-653).
    assert_bitexact(f["slots"][cut:], ds["slots"], "slots[cut:]")
    assert (f["slots"][:first] == -1).all()
    nb_mem = np.zeros(ds["slots"].shape[:1] + ds["active_ids"].shape, dtype=bool)
    rows = np.repeat(np.arange(len(ds["slots"])), ds["slots"].shape[1])
    cols = ds["slots"].reshape(-1)
    nb_mem[rows[cols >= 0], cols[cols >= 0]] = True
    assert_bitexact(f["membership"][cut:], nb_mem, "membership[cut:]")
    assert not f["membership"][:cut].any()

    # Refreshes: burn-in then main, as the notebook's refresh grid and u_rows.
    assert_bitexact(np.concatenate([f["burn_refresh_row"], f["refresh_row"]]), trace["refreshes"], "refreshes")
    assert len(f["burn_refresh_row"]) and (f["burn_refresh_row"] < first).all()
    assert f["burn_refresh_row"][0] == meta["trace"]["pit_start_idx"]
    assert_bitexact(f["slots"][f["refresh_row"]], ds["slots"][f["refresh_row"] - cut], "slots at refreshes")

    # bad_cs: [D_panel + 1, N] from panel row 0; offset by bad_cs[cut]; window differences equal.
    nb_bad, lookback = ds["bad_cs_g"], 60
    assert_bitexact(nb_bad, nb_cache["bad_cs"], "DS.bad_cs_g vs cache bad_cs")
    assert f["bad_cs"].shape == (len(f["calendar"]) + 1, len(f["ids"]))
    assert_bitexact(f["bad_cs"][cut:] - f["bad_cs"][cut], nb_bad, "bad_cs offset")
    windows = f["bad_cs"][cut + lookback :] - f["bad_cs"][cut:-lookback]
    assert_bitexact(windows, nb_bad[lookback:] - nb_bad[:-lookback], "bad_cs windows")


@pytest.mark.parametrize("setup", SETUPS)
def test_targets_table_vs_notebook(built, setup):
    runs, meta, _, nb_cache, ds = built(setup)
    _, f, t = runs["v27pit_raw_t1"]
    cut = meta["trace"]["cut"]
    assert sorted(t) == sorted(TARGET_ARRAYS)
    assert_bitexact(t["calendar"], f["calendar"], "targets calendar")
    assert_bitexact(t["ids"], f["ids"], "targets ids")
    assert_bitexact(t["raw_1d"][cut:], nb_cache["Y_dense"], "raw_1d[cut:] (Y_dense)")
    for name in ("raw_1d", "raw_5d"):
        assert_bitexact(t[name][cut:], ds[f"Y_map__{name}"], f"{name}[cut:]")
    # The notebook's first cut row has no previous row (NaN sigma_prev); qam's panel has one (notes-p5 §3.3 item 7).
    for name in ("risk_1d", "risk_5d"):
        assert_bitexact(t[name][cut + 1 :], ds[f"Y_map__{name}"][1:], f"{name}[cut+1:]")
    assert_bitexact(t["sigma_prev"][cut + 1 :], ds["sigma_prev"][1:], "sigma_prev[cut+1:]")
    assert np.isnan(ds["sigma_prev"][0]).all() and not np.isnan(t["sigma_prev"][cut]).all()


@pytest.mark.parametrize("setup", SETUPS)
def test_decision_rows_vs_notebook(built, setup):
    runs, meta, _, nb_cache, ds = built(setup)
    cut = meta["trace"]["cut"]
    assert_bitexact(ds["decision_indices"], nb_cache["decision_indices"], "DS vs cache decision_indices")
    for name, (_, f, _) in runs.items():
        lookback = nb_experiment(name, NB_SETUPS[setup].overrides)["inputs"]["lookback"]
        rows = decision_rows(f["slots"], lookback)
        assert_bitexact(rows, ds["decision_indices"].astype(np.int64) + cut, f"decision rows [{name}]")
        # Decision rows are past cut: the rows where the targets differ by layout (cut) never reach the model.
        assert rows[0] > cut
