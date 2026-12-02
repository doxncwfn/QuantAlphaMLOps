"""Normalizers: rankgauss and robust bit-exact against v27's cs_normalize; rankgauss_mid bit-exact against the
"v27 fixed" notebook's cs_normalize in rankgauss mode (oracles/nb_v27_fixed_298035e, NB:592-619).

The trace tests normalize qam's full panel and compare rows [cut:] with the oracle's Xn, which v27
normalizes from the cut arrays: each date is normalized on its own, so the panel start does not matter.
"""
import json

import numpy as np
import pytest

from qam.data_processing.feature_sets.v27_f34 import V27F34
from qam.data_processing.transforms import NORMALIZERS, rankgauss, rankgauss_mid, robust
from tests.oracle.nb298 import NB_SETUPS, load_npz, run_nb_units
from tests.oracle.parity import TRACE_CONFIGS, assert_bitexact, run_units
from tests.qam_chain import build_chain
from tests.qam_nb298 import nb_data_section, qam_data

# Features whose cross-sections tie on synth (notes §5): their z hinges on v27's unstable sort order.
TIE_FEATURES = ("mom_5", "dist_high_20", "dist_low_20", "close_open")
# r_mkt averages the active columns, so these two change value (not just tie order) with the id set (B2).
R_MKT_FEATURES = ("beta_60", "idio_vol_20")


@pytest.fixture(scope="module")
def chain(request):
    cache = {}

    def get(config_id):
        if config_id not in cache:
            cache[config_id] = build_chain(request.getfixturevalue(TRACE_CONFIGS[config_id].warehouse), config_id)
        return cache[config_id]

    return get


def _oracle(trace, name):
    return np.load(trace / f"{name}.npy")


def _cut(trace) -> int:
    return int(_oracle(trace, "cut"))


def _normalized(chain, oracle_trace, config_id, fn):
    c, trace = chain(config_id), oracle_trace(config_id)
    return fn(c.raw.values, c.universe.membership)[_cut(trace):], trace


def test_registry():
    assert NORMALIZERS == {"rankgauss": rankgauss, "robust": robust, "rankgauss_mid": rankgauss_mid}


@pytest.mark.parametrize("config_id", ["default", "wide"])
def test_rankgauss_vs_oracle(chain, oracle_trace, config_id):
    xn, trace = _normalized(chain, oracle_trace, config_id, rankgauss)
    assert xn.dtype == np.float16
    assert_bitexact(xn, _oracle(trace, "Xn"), f"Xn[{config_id}]")


def test_wide_has_large_tied_rows(chain):
    """The wide config is there for v27's unstable tie order, which shows only on rows of 100+ ids."""
    c = chain("wide")
    assert len(c.universe.ids) >= 100
    x = c.raw.values[c.first_idx:, :, V27F34.NAMES.index("dist_high_20")]
    mem = c.universe.membership[c.first_idx:]
    assert any((x[d][mem[d]] == 0).sum() >= 2 for d in range(len(x)))


def test_robust_vs_oracle(chain, oracle_trace):
    xn, trace = _normalized(chain, oracle_trace, "robust", robust)
    assert xn.dtype == np.float16
    assert_bitexact(xn, _oracle(trace, "Xn"), "Xn[robust]")


def test_later_end_changes_past_ties(chain, oracle_trace):
    """B3: a later test_end adds ids that join after the earlier end. On the shared past rows they are
    non-members, yet they sit in the sorted row as +-1e30 sentinels and move v27's unstable tie order,
    so a later end changes past normalized values. qam reproduces the oracle at both ends."""
    early, late = chain("earlier_end"), chain("default")
    xn_e, trace_e = _normalized(chain, oracle_trace, "earlier_end", rankgauss)
    xn_l, trace_l = _normalized(chain, oracle_trace, "default", rankgauss)
    assert_bitexact(xn_e, _oracle(trace_e, "Xn"), "Xn[earlier_end]")
    assert_bitexact(xn_l, _oracle(trace_l, "Xn"), "Xn[default]")

    assert set(early.universe.ids) < set(late.universe.ids)
    cols = np.searchsorted(late.universe.ids, early.universe.ids)
    assert _cut(trace_e) == _cut(trace_l)  # same start, so row r is the same date in both
    rows = len(xn_e)
    assert np.array_equal(late.universe.membership[:, cols][: early.last_idx + 1],
                          early.universe.membership[: early.last_idx + 1])
    past_e, past_l = xn_e, xn_l[:rows, cols]
    changed = {
        name for i, name in enumerate(V27F34.NAMES) if not np.array_equal(past_e[:, :, i], past_l[:, :, i])
    }
    assert changed & set(TIE_FEATURES), changed
    # Apart from the r_mkt features, a changed cell is always a tied value: only the tie order moved.
    x = early.raw.values[_cut(trace_e):]
    mem = early.universe.membership[_cut(trace_e):]
    for name in changed - set(R_MKT_FEATURES):
        i = V27F34.NAMES.index(name)
        for d, j in np.argwhere(past_e[:, :, i] != past_l[:, :, i]):
            row = x[d, :, i][mem[d] & np.isfinite(x[d, :, i])]
            assert (row == x[d, j, i]).sum() >= 2, (name, d, j)


# ---- crafted tie rows (driver stage `units`) ----

UNIT_NS = (10, 100, 1000, 3000)
D_UNITS = 140  # rows 128..139 form a second chunk of 128 with no member: v27's `use` fallback path
F_UNITS = 4


def _crafted(n: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(n)
    X = rng.normal(size=(D_UNITS, n, F_UNITS)).astype(np.float32)
    X[:, :, 0] = rng.integers(0, 5, (D_UNITS, n))  # heavy ties: five values only
    zeros = rng.random((D_UNITS, n)) < 0.3
    X[:, :, 1][zeros] = 0.0  # a block of zeros, as dist_high_20 = 0 on a new high
    X[:, :, 2] = np.round(X[:, :, 2], 1)  # light ties
    X[rng.random(X.shape) < 0.05] = np.nan
    X[5, 0, 3], X[6, 1, 3] = np.inf, -np.inf
    mem = rng.random((D_UNITS, n)) < 0.7  # partial membership
    mem[0] = False  # n_members = 0
    mem[1] = False
    mem[1, n // 2] = True  # n_members = 1
    mem[2] = False
    mem[2, [0, n - 1]] = True  # n_members = 2 (an even count: robust's lower median)
    mem[3] = False
    mem[3, [1, 2]] = True
    X[3, 1, :] = np.nan  # two members, one of them missing: one valid cell
    mem[128:] = False  # a chunk with no member
    return {"X": X, "mem": mem}


@pytest.fixture(scope="module")
def units(tmp_path_factory):
    cases = {f"n{n}": _crafted(n) for n in UNIT_NS}
    return cases, run_units(cases, workdir=tmp_path_factory.mktemp("normalizer_units"))


@pytest.mark.parametrize("n", UNIT_NS)
def test_rankgauss_ties_units(units, n):
    cases, out = units
    a = cases[f"n{n}"]
    z = rankgauss(a["X"], a["mem"])
    assert_bitexact(z, out[f"n{n}"]["rankgauss"], f"rankgauss[n={n}]")
    assert not z[0].any() and not z[128:].any()  # no valid cell → 0
    assert np.all(z[1][a["mem"][1]] == 0)  # one member: u clamps to 0.5 → z = 0


@pytest.mark.parametrize("n", UNIT_NS)
def test_robust_units(units, n):
    cases, out = units
    a = cases[f"n{n}"]
    assert_bitexact(robust(a["X"], a["mem"]), out[f"n{n}"]["robust"], f"robust[n={n}]")


# ---- rankgauss_mid: the "v27 fixed" notebook's cs_normalize, rankgauss mode (notes-p5 §3.1-3.3) ----

# sqrt(2) erfinv(-0.5) in f16: u = 0.25 when n_ref is clamped to 2 (an empty or one-member cross-section, D2).
D2_Z = np.float16(-0.67431640625)
NB_SETUP_IDS = ("nb_aligned", "nb_unaligned")


@pytest.fixture(scope="module")
def nb_mid(request, tmp_path_factory):
    """nb_mid(setup) -> (features table of `qam data` with v27_f34_pit + rankgauss_mid, notebook meta, DS.npz)."""
    cache = {}

    def get(setup):
        if setup not in cache:
            out = request.getfixturevalue(setup)
            warehouse = request.getfixturevalue(NB_SETUPS[setup].warehouse)
            meta = json.loads((out / "meta.json").read_text())
            section = nb_data_section(meta, normalizer="rankgauss_mid")
            features, _ = qam_data(tmp_path_factory.mktemp(f"mid_{setup}"), warehouse, setup, section)
            cache[setup] = (features, meta, load_npz(out / "DS.npz"))
        return cache[setup]

    return get


@pytest.mark.parametrize("setup", NB_SETUP_IDS)
def test_rankgauss_mid_vs_notebook(nb_mid, setup):
    f, meta, ds = nb_mid(setup)
    cut, first = meta["trace"]["cut"], meta["trace"]["first_idx"]
    assert f["normalized"].dtype == np.float16
    assert_bitexact(f["normalized"][cut:], ds["Xn_g"], f"normalized[cut:] (DS.Xn_g) [{setup}]")
    # D2: rows cut..first_idx-1 have no member, so every finite raw cell maps to -0.674 and a NaN one to 0.
    raw, z = f["raw"][cut:first], f["normalized"][cut:first]
    assert not f["membership"][cut:first].any()
    assert np.isfinite(raw).any()
    assert np.all(z[np.isfinite(raw)] == D2_Z) and np.all(z[np.isnan(raw)] == 0)
    # v27's rankgauss on the same raw is a different normalizer (argsort ranks, n_ref >= 1, non-members zeroed).
    # Writable copies: the table arrays are read-only, which torch.from_numpy warns about.
    v27 = rankgauss(np.array(f["raw"]), np.array(f["membership"]))[cut:]
    assert (v27 != f["normalized"][cut:]).mean() > 0.5


def _mid_edges() -> dict[str, np.ndarray]:
    """Rows of 8 ids, 1 feature; NaN maps to 0 everywhere (the notebook zeroes z only where x is NaN)."""
    nan = np.nan
    X = np.array(
        [
            [1.0, 2.0, nan, 2.0, -3.0, 0.5, 7.0, 0.0],  # 0: no member (D2)
            [1.0, 2.0, 3.0, 2.0, nan, 2.0, 9.0, -1.0],  # 1: a lone member at col 1 (= 2.0)
            [1.0, 1.0, 2.0, 3.0, 3.0, 3.0, -5.0, 9.0],  # 2: ties among members 0-5; non-members below / above
            [4.0, nan, 4.0, 5.0, 1.0, 4.0, 4.0, 6.0],  # 3: members 0-3, one NaN; non-members tie with members
        ],
        dtype=np.float32,
    )[:, :, None]
    mem = np.zeros((4, 8), dtype=bool)
    mem[1, 1] = True
    mem[2, :6] = True
    mem[3, :4] = True
    return {"X": X, "mem": mem}


@pytest.fixture(scope="module")
def mid_units(tmp_path_factory):
    cases = {"edges": _mid_edges(), **{f"n{n}": _crafted(n) for n in UNIT_NS}}
    nb_cases = {k: {"fn": "cs_normalize", "kwargs": {"mode": "rankgauss"}, "arrays": v} for k, v in cases.items()}
    return cases, run_nb_units(nb_cases, workdir=tmp_path_factory.mktemp("rankgauss_mid_units"))


def test_rankgauss_mid_edge_units(mid_units):
    cases, out = mid_units
    a = cases["edges"]
    z = rankgauss_mid(a["X"], a["mem"])
    assert z.dtype == np.float16
    assert_bitexact(z, out["edges"]["out"], "rankgauss_mid[edges]")
    z = z[:, :, 0]
    # Empty row: n_ref = 2, every finite cell sits at rank 0 of an all-+inf reference -> u = 0.25.
    assert np.all(z[0, [0, 1, 3, 4, 5, 6, 7]] == D2_Z) and z[0, 2] == 0
    # Lone member: itself, an equal and a lower non-member -> -0.674; higher non-members -> u = 0.5 -> 0.
    assert z[1, 1] == D2_Z and z[1, 3] == D2_Z and z[1, 5] == D2_Z and z[1, 0] == D2_Z and z[1, 7] == D2_Z
    assert z[1, 2] == 0 and z[1, 6] == 0 and z[1, 4] == 0
    # Ties get one midrank value; non-members below / above clamp to the extreme ranks, and are not zeroed.
    assert z[2, 0] == z[2, 1] and z[2, 3] == z[2, 4] == z[2, 5]
    assert z[2, 0] < z[2, 2] < z[2, 3]
    assert z[2, 6] < z[2, 0] < 0 < z[2, 3] < z[2, 7]
    # NaN member left out of n_ref (3 members); a non-member equal to the members' tie takes the same midrank.
    assert z[3, 1] == 0 and z[3, 0] == z[3, 2] == z[3, 5] == z[3, 6]
    assert z[3, 4] < z[3, 0] < 0 < z[3, 3] <= z[3, 7]


@pytest.mark.parametrize("n", UNIT_NS)
def test_rankgauss_mid_crafted_units(mid_units, n):
    """v27's crafted tie rows (empty, one- and two-member rows, +-inf, a member-less second chunk) on the notebook."""
    cases, out = mid_units
    a = cases[f"n{n}"]
    z = rankgauss_mid(a["X"], a["mem"])
    assert_bitexact(z, out[f"n{n}"]["out"], f"rankgauss_mid[n={n}]")
    finite = np.isfinite(a["X"][128:])
    assert np.all(z[128:][finite] == D2_Z)  # the member-less chunk is all D2, not v27's zeros
