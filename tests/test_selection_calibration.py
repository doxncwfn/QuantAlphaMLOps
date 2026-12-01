"""Selection (ic_plus_tail, val_ic) and calibration (cs_zscore, identity): bit-exact against v27 on crafted blocks.

The selection oracle is v27's own evaluate_fold_metrics, fed the crafted block in chunks of `batch_dates` (driver
`sel_*` case); qam's selectors get the pooled block, as the trainer passes it (notes-p2 §5, §6).
"""
import numpy as np
import pytest
import torch

from qam.model.calibration.base import Calibrator
from qam.model.calibration.cs_zscore import CsZscore
from qam.model.calibration.identity import Identity
from qam.model.metrics import MIN_CROSS_SECTION, daily_rank_ic, daily_tail_ic
from qam.model.selection.base import Selector
from qam.model.selection.ic_plus_tail import IcPlusTail
from qam.model.selection.val_ic import ValIc
from tests.oracle.parity import PARITY_THREADS, assert_bitexact, run_units

K = 120
OUTPUTS = ("val_ic", "val_tail_ic", "score")


def _block(days: int, rng: np.random.Generator, sizes: tuple[int, ...]) -> dict:
    """A validation block whose day d has sizes[d % len(sizes)] valid names; every third day has coarse, tied values."""
    scores = rng.standard_normal((days, K)).astype(np.float32)
    y = rng.standard_normal((days, K)).astype(np.float32)
    tied = np.arange(days) % 3 == 2
    scores[tied] = rng.integers(-3, 4, (int(tied.sum()), K)).astype(np.float32) * np.float32(0.25)
    y[tied] = rng.integers(-3, 4, (int(tied.sum()), K)).astype(np.float32) * np.float32(0.25)
    valid = np.zeros((days, K), dtype=bool)
    for d in range(days):
        valid[d, rng.choice(K, sizes[d % len(sizes)], replace=False)] = True
    return {"sel_scores": scores, "sel_y": y, "sel_valid": valid}


def _cases() -> dict:
    rng = np.random.default_rng(23)
    # Full days (tail-IC days at q 0.05), 60 names (tail days), 30 (rank IC only: < 6 tail names), exactly 20,
    # 19 (dropped), 0 (all masked). 37 days: chunks of 16, 16 and 5.
    mixed = _block(37, rng, (K, 60, 30, MIN_CROSS_SECTION, MIN_CROSS_SECTION - 1, 0))
    cases = {
        "sel16": {**mixed, "sel_batch_dates": 16},
        "sel1": {**mixed, "sel_batch_dates": 1},
        "sel37": {**mixed, "sel_batch_dates": 37},
        "selargs": {**mixed, "sel_batch_dates": 16, "sel_tail_q": 0.2, "sel_lambda": 0.3},
        # Rank-IC days but no tail-IC day: the tail term alone takes the -1.0 sentinel.
        "selnotail": {**_block(20, rng, (30, 40, MIN_CROSS_SECTION)), "sel_batch_dates": 16},
        # No qualifying day at all (notes-p2 T4): -1.0 + 0.5 * -1.0.
        "selnone": {**_block(20, rng, (MIN_CROSS_SECTION - 1, 5, 0)), "sel_batch_dates": 16},
    }
    zs_scores = (rng.standard_normal((6, K)) * 3 + 1).astype(np.float32)
    zs_mask = rng.random((6, K)) < 0.8
    zs_mask[1] = False  # empty row: n clamps to 1, output all zeros
    zs_mask[2] = False
    zs_mask[2, 7] = True  # one name: sd is sqrt(eps)
    zs_mask[3] = True
    zs_scores[4] = np.float32(0.5)  # constant row
    cases["zs"] = {"zs_scores": zs_scores, "zs_mask": zs_mask}
    return cases


@pytest.fixture(scope="module")
def cases():
    return _cases()


@pytest.fixture(scope="module")
def oracle(cases, tmp_path_factory):
    return run_units(cases, workdir=tmp_path_factory.mktemp("units_selection"), threads=PARITY_THREADS)


@pytest.fixture(autouse=True)
def _pinned_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(PARITY_THREADS)
    yield
    torch.set_num_threads(before)


def _t(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(a)


def _selector(case: dict) -> IcPlusTail:
    return IcPlusTail(tail_q=float(case.get("sel_tail_q", 0.05)), lam=float(case.get("sel_lambda", 0.5)))


def _select(selector: Selector, case: dict) -> dict:
    return dict(selector(_t(case["sel_scores"]), _t(case["sel_y"]), _t(case["sel_valid"])))


def _assert_same(got: dict, want: dict, case: str) -> None:
    for name in OUTPUTS:
        assert isinstance(got[name], float), f"{case}.{name}: {type(got[name])}"
        assert_bitexact(np.array(got[name], dtype=np.float64), want[name], f"{case}.{name}")


def test_selection_families_load_by_name():
    assert isinstance(Selector.load("ic_plus_tail", {"tail_q": 0.05, "lam": 0.5}), IcPlusTail)
    assert isinstance(Selector.load("val_ic", {}), ValIc)
    assert isinstance(Calibrator.load("cs_zscore", {}), CsZscore)
    assert isinstance(Calibrator.load("identity", {}), Identity)


@pytest.mark.parametrize("case", ["sel16", "selargs", "selnotail", "selnone"])
def test_ic_plus_tail_vs_oracle_on_crafted_block(cases, oracle, case):
    a = cases[case]
    got = _select(_selector(a), a)
    assert set(got) == set(OUTPUTS)
    _assert_same(got, oracle[case], case)
    if case == "selnotail":
        assert got["val_tail_ic"] == -1.0 and got["val_ic"] != -1.0


@pytest.mark.parametrize("case", ["sel16", "selnotail", "selnone"])
def test_val_ic_vs_oracle(cases, oracle, case):
    got = _select(ValIc(), cases[case])
    assert set(got) == {"score", "val_ic"}
    assert_bitexact(np.array(got["val_ic"], dtype=np.float64), oracle[case]["val_ic"], f"{case}.val_ic")
    assert got["score"] == got["val_ic"]


def test_sentinel_when_no_day(cases, oracle):
    a = cases["selnone"]
    got = _select(IcPlusTail(tail_q=0.05, lam=0.5), a)
    assert got == {"score": -1.5, "val_ic": -1.0, "val_tail_ic": -1.0}
    assert float(oracle["selnone"]["score"]) == -1.5
    assert _select(ValIc(), a) == {"score": -1.0, "val_ic": -1.0}
    # An empty validation block (no batch at all) is the same as no qualifying day in v27.
    empty = {k: v[:0] for k, v in a.items() if k != "sel_batch_dates"}
    assert _select(IcPlusTail(tail_q=0.05, lam=0.5), empty)["score"] == -1.5


def test_pooled_equals_per_batch(cases, oracle):
    """notes-p2 §6: per-day metrics are the same on the pooled block as per batch, so the trainer may pool."""
    a = cases["sel16"]
    pooled = _select(_selector(a), a)
    # v27 chunks validation by batch_dates; any chunking gives the same composite.
    for case in ("sel1", "sel16", "sel37"):
        _assert_same(pooled, oracle[case], case)
    s, y, v = _t(a["sel_scores"]), _t(a["sel_y"]), _t(a["sel_valid"])
    for bd in (1, 5, 16):
        per_ic = torch.cat([daily_rank_ic(s[i : i + bd], y[i : i + bd], v[i : i + bd]) for i in range(0, len(s), bd)])
        per_tic = torch.cat(
            [daily_tail_ic(s[i : i + bd], y[i : i + bd], v[i : i + bd], q=0.05) for i in range(0, len(s), bd)]
        )
        assert_bitexact(per_ic.numpy(), daily_rank_ic(s, y, v).numpy(), f"rank_ic bd={bd}")
        assert_bitexact(per_tic.numpy(), daily_tail_ic(s, y, v, q=0.05).numpy(), f"tail_ic bd={bd}")
    per_z = torch.cat([CsZscore()(s[i : i + 5], v[i : i + 5]) for i in range(0, len(s), 5)])
    assert_bitexact(per_z.numpy(), CsZscore()(s, v).numpy(), "zscore per batch")


def test_cs_zscore_vs_oracle(cases, oracle):
    a = cases["zs"]
    got = CsZscore()(_t(a["zs_scores"]), _t(a["zs_mask"]))
    assert_bitexact(got.numpy(), oracle["zs"]["zscore"], "zs.zscore")
    assert (got[1] == 0).all()  # empty row
    assert (got[~_t(a["zs_mask"])] == 0).all()


def test_identity(cases):
    s, m = _t(cases["zs"]["zs_scores"]), _t(cases["zs"]["zs_mask"])
    got = Identity()(s, m)
    assert got is s
    assert Identity().fit(s, s, m) is None
