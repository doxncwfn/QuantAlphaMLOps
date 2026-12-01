"""model.metrics: bit-exact against v27's masked_rank/masked_corr and daily metrics on crafted inputs (`units`)."""
import numpy as np
import pytest
import torch

from qam.model.metrics import (
    MIN_CROSS_SECTION,
    TAIL_MIN_NAMES,
    daily_rank_ic,
    daily_tail_ic,
    daily_top_bot_hit,
    masked_corr,
    masked_rank,
    tail_qualifying_days,
)
from tests.oracle.parity import PARITY_THREADS, assert_bitexact, run_units

TAIL_SIZES = (40, 50, 200)  # at q = 0.05: 40 names leave < 6 in the tails (no day), 50 give one day


def _valid(b: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Mixed cross-sections: full, scattered holes, below MIN_CROSS_SECTION, exactly at it, and all masked."""
    valid = np.ones((b, k), dtype=bool)
    valid[1] = rng.random(k) < 0.7
    valid[2, : k - 5] = False  # 5 names: below min_stocks
    valid[3] = False
    valid[3, rng.choice(k, MIN_CROSS_SECTION, replace=False)] = True  # exactly min_stocks
    valid[4] = False  # all masked
    return valid


def _tied(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Coarse values, so most names share their value with others: the tie order comes from the unstable argsort."""
    return rng.integers(-3, 4, shape).astype(np.float32) * np.float32(0.25)


def _cases() -> dict:
    rng = np.random.default_rng(11)
    cases = {}
    for k in (30, 300):  # 300: argsort's tie order on a longer row
        valid = _valid(6, k, rng)
        cases[f"rank{k}"] = {
            "ls_scores": rng.standard_normal((6, k)).astype(np.float32),
            "ls_y": rng.standard_normal((6, k)).astype(np.float32),
            "ls_valid": valid,
            "ls_w": np.ones(6, dtype=np.float32),
        }
        cases[f"ties{k}"] = {
            "ls_scores": _tied((6, k), rng),
            "ls_y": _tied((6, k), rng),
            "ls_valid": valid,
            "ls_w": np.ones(6, dtype=np.float32),
        }
    # Daily metrics on v27's defaults (no mt_q / mt_hit_q / mt_min_stocks), plain and tied.
    valid = _valid(6, 120, rng)
    cases["mt"] = {
        "mt_scores": rng.standard_normal((6, 120)).astype(np.float32),
        "mt_y": rng.standard_normal((6, 120)).astype(np.float32),
        "mt_valid": valid,
    }
    cases["mtties"] = {"mt_scores": _tied((6, 120), rng), "mt_y": _tied((6, 120), rng), "mt_valid": valid}
    # Explicit arguments: a wider tail and hit q, and a lower min_stocks that admits the 5-name day.
    cases["mtargs"] = {**cases["mt"], "mt_q": 0.2, "mt_hit_q": 0.25, "mt_min_stocks": 5}
    # Hit q 0.01: a 30-name day has empty predicted tails and drops out; 60 and 100 names keep one name per tail.
    hit_valid = np.ones((3, 100), dtype=bool)
    hit_valid[1, 30:] = False
    hit_valid[2, 60:] = False
    cases["mthitempty"] = {
        "mt_scores": rng.standard_normal((3, 100)).astype(np.float32),
        "mt_y": rng.standard_normal((3, 100)).astype(np.float32),
        "mt_valid": hit_valid,
        "mt_hit_q": 0.01,
    }
    for n in TAIL_SIZES:
        cases[f"tail{n}"] = {
            "mt_scores": rng.standard_normal((1, n)).astype(np.float32),
            "mt_y": rng.standard_normal((1, n)).astype(np.float32),
            "mt_valid": np.ones((1, n), dtype=bool),
            "mt_q": 0.05,
        }
    return cases


@pytest.fixture(scope="module")
def cases():
    return _cases()


@pytest.fixture(scope="module")
def oracle(cases, tmp_path_factory):
    return run_units(cases, workdir=tmp_path_factory.mktemp("units_metrics"), threads=PARITY_THREADS)


@pytest.fixture(autouse=True)
def _pinned_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(PARITY_THREADS)
    yield
    torch.set_num_threads(before)


def _t(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(a)


def _metric_kw(case: dict, key: str, name: str) -> dict:
    return {name: float(case[key])} if key in case else {}


def _min_kw(case: dict) -> dict:
    return {"min_stocks": int(case["mt_min_stocks"])} if "mt_min_stocks" in case else {}


def test_constants():
    assert MIN_CROSS_SECTION == 20
    assert TAIL_MIN_NAMES == 6


@pytest.mark.parametrize("case", ["rank30", "rank300", "ties30", "ties300"])
def test_masked_rank_vs_oracle(cases, oracle, case):
    a, want = cases[case], oracle[case]
    valid = _t(a["ls_valid"])
    for arg, out in (("ls_scores", "masked_rank_scores"), ("ls_y", "masked_rank_y")):
        assert_bitexact(masked_rank(_t(a[arg]), valid).numpy(), want[out], f"{case}.{out}")
    # The all-masked row (4) gets ranks shifted fully below zero, as v27.
    assert (masked_rank(_t(a["ls_scores"]), valid)[4] < 0).all()


@pytest.mark.parametrize("case", ["rank30", "rank300", "ties30", "ties300"])
def test_masked_corr_vs_oracle(cases, oracle, case):
    a = cases[case]
    got = masked_corr(_t(a["ls_scores"]), _t(a["ls_y"]), _t(a["ls_valid"]))
    assert_bitexact(got.numpy(), oracle[case]["masked_corr"], f"{case}.masked_corr")


@pytest.mark.parametrize("case", ["mt", "mtties", "mtargs", "mthitempty"])
def test_daily_rank_ic_vs_oracle(cases, oracle, case):
    a = cases[case]
    got = daily_rank_ic(_t(a["mt_scores"]), _t(a["mt_y"]), _t(a["mt_valid"]), **_min_kw(a))
    assert_bitexact(got.numpy(), oracle[case]["rank_ic"], f"{case}.rank_ic")


def test_daily_rank_ic_drops_small_days(cases):
    a = cases["mt"]
    got = daily_rank_ic(_t(a["mt_scores"]), _t(a["mt_y"]), _t(a["mt_valid"]))
    assert got.shape == (4,)  # days 2 (5 names) and 4 (none) are below MIN_CROSS_SECTION


@pytest.mark.parametrize("case", ["mt", "mtties", "mtargs"] + [f"tail{n}" for n in TAIL_SIZES])
def test_daily_tail_ic_vs_oracle(cases, oracle, case):
    a = cases[case]
    got = daily_tail_ic(
        _t(a["mt_scores"]), _t(a["mt_y"]), _t(a["mt_valid"]), **_metric_kw(a, "mt_q", "q"), **_min_kw(a)
    )
    assert_bitexact(got.numpy(), oracle[case]["tail_ic"], f"{case}.tail_ic")
    if case.startswith("tail"):
        n = int(case[4:])
        assert got.shape == ((0,) if n == 40 else (1,))


@pytest.mark.parametrize("case", ["mt", "mtties", "mtargs", "mthitempty"])
def test_top_bot_hit_vs_oracle(cases, oracle, case):
    a = cases[case]
    top, bot = daily_top_bot_hit(
        _t(a["mt_scores"]), _t(a["mt_y"]), _t(a["mt_valid"]), **_metric_kw(a, "mt_hit_q", "q"), **_min_kw(a)
    )
    assert_bitexact(top.numpy(), oracle[case]["top_hit"], f"{case}.top_hit")
    assert_bitexact(bot.numpy(), oracle[case]["bot_hit"], f"{case}.bot_hit")
    if case == "mthitempty":
        assert top.shape == bot.shape == (2,)  # the 30-name day drops out


@pytest.mark.parametrize("case", ["mt", "mtties", "mtargs"] + [f"tail{n}" for n in TAIL_SIZES])
def test_tail_qualifying_days(cases, oracle, case):
    # The days daily_tail_ic keeps, as a mask over all days: as many as v27 returns, and the expected ones.
    a = cases[case]
    kw = {**_metric_kw(a, "mt_q", "q"), **_min_kw(a)}
    days = tail_qualifying_days(_t(a["mt_scores"]), _t(a["mt_valid"]), **kw)
    assert days.dtype == torch.bool and days.shape == (a["mt_scores"].shape[0],)
    assert int(days.sum()) == len(oracle[case]["tail_ic"])
    if case == "mt":
        # Days 2 (5 names) and 4 (none) fail min_stocks; day 3 (exactly 20 names) has 2 tail names at q = 0.05.
        assert days.tolist() == [True, True, False, False, False, True]
    if case.startswith("tail"):
        assert days.tolist() == [int(case[4:]) != 40]


def test_mean_or_sentinel_lives_in_metrics():
    # Shared by both selectors: one home in qam.model.metrics, never imported from a sibling variant.
    import inspect

    from qam.model import metrics
    from qam.model.selection import ic_plus_tail, val_ic

    assert metrics.NO_DAY == -1.0
    assert metrics.mean_or_sentinel(torch.empty(0)) == -1.0
    assert metrics.mean_or_sentinel(torch.tensor([0.25, 0.75])) == 0.5
    for module in (ic_plus_tail, val_ic):
        assert module.mean_or_sentinel is metrics.mean_or_sentinel
        assert "def mean_or_sentinel" not in inspect.getsource(module)
        assert "selection.ic_plus_tail import" not in inspect.getsource(module)
