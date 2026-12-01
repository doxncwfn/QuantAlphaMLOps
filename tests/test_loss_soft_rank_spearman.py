"""losses.soft_rank_spearman: loss, d loss / d scores and soft_rank bit-exact against v27 on crafted inputs (`units`)."""
import numpy as np
import pytest
import torch

from qam.model.losses.base import Loss
from qam.model.losses.soft_rank_spearman import SoftRankSpearman, soft_rank
from qam.model.metrics import MIN_CROSS_SECTION
from tests.oracle.parity import PARITY_THREADS, assert_bitexact, run_units

V27_TAU = 0.1  # v27's soft_rank / compute_spearman_loss default, for the cases that leave `ls_tau` out


def _valid(b: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Full, scattered holes, below MIN_CROSS_SECTION, exactly at it, all masked, then full rows."""
    valid = np.ones((b, k), dtype=bool)
    valid[1] = rng.random(k) < 0.8
    valid[2, : k - 5] = False  # 5 names: no weight
    valid[3] = False
    valid[3, rng.choice(k, MIN_CROSS_SECTION, replace=False)] = True  # exactly min_stocks: counts
    valid[4] = False  # all masked
    return valid


def _tied(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    return rng.integers(-3, 4, shape).astype(np.float32) * np.float32(0.25)


def _cases() -> dict:
    rng = np.random.default_rng(23)
    cases = {}
    for k in (30, 300):  # 300: a [B,300,300] soft rank and a longer argsort row for the target ranks
        valid = _valid(6, k, rng)
        w = np.array([1.0, 0.5, 0.25, 0.75, 1.0, 0.1], dtype=np.float32)
        cases[f"ls{k}"] = {
            "ls_scores": rng.standard_normal((6, k)).astype(np.float32),
            "ls_y": rng.standard_normal((6, k)).astype(np.float32),
            "ls_valid": valid,
            "ls_w": w,
            "ls_min_stocks": MIN_CROSS_SECTION,
            "ls_tau": 0.1,
        }
        # Tied scores (soft rank ties) and tied labels (argsort's tie order in the target ranks).
        cases[f"lsties{k}"] = {
            "ls_scores": _tied((6, k), rng),
            "ls_y": _tied((6, k), rng),
            "ls_valid": valid,
            "ls_w": w,
            "ls_tau": 0.1,
        }
    valid = _valid(6, 60, rng)
    cases["lstau"] = {  # another temperature, and v27's default min_stocks
        "ls_scores": rng.standard_normal((6, 60)).astype(np.float32),
        "ls_y": rng.standard_normal((6, 60)).astype(np.float32),
        "ls_valid": valid,
        "ls_w": np.ones(6, dtype=np.float32),
        "ls_tau": 0.5,
    }
    cases["lsdefault"] = {k: v for k, v in cases["lstau"].items() if k != "ls_tau"}  # v27's default tau
    # T1: no qualifying day, by size (rows 2 and 4) or by zero weight on the qualifying rows.
    cases["lszero"] = {
        "ls_scores": rng.standard_normal((2, 30)).astype(np.float32),
        "ls_y": rng.standard_normal((2, 30)).astype(np.float32),
        "ls_valid": _valid(6, 30, rng)[[2, 4]],
        "ls_w": np.ones(2, dtype=np.float32),
        "ls_tau": 0.1,
    }
    cases["lszerow"] = {
        "ls_scores": rng.standard_normal((2, 30)).astype(np.float32),
        "ls_y": rng.standard_normal((2, 30)).astype(np.float32),
        "ls_valid": np.ones((2, 30), dtype=bool),
        "ls_w": np.zeros(2, dtype=np.float32),
        "ls_tau": 0.1,
    }
    return cases


CASES = ["ls30", "ls300", "lsties30", "lsties300", "lstau", "lsdefault", "lszero", "lszerow"]
ZERO_CASES = ["lszero", "lszerow"]


@pytest.fixture(scope="module")
def cases():
    return _cases()


@pytest.fixture(scope="module")
def oracle(cases, tmp_path_factory):
    return run_units(cases, workdir=tmp_path_factory.mktemp("units_loss"), threads=PARITY_THREADS)


@pytest.fixture(autouse=True)
def _pinned_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(PARITY_THREADS)
    yield
    torch.set_num_threads(before)


def _tau(case: dict) -> float:
    return float(case["ls_tau"]) if "ls_tau" in case else V27_TAU


def _run(case: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """(loss, d loss / d scores), as the oracle driver computes them."""
    scores = torch.from_numpy(case["ls_scores"]).clone().requires_grad_(True)
    y, valid, w = (torch.from_numpy(case[k]) for k in ("ls_y", "ls_valid", "ls_w"))
    loss = SoftRankSpearman(tau=_tau(case))(scores, y, valid, w)
    loss.backward()
    return loss.detach(), scores.grad


def test_registered_and_loadable():
    assert "soft_rank_spearman" in Loss.names()
    loss = Loss.load("soft_rank_spearman", {"tau": 0.1})
    assert isinstance(loss, SoftRankSpearman) and loss.tau == 0.1


@pytest.mark.parametrize("case", CASES)
def test_loss_vs_oracle(cases, oracle, case):
    loss, _ = _run(cases[case])
    assert_bitexact(loss.numpy(), oracle[case]["loss"], f"{case}.loss")


@pytest.mark.parametrize("case", CASES)
def test_grad_vs_oracle(cases, oracle, case):
    _, grad = _run(cases[case])
    assert grad is not None
    assert_bitexact(grad.numpy(), oracle[case]["grad"], f"{case}.grad")


@pytest.mark.parametrize("case", ZERO_CASES)
def test_no_qualifying_day_is_finite_zero(cases, case):
    loss, grad = _run(cases[case])
    # T1: a finite 0 still attached to the graph, so backward and the optimizer step run on it.
    assert loss.dtype == torch.float32 and loss.shape == () and float(loss) == 0.0
    assert torch.equal(grad, torch.zeros_like(grad))


@pytest.mark.parametrize("case", CASES)
def test_soft_rank_vs_oracle(cases, oracle, case):
    a = cases[case]
    got = soft_rank(torch.from_numpy(a["ls_scores"]), torch.from_numpy(a["ls_valid"]), _tau(a))
    assert_bitexact(got.numpy(), oracle[case]["soft_rank"], f"{case}.soft_rank")
