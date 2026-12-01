"""Rolling primitives: bit-exact against v27's gpu_rolling_* on crafted inputs (driver stage `units`)."""
import numpy as np
import pytest
import torch

from qam.data_processing.transforms import (
    rolling_beta,
    rolling_corr,
    rolling_extrema,
    rolling_skew,
    rolling_stats,
)
from tests.oracle.parity import assert_bitexact, run_units

D, N = 80, 9
WINDOWS = (5, 20, 60, D)  # D: a window that spans the whole panel, so only its last row can be ok


def _crafted() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(4)
    x = rng.normal(0, 0.02, (D, N)).astype(np.float32)
    y = rng.normal(0, 0.02, (D, N)).astype(np.float32)
    x[10:13, 1] = np.nan  # a hole: every window touching it is NaN
    x[0, 2] = np.nan  # a hole on the first panel row
    x[40, 3] = np.inf
    x[55, 4] = -np.inf
    x[:, 5] = 0.0125  # constant column: var is a rounding residue, so std, skew and corr hinge on low bits
    # Large level, tiny spread: the closed-form variance cancels heavily, so f64 rounding reaches the f32 output.
    x[:, 6] = (1000.0 + rng.normal(0, 0.001, D)).astype(np.float32)
    x[:, 7] = -8.0 * y[:, 7] + rng.normal(0, 0.001, D).astype(np.float32)  # beta near -8: clamped to -5
    y[30, 7] = np.nan  # hole in y only: the joint mask drops it for corr/beta
    y[60, 8] = -np.inf
    y[:, 0] = -0.003  # constant y column: vy ~ 0, so corr and beta divide a rounding residue by ~1e-12
    x[:, 8] = 2.0 * y[:, 8] + rng.normal(0, 0.001, D).astype(np.float32)  # beta near 2
    return x, y


@pytest.fixture(scope="module")
def oracle(tmp_path_factory):
    x, y = _crafted()
    case = {"x": x, "y": y, "windows": np.array(WINDOWS)}
    return run_units({"crafted": case}, workdir=tmp_path_factory.mktemp("units_t4"))["crafted"]


@pytest.fixture(scope="module")
def xy():
    x, y = _crafted()
    return torch.from_numpy(x), torch.from_numpy(y)


def test_crafted_inputs_cover_the_edge_cases():
    x, y = _crafted()
    assert x.dtype == y.dtype == np.float32 and x.shape == (D, N)
    assert np.isnan(x).any() and np.isinf(x).any() and np.isnan(y).any() and np.isinf(y).any()
    assert (np.ptp(x, axis=0) == 0).any() and (np.ptp(y, axis=0) == 0).any()
    assert D in WINDOWS


@pytest.mark.parametrize("n", WINDOWS)
def test_rolling_stats_vs_oracle(oracle, xy, n):
    x, _ = xy
    means, stds, cnt = rolling_stats(x, WINDOWS)
    assert set(means) == set(stds) == set(WINDOWS)
    assert_bitexact(cnt.numpy(), oracle["cnt"], "cnt")
    assert_bitexact(means[n].numpy(), oracle[f"mean_{n}"], f"mean_{n}")
    assert_bitexact(stds[n].numpy(), oracle[f"std_{n}"], f"std_{n}")


def test_rolling_stats_single_window_matches_joint_call(xy):
    # One window at a time gives the same values: each n only reads the shared cumsums.
    x, _ = xy
    means, stds, _ = rolling_stats(x, WINDOWS)
    for n in WINDOWS:
        m1, s1, _ = rolling_stats(x, [n])
        assert_bitexact(m1[n].numpy(), means[n].numpy(), f"mean_{n}")
        assert_bitexact(s1[n].numpy(), stds[n].numpy(), f"std_{n}")


@pytest.mark.parametrize("n", WINDOWS)
def test_rolling_extrema_vs_oracle(oracle, xy, n):
    x, _ = xy
    _, _, cnt = rolling_stats(x, WINDOWS)
    rmax, rmin = rolling_extrema(x, cnt, n)
    assert_bitexact(rmax.numpy(), oracle[f"max_{n}"], f"max_{n}")
    assert_bitexact(rmin.numpy(), oracle[f"min_{n}"], f"min_{n}")


@pytest.mark.parametrize("n", WINDOWS)
def test_rolling_corr_vs_oracle(oracle, xy, n):
    x, y = xy
    assert_bitexact(rolling_corr(x, y, n).numpy(), oracle[f"corr_{n}"], f"corr_{n}")


@pytest.mark.parametrize("n", WINDOWS)
def test_rolling_beta_vs_oracle(oracle, xy, n):
    x, y = xy
    assert_bitexact(rolling_beta(x, y, n).numpy(), oracle[f"beta_{n}"], f"beta_{n}")


@pytest.mark.parametrize("n", WINDOWS)
def test_rolling_skew_vs_oracle(oracle, xy, n):
    x, _ = xy
    assert_bitexact(rolling_skew(x, n).numpy(), oracle[f"skew_{n}"], f"skew_{n}")


def test_oracle_exercised_the_edges(oracle):
    # Guards the crafted inputs: the holes, the eps branches and a clamp were actually hit.
    assert np.isnan(oracle["mean_5"][10:17, 1]).all()
    assert np.isnan(oracle[f"mean_{D}"][: D - 1]).all() and np.isfinite(oracle[f"mean_{D}"][D - 1, 0])
    assert np.isnan(oracle["corr_5"][30:35, 7]).all()
    # Constant columns: in exact arithmetic these are 0; v27's closed forms leave nonzero residues
    # that only a verbatim port reproduces.
    for key, col in (("std_20", 5), ("skew_20", 5), ("corr_20", 0), ("beta_20", 0)):
        v = oracle[key][19:, col]
        assert np.all(np.abs(v) < 1e-6) and np.any(v != 0), key
    assert (oracle["beta_20"][19:, 7][np.isfinite(oracle["beta_20"][19:, 7])] == -5.0).all()


def test_panel_start_changes_low_bits(xy):
    # notes §2.2: the f64 cumsums start at panel row 0, so the same rows computed on a panel that
    # starts later round differently. Pins why callers must pass exactly v27's panel.
    x, y = xy
    k, n = 10, 20
    means, stds, _ = rolling_stats(x, [n])
    late_means, late_stds, _ = rolling_stats(x[k:], [n])
    assert not np.array_equal(means[n][k:].numpy(), late_means[n].numpy(), equal_nan=True)
    assert not np.array_equal(stds[n][k:].numpy(), late_stds[n].numpy(), equal_nan=True)
    assert not np.array_equal(rolling_corr(x, y, n)[k:].numpy(), rolling_corr(x[k:], y[k:], n).numpy(), equal_nan=True)
