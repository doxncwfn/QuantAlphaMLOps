"""Causality, PIT-masking, neutrality, and turnover tests for qam.portfolio.constrained_ntb."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qam.portfolio.constrained_ntb import (
    check_neutrality_bounds,
    precompute_pit_masked_ewma_pca,
    solve_constrained_ntb_admm,
    xs_rankgauss,
)
from qam.portfolio.strategies.cost_resilient import xs_zscore
from qam.portfolio.strategies.pit_recipes import solve_factor_risk_admm


def _synthetic_pit_panel(T: int = 50, N: int = 60, seed: int = 19):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=T)
    cols = np.arange(N, dtype=np.int64)
    latent = np.zeros((T, N), dtype=np.float64)
    latent[0] = rng.normal(0.0, 1.0, N)
    for t in range(1, T):
        latent[t] = 0.80 * latent[t - 1] + 0.55 * rng.normal(0.0, 1.0, N)
    scores = pd.DataFrame(latent, index=dates, columns=cols)
    sigma = np.clip(0.02 + 0.005 * rng.normal(size=(T, N)), 0.006, 0.08)
    beta = np.clip(1.0 + 0.30 * rng.normal(size=(T, N)), 0.3, 2.0)
    # 2-D PIT sectors with realistic mid-sample reclassifications
    base_sec = np.arange(N, dtype=np.int8) % 6
    sectors_2d = np.tile(base_sec, (T, 1))
    sectors_2d[T // 2 :, :5] = (sectors_2d[T // 2 :, :5] + 1) % 6
    r1 = 0.001 * latent + sigma * rng.normal(size=(T, N))
    # First 45 stocks active early; last 15 stocks enter only after T // 2
    active = np.zeros((T, N), dtype=bool)
    active[:, :45] = True
    active[T // 2 :, 45:] = True
    return dates, scores, sigma, beta, sectors_2d, r1, active


def test_xs_rankgauss_cross_sectional_and_causal():
    _, scores, _, _, _, _, _ = _synthetic_pit_panel(T=30, N=40, seed=11)
    scores.iloc[5, :3] = np.nan
    t_cut = 18
    pert = scores.copy()
    pert.iloc[t_cut + 1 :] *= -3.0

    rg_a = xs_rankgauss(scores)
    rg_b = xs_rankgauss(pert)
    np.testing.assert_allclose(
        rg_a.iloc[: t_cut + 1].to_numpy(),
        rg_b.iloc[: t_cut + 1].to_numpy(),
        rtol=0.0,
        atol=1e-12,
        equal_nan=True,
    )
    assert np.all(np.isnan(rg_a.iloc[5, :3]))
    assert float(np.nanmean(rg_a.iloc[10])) == pytest.approx(0.0, abs=1e-12)


def test_pit_masked_ewma_pca_strict_causality_and_no_future_entrants():
    _, _, _, _, _, r1, active = _synthetic_pit_panel(T=55, N=60, seed=29)
    t_cut = 35

    r1_pert = r1.copy()
    r1_pert[t_cut:] = -0.10
    act_pert = active.copy()
    act_pert[t_cut:, :] = True

    V_a, lam_a = precompute_pit_masked_ewma_pca(
        r1, active, n_pca=5, window=20, rebal=5, halflife=10.0
    )
    V_b, lam_b = precompute_pit_masked_ewma_pca(
        r1_pert, act_pert, n_pca=5, window=20, rebal=5, halflife=10.0
    )

    for t in range(t_cut + 1):
        if V_a[t] is None:
            assert V_b[t] is None and lam_a[t] is None and lam_b[t] is None
        else:
            assert V_b[t] is not None and lam_a[t] is not None and lam_b[t] is not None
            np.testing.assert_allclose(V_a[t], V_b[t], rtol=0.0, atol=1e-12)
            np.testing.assert_allclose(lam_a[t], lam_b[t], rtol=0.0, atol=1e-12)

    # Verify stocks inactive prior to T // 2 receive exact 0.0 PCA loading before entry
    t_pre = 22
    assert V_a[t_pre] is not None
    assert float(np.max(np.abs(V_a[t_pre][45:, :]))) == 0.0


def test_constrained_ntb_admm_causality_neutrality_and_turnover():
    _, scores, sigma, beta, sectors_2d, r1, _ = _synthetic_pit_panel(
        T=45, N=50, seed=31
    )
    z = xs_zscore(scores)
    W_tgt = solve_factor_risk_admm(
        z,
        sigma,
        beta,
        sectors_2d,
        r1,
        l1_cost_bps=1.0,
        max_single_w=0.05,
        max_gross=2.0,
    )
    t_cut = 28
    W_tgt_pert = W_tgt.copy()
    W_tgt_pert[t_cut + 1 :] *= -1.5
    r1_pert = r1.copy()
    r1_pert[t_cut:] = -0.06
    sig_pert = sigma.copy()
    sig_pert[t_cut + 1 :] = 0.09
    bet_pert = beta.copy()
    bet_pert[t_cut + 1 :] = 0.5
    sec_pert = sectors_2d.copy()
    sec_pert[t_cut + 1 :, :] = (sec_pert[t_cut + 1 :, :] + 2) % 6

    Wa = solve_constrained_ntb_admm(
        W_tgt, r1, sigma, beta, sectors_2d, tau_bps=50.0, rho=2.5, n_iter=25
    )
    Wb = solve_constrained_ntb_admm(
        W_tgt_pert,
        r1_pert,
        sig_pert,
        bet_pert,
        sec_pert,
        tau_bps=50.0,
        rho=2.5,
        n_iter=25,
    )
    np.testing.assert_allclose(Wa[: t_cut + 1], Wb[: t_cut + 1], rtol=0.0, atol=1e-12)

    bounds = check_neutrality_bounds(Wa, sectors_2d, beta, sigma, start_idx=0)
    assert bounds["MaxNet(%)"] < 1e-8
    assert bounds["MaxSec(%)"] < 1e-8
    assert bounds["MaxBetaC(%)"] < 1e-8
    assert bounds["MaxVolZ(%)"] < 1e-8

    to_tgt = float(np.abs(np.diff(W_tgt[10:], axis=0)).sum(axis=1).mean())
    to_ntb = float(np.abs(np.diff(Wa[10:], axis=0)).sum(axis=1).mean())
    assert to_ntb < to_tgt * 0.90


def test_constrained_ntb_admm_rejects_1d_sectors():
    _, _, sigma, beta, _, r1, _ = _synthetic_pit_panel(T=20, N=30, seed=7)
    W_tgt = np.zeros((20, 30), dtype=np.float64)
    sec_1d = np.arange(30, dtype=np.int8) % 5
    with pytest.raises(ValueError, match="2-D PIT matrix"):
        solve_constrained_ntb_admm(W_tgt, r1, sigma, beta, sec_1d)
