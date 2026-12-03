"""Tests for backtest simulator accounting, HAC Sharpe, Ledoit-Wolf z-test, and DD episodes."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from v27.backtest.metrics import compounded_dd_episodes, lo_hac_sharpe
from v27.backtest.simulator import backtest_weights_daily
from v27.backtest.statistics import circular_block_bootstrap, ledoit_wolf_sharpe_test
from v27.signal_analysis.decile_monotonicity import compute_decile_monotonicity


def test_backtest_daily_mtm_and_allin_accounting():
    dates = pd.date_range("2020-01-01", periods=6, freq="B")
    W = np.array([[0.5, 0.5, -0.5, -0.5]] * 6)
    r = np.zeros((6, 4))
    adv = np.full((6, 4), 20_000_000.0)
    sig = np.full((6, 4), 0.02)
    rf = np.full(6, 0.0001)
    bt = backtest_weights_daily(
        W,
        r,
        dates,
        cost_bps=2.0,
        adv20_np=adv,
        sigma_np=sig,
        rf_np=rf,
        inception_zero_trade=True,
    )
    np.testing.assert_allclose(bt["gross"], 0.0, atol=1e-12)
    np.testing.assert_allclose(bt["traded"], 0.0, atol=1e-12)
    # Borrow on 1.0 short leg = 0.005 / 252
    assert math.isclose(float(bt["borrow"].iloc[0]), 0.005 / 252.0, rel_tol=1e-9)
    assert float(bt["net_allin"].iloc[0]) < float(bt["net"].iloc[0])


def test_drawdown_episodes_and_lw_test():
    r = pd.Series([0.02, -0.10, -0.05, 0.08, 0.10, 0.01])
    dd = compounded_dd_episodes(r)
    assert dd["Comp_MaxDD(%)"] > 14.0
    assert dd["MaxDD_Dur(d)"] >= 3.0

    rng = np.random.default_rng(42)
    a = rng.normal(0.0015, 0.01, size=500)
    b = rng.normal(0.0001, 0.01, size=500)
    dsh, z, p = ledoit_wolf_sharpe_test(a, b)
    assert dsh > 1.0 and z > 2.0 and p < 0.05

    boot = circular_block_bootstrap(a, n_boot=100, block_len=21, seed=7)
    assert boot["Sh_CI_Lo"] < boot["Sh_CI_Hi"]
    assert lo_hac_sharpe(pd.Series(a)) > 0.0


def test_decile_monotonicity_detects_monotonic_signal():
    dates = pd.date_range("2020-01-01", periods=10, freq="B")
    cols = np.arange(50)
    scores = pd.DataFrame(
        np.tile(np.linspace(-1.0, 1.0, 50), (10, 1)), index=dates, columns=cols
    )
    ret1d = pd.DataFrame(
        np.tile(np.linspace(-0.02, 0.02, 50), (10, 1)), index=dates, columns=cols
    )
    dec_df, st = compute_decile_monotonicity(scores, ret1d)
    assert len(dec_df) == 10
    assert st["Mono_Spearman"] > 0.99
    assert st["Adj_Step_Rate(%)"] == 100.0
    assert st["D10_Minus_D1_Ann(%)"] > 0.0


def test_inception_zero_trade_zeroes_impact_too():
    dates = pd.date_range("2022-01-03", periods=4, freq="B")
    W = np.array(
        [
            [0.5, -0.5, 0.5, -0.5],
            [0.5, -0.5, 0.5, -0.5],
            [0.5, -0.5, 0.5, -0.5],
            [0.5, -0.5, 0.5, -0.5],
        ],
        dtype=np.float64,
    )
    R = np.zeros_like(W)
    adv = np.full_like(W, 5e6)
    sig = np.full_like(W, 0.02)
    bt = backtest_weights_daily(
        W, R, dates, cost_bps=5.0, adv20_np=adv, sigma_np=sig, inception_zero_trade=True
    )
    assert bt["traded"].iloc[0] == 0.0
    assert bt["impact"].iloc[0] == 0.0


def test_admm_holds_drifted_weights_on_low_count_days():
    from v27.cost_resilient.optimizers import (
        solve_admm_tail_l1,
        solve_admm_turnover_projection,
    )

    T, N = 5, 30
    rng = np.random.default_rng(7)
    dates = pd.date_range("2022-01-03", periods=T, freq="B")
    sc = pd.DataFrame(rng.standard_normal((T, N)), index=dates, columns=range(N))
    sc.iloc[2, 10:] = np.nan  # Only 10 active (< 20) on day 2
    sig = np.full((T, N), 0.02)
    beta = np.ones((T, N))
    sectors = np.tile(np.array([f"S{i % 3}" for i in range(N)], dtype=object), (T, 1))
    r1 = np.zeros((T, N))

    W1 = solve_admm_tail_l1(sc, sig, beta, sectors, r1, l1_cost_bps=3.0)
    assert np.allclose(W1[2], W1[1]) and np.abs(W1[2]).sum() > 0.0

    W_tar = W1.copy()
    W_tar[3] = 0.0
    W_tar[2, :] = 0.0
    W2 = solve_admm_turnover_projection(W_tar, beta, sectors, r1, l1_weight=0.001)
    assert np.abs(W2[1]).sum() > 0.0
    assert np.abs(W2[2]).sum() > 0.0


def test_constraints_enforce_2d_pit_sectors():
    from v27.risk.constraints import apply_portfolio_constraints

    W = np.array([[0.15, 0.15, -0.10, -0.20], [0.15, 0.15, -0.10, -0.20]])
    sec_2d = np.array([["A", "A", "B", "B"], ["A", "B", "A", "B"]], dtype=object)
    Wc = apply_portfolio_constraints(
        W, sectors=sec_2d, max_single_w=0.5, max_sector_net=0.10
    )
    assert abs(Wc[0, [0, 1]].sum()) <= 0.10 + 1e-9
    assert abs(Wc[1, [0, 2]].sum()) <= 0.10 + 1e-9


def test_causal_wf_schedule_no_lookahead_when_warmup_small():
    from v27.optimization.schedule import causal_wf_schedule

    dates = pd.date_range("2022-01-03", periods=40, freq="B")
    R = pd.DataFrame(np.zeros((40, 2)), index=dates, columns=["a", "b"])
    seen_lengths = []

    def _spy(X, w_prev, t):
        seen_lengths.append((t, len(X)))
        return w_prev

    causal_wf_schedule(R, dates, _spy, rebal_freq=5, warmup=10, purge=6)
    for t, length in seen_lengths:
        assert length <= t - 6
