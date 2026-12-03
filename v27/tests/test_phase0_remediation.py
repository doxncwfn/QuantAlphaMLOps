"""Comprehensive unit and regression tests for Phase 0 Remediation (Gates 1-6).

Covers every requirement from Section 5.6 and Section 10:
- Gate 1: Next-Open, Next-Open-to-Close, Delayed Close, MOC execution conventions;
  zero pre-entry overnight leakage; distinct Open[t]->Open[t+5] vs Open[t]->Close[t+4];
  cross-stage missing-label alignment regression test (preventing silent zero returns).
- Gate 2: Stock splits, reverse splits, ordinary dividends, special dividends,
  mergers, distressed delistings, missing prices, newly listed securities,
  inactive securities, incomplete forward-return horizons, burn-in normalization,
  and active-only dense causal EWMA PCA without zero-filling.
- Gate 3: PIT universe provenance quarantine (source=C future-only, spepro_*
  unverified, SHRCD filter).
- Gate 4: Live-safe local PIT macro factor proxies (strict future-mutation
  causality proof and zero FF6 dependency).
- Gate 5: CRSP closing quote filters (null/locked/crossed/extreme) and TCA
  scenario monotonicity/disclaimers.
- Gate 6: Prospective paper-trading freeze manifest, full-universe recording,
  causal timestamp chain, and tamper-evident SHA-256 hash chain.
"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from v27.backtest.execution import (
    backtest_execution_convention,
    compute_execution_panels_from_arrays,
    evaluate_multiday_holding_period,
)
from v27.backtest.tca import (
    DEFAULT_TCA_SCENARIOS,
    classify_crsp_quotes,
    evaluate_tca_scenarios,
)
from v27.cost_resilient.factor_risk_opt import (
    PCA_STATUS_ESTIMATED,
    PCA_STATUS_INACTIVE,
    PCA_STATUS_NEW_ENTRANT,
    precompute_causal_active_ewma_pca,
    precompute_causal_ewma_pca,
)
from v27.data.universe_pit import (
    RUSSELL_CONSISTENT_SHRCDS,
    STRICT_US_COMMON_SHRCDS,
    build_pit_eligibility_mask,
    classify_master_list_provenance,
)
from v27.features.normalizer import cs_normalize, cs_normalize_with_validity
from v27.features.pit_macro_factors import (
    LIVE_MACRO_FACTOR_SPEC,
    build_live_pit_macro_proxies,
    verify_live_macro_causality,
)
from v27.features.stock_features import FEATURE_RETURN_BASIS, compute_34_stock_features
from v27.governance.paper_trading import (
    DailyDecisionRecord,
    DailyPredictionBatch,
    FreezeManifest,
    ProspectivePaperLedger,
)
from v27.targets.target_builder import (
    build_delisting_safe_forward_returns,
    build_targets_and_lagged_risk,
)


# ---------------------------------------------------------------------------
# Gate 1: Execution conventions, delisting timing & cross-stage regression
# ---------------------------------------------------------------------------
def test_execution_conventions_zero_pre_entry_overnight_and_distinct_5d():
    """Verify Next-Open omits Close[t-1]->Open[t], separates 5d O2O vs O2C, and handles delisting."""
    dates = pd.date_range("2022-01-03", periods=10, freq="B")
    sids = np.array([101, 102], dtype=np.int64)

    # Stock 101: clean trading with huge overnight jump on day t=2 (+20% Close[1]->Open[2]),
    # flat intraday (+1% Open->Close every day), and +2% overnight on all other days.
    op = np.full((10, 2), 100.0, dtype=np.float64)
    cl = np.full((10, 2), 101.0, dtype=np.float64)
    ret_reg = np.full((10, 2), 1.02 * 1.01 - 1.0, dtype=np.float64)  # 2% on, 1% id
    ret_reg[2, 0] = 1.20 * 1.01 - 1.0  # +20% overnight BEFORE Open[2]
    dlret = np.full((10, 2), np.nan, dtype=np.float64)
    dl_mask = np.zeros((10, 2), dtype=bool)

    # Stock 102: distressed delisting at end of day t=4 with dlret = -0.50 (after Close[4]).
    dl_mask[4, 1] = True
    dlret[4, 1] = -0.50
    op[5:, 1] = np.nan
    cl[5:, 1] = np.nan
    ret_reg[5:, 1] = np.nan

    ret_tot = ret_reg.copy()
    ret_tot[4, 1] = (1.0 + ret_reg[4, 1]) * (1.0 + dlret[4, 1]) - 1.0

    panels = compute_execution_panels_from_arrays(
        full_dates=dates,
        security_ids=sids,
        open_mat=op,
        close_mat=cl,
        ret_mat=ret_reg,
        ret_total_mat=ret_tot,
        dlret_mat=dlret,
        delist_mask=dl_mask,
        horizons=(1, 5),
    )

    # 1. Next-Open entered at Open[2] MUST NOT include the +20% Close[1]->Open[2] jump!
    #    It must earn Open[2]->Close[2] (+1%) * Close[2]->Open[3] (+2%) = 1.01 * 1.02 - 1.
    expected_no_t2 = 1.01 * 1.02 - 1.0
    assert math.isclose(panels.ret_next_open_1d[2, 0], expected_no_t2, rel_tol=1e-9)
    # Meanwhile theoretical MOC[2] includes the +20% overnight jump:
    assert math.isclose(panels.ret_moc_1d[2, 0], 1.20 * 1.01 - 1.0, rel_tol=1e-9)
    assert panels.ret_moc_1d[2, 0] > panels.ret_next_open_1d[2, 0] + 0.15

    # 2. Next-Open 5-session Open[1]->Open[6] != Next-Open-to-Close Open[1]->Close[5]!
    #    Open[1]->Open[6] includes 5 intraday + 5 overnights (including +20% on day 2);
    #    Open[1]->Close[5] includes 5 intraday + only 4 overnights (stops at Close[5], missing day 6 overnight).
    o2o_5 = panels.ret_next_open_h[5][1, 0]
    o2c_5 = panels.ret_open_to_close_h[5][1, 0]
    assert not math.isclose(o2o_5, o2c_5, rel_tol=1e-4)
    assert math.isclose((1.0 + o2o_5) / (1.0 + o2c_5), 1.02, rel_tol=1e-9)

    # 3. Delisting day t=4 for Stock 102:
    #    - Next-Open entered at Open[3] -> exits at Open[4]: MUST NOT include post-close dlret[4]!
    assert math.isclose(panels.ret_next_open_1d[3, 1], 1.01 * 1.02 - 1.0, rel_tol=1e-9)
    #    - Next-Open entered at Open[4] -> holds through Close[4] + terminal dlret[4] (-50%):
    assert math.isclose(panels.ret_next_open_1d[4, 1], 1.01 * 0.50 - 1.0, rel_tol=1e-9)
    #    - Delayed Close at Close[4] is NOT tradable (already delisted at end of day 4):
    assert np.isnan(panels.ret_delayed_1d[4, 1])
    #    - Multi-day 5d Next-Open entered at Open[2] preserves terminal delisting outcome (NOT NaN):
    expected_dl_5d = (1.01 * 1.02) * (1.01 * 1.02) * (1.01 * 0.50) - 1.0
    assert math.isclose(panels.ret_next_open_h[5][2, 1], expected_dl_5d, rel_tol=1e-9)
    assert bool(panels.delist_terminal_flags_h["next_open"][5][2, 1]) is True


def test_cross_stage_missing_label_regression_never_silently_zeroes():
    """Regression test for the 36,998-row young-stock cross-stage zeroing bug."""
    dates = pd.date_range("2022-01-03", periods=5, freq="B")
    # Suppose S2_v1 holds +0.5 in a young stock (col 1) whose raw_t1 label is NaN
    W = np.array(
        [
            [0.5, 0.5, -1.0],
            [0.5, 0.5, -1.0],
            [0.5, 0.5, -1.0],
            [0.5, 0.5, -1.0],
            [0.5, 0.5, -1.0],
        ],
        dtype=np.float64,
    )
    r_buggy_raw_t1_pivot = np.array(
        [
            [0.01, np.nan, -0.01],
            [0.01, np.nan, -0.01],
            [0.01, np.nan, -0.01],
            [0.01, np.nan, -0.01],
            [0.01, np.nan, -0.01],
        ],
        dtype=np.float64,
    )
    r_canonical_warehouse = np.array(
        [
            [0.01, -0.04, -0.01],
            [0.01, -0.04, -0.01],
            [0.01, -0.04, -0.01],
            [0.01, -0.04, -0.01],
            [0.01, -0.04, -0.01],
        ],
        dtype=np.float64,
    )

    # Strict mode MUST fail loudly when nonzero weights align to NaN labels
    with pytest.raises(ValueError, match="missing/NaN returns"):
        backtest_execution_convention(
            W,
            r_buggy_raw_t1_pivot,
            dates,
            convention="next_open",
            strict_no_missing_weights=True,
        )

    # Diagnostic mode MUST report exact missing count & notional (never silently hide it)
    bt_bug = backtest_execution_convention(
        W,
        r_buggy_raw_t1_pivot,
        dates,
        convention="next_open",
        strict_no_missing_weights=False,
        allow_terminal_boundary=False,
    )
    assert bt_bug["audit"]["missing_position_count_interior"] == 5
    assert math.isclose(bt_bug["audit"]["missing_notional_interior"], 2.5, rel_tol=1e-9)

    # Canonical warehouse panel succeeds with 0 missing positions and exact PnL (-0.5% / day)
    bt_ok = backtest_execution_convention(
        W,
        r_canonical_warehouse,
        dates,
        convention="next_open",
        cost_bps=0.0,
        strict_no_missing_weights=True,
        allow_terminal_boundary=False,
    )
    assert bt_ok["audit"]["missing_position_count_interior"] == 0
    # Gross = 0.5*0.01 + 0.5*(-0.04) + (-1.0)*(-0.01) = 0.005 - 0.02 + 0.01 = -0.005
    np.testing.assert_allclose(bt_ok["gross"].to_numpy(), -0.005, atol=1e-12)


def test_multiday_holding_period_helper_separates_intervals():
    dates = pd.date_range("2022-01-03", periods=30, freq="B")
    W = np.tile(np.array([0.5, -0.5]), (30, 1))
    r5_o2o = np.tile(np.array([0.02, -0.01]), (30, 1))
    r5_o2c = np.tile(np.array([0.015, -0.01]), (30, 1))
    res_o2o = evaluate_multiday_holding_period(W, r5_o2o, dates, 5, "next_open", 5.0)
    res_o2c = evaluate_multiday_holding_period(
        W, r5_o2c, dates, 5, "next_open_to_close", 5.0
    )
    assert res_o2o["return_interval"] == "Open[t] -> Open[t+5]"
    assert res_o2c["return_interval"] == "Open[t] -> Close[t+4]"
    assert res_o2o["mean_tranche_gross_bps"] > res_o2c["mean_tranche_gross_bps"]


# ---------------------------------------------------------------------------
# Gate 2: Splits, Reverse Splits, Ordinary & Special Dividends, Delistings
# ---------------------------------------------------------------------------
def test_split_and_reverse_split_gap_continuity_and_rolling_invariance():
    """4:1 forward split and 1:10 reverse split produce ZERO artificial gap shock."""
    T, N = 80, 2
    # True split-adjusted price path: constant 100.0 with +1% overnight & +0% intraday every day
    adj_cl = np.full((T, N), 100.0, dtype=np.float32)
    adj_op = np.full((T, N), 100.0, dtype=np.float32)
    cfacpr = np.ones((T, N), dtype=np.float32)

    # Col 0: 4:1 split on t=40 (cfacpr before t=40 is 4.0, from t=40 onward is 1.0)
    cfacpr[:40, 0] = 4.0
    cfacpr[40:, 0] = 1.0
    # Col 1: 1:10 reverse split on t=40 (cfacpr before t=40 is 0.1, from t=40 onward is 1.0)
    cfacpr[:40, 1] = 0.1
    cfacpr[40:, 1] = 1.0

    raw_cl = adj_cl * cfacpr
    raw_op = adj_op * cfacpr
    raw_hi = raw_cl * 1.01
    raw_lo = raw_cl * 0.99
    vo = np.full((T, N), 1e6, dtype=np.float32)
    rt = np.zeros((T, N), dtype=np.float32)

    fd_leg, _, _ = compute_34_stock_features(
        torch.from_numpy(raw_op),
        torch.from_numpy(raw_hi),
        torch.from_numpy(raw_lo),
        torch.from_numpy(raw_cl),
        torch.from_numpy(vo),
        torch.from_numpy(adj_cl),
        torch.from_numpy(rt),
        split_adjust_gap=False,
        total_return_momentum=False,
    )
    fd_fix, _, _ = compute_34_stock_features(
        torch.from_numpy(raw_op),
        torch.from_numpy(raw_hi),
        torch.from_numpy(raw_lo),
        torch.from_numpy(raw_cl),
        torch.from_numpy(vo),
        torch.from_numpy(adj_cl),
        torch.from_numpy(rt),
        cfacpr=torch.from_numpy(cfacpr),
        split_adjust_gap=True,
        total_return_momentum=True,
    )

    # Legacy hits the -0.5 / +0.5 clamp on split day t=40 and pollutes overnight_vs_intraday_20
    assert math.isclose(float(fd_leg["gap"][40, 0]), -0.5, abs_tol=1e-5)
    assert math.isclose(float(fd_leg["gap"][40, 1]), 0.5, abs_tol=1e-5)
    assert abs(float(fd_leg["overnight_vs_intraday_20"][50, 0])) > 0.02

    # Remediated produces exact 0.0 gap on split day AND across the entire rolling window
    assert abs(float(fd_fix["gap"][40, 0])) < 1e-6
    assert abs(float(fd_fix["gap"][40, 1])) < 1e-6
    assert np.allclose(
        fd_fix["overnight_vs_intraday_20"][25:65].numpy(), 0.0, atol=1e-6
    )


def test_ordinary_and_special_dividend_separation():
    """Total-return momentum includes cash dividends; price-only technicals stay on split-adj price."""
    T, N = 270, 2
    # Stock 0: pays $1 quarterly ordinary dividend (1% price drop on ex-div, 0% total return).
    # Stock 1: pays $15 special dividend on t=100 (-15% price drop, +0% total return).
    adj = np.full((T, N), 100.0, dtype=np.float32)
    rt = np.zeros((T, N), dtype=np.float32)

    for ex_t in (30, 90, 150, 210):
        adj[ex_t:, 0] *= 0.99  # 1% price drop on ex-div date, total return = 0%
    adj[100:, 1] *= 0.85  # 15% special dividend drop, total return = 0%

    hi = adj * 1.005
    lo = adj * 0.995
    vo = np.full((T, N), 5e5, dtype=np.float32)

    fd_leg, _, _ = compute_34_stock_features(
        torch.from_numpy(adj),
        torch.from_numpy(hi),
        torch.from_numpy(lo),
        torch.from_numpy(adj),
        torch.from_numpy(vo),
        torch.from_numpy(adj),
        torch.from_numpy(rt),
        split_adjust_gap=True,
        total_return_momentum=False,
    )
    fd_fix, _, _ = compute_34_stock_features(
        torch.from_numpy(adj),
        torch.from_numpy(hi),
        torch.from_numpy(lo),
        torch.from_numpy(adj),
        torch.from_numpy(vo),
        torch.from_numpy(adj),
        torch.from_numpy(rt),
        split_adjust_gap=True,
        total_return_momentum=True,
    )

    # Legacy price-only momentum erroneously reports negative returns on zero-total-return dividend payers:
    assert float(fd_leg["mom_252_20"][260, 0]) < -0.035
    assert float(fd_leg["mom_20"][105, 1]) < -0.14
    # Remediated total-return momentum correctly reports 0.0% investment return:
    assert abs(float(fd_fix["mom_252_20"][260, 0])) < 1e-5
    assert abs(float(fd_fix["mom_20"][105, 1])) < 1e-5
    # Meanwhile price-level technical indicator (dist_sma_20) stays on split-adjusted price:
    assert float(fd_fix["dist_sma_20"][100, 1]) < -0.10
    assert FEATURE_RETURN_BASIS["mom_252_20"] == "total_return"
    assert FEATURE_RETURN_BASIS["dist_sma_20"] == "split_adjusted_price"


def test_delisting_safe_targets_merger_distressed_and_ordinary_missing():
    """Verify merger/distressed delistings preserve terminal returns; ordinary NaN stays NaN."""
    D, N = 15, 4
    R = np.full((D, N), 0.01, dtype=np.float64)
    dl = np.zeros((D, N), dtype=bool)

    # Col 0: Merger on t=5 with +5% terminal total return, no rows after t=5
    R[5, 0] = 0.05
    dl[5, 0] = True
    R[6:, 0] = np.nan

    # Col 1: Distressed delisting on t=5 with -60% terminal total return
    R[5, 1] = -0.60
    dl[5, 1] = True
    R[6:, 1] = np.nan

    # Col 2: Ordinary missing price/return on t=5 (NOT delisted!)
    R[5, 2] = np.nan

    # Col 3: Newly listed security starting at t=6 (missing before t=6, incomplete horizon at end)
    R[:6, 3] = np.nan

    fwd, flags, sess = build_delisting_safe_forward_returns(
        R, delist_mask=dl, horizons=(1, 5, 10)
    )

    # Merger (col 0) at t=3 (2 days before delist): 3 sessions realized (t=3,4,5), then cash 0%
    exp_merger = (1.01 * 1.01 * 1.05) - 1.0
    assert math.isclose(float(fwd[5][3, 0]), exp_merger, rel_tol=1e-5)
    assert bool(flags[5][3, 0]) is True
    assert int(sess[5][3, 0]) == 3
    # No fabricated returns after delisting (t=6 is NaN):
    assert np.isnan(fwd[5][6, 0])
    assert int(sess[5][6, 0]) == 0

    # Distressed delisting (col 1) at t=3: preserves massive loss instead of dropping!
    exp_distress = (1.01 * 1.01 * 0.40) - 1.0
    assert math.isclose(float(fwd[5][3, 1]), exp_distress, rel_tol=1e-5)
    assert bool(flags[5][3, 1]) is True

    # Ordinary missing data (col 2) at t=3 MUST remain NaN (never silently zero-filled!)
    assert np.isnan(fwd[5][3, 2])
    assert bool(flags[5][3, 2]) is False

    # Newly listed (col 3): NaN before listing, valid at t=6, incomplete horizon NaN at t=12 (5d)
    assert np.isnan(fwd[5][4, 3])
    assert math.isclose(float(fwd[5][6, 3]), 1.01**5 - 1.0, rel_tol=1e-5)
    assert np.isnan(fwd[5][12, 3])  # incomplete 5d horizon at end of sample

    # Integration with build_targets_and_lagged_risk produces 1d/5d/10d targets
    feat_names = ["vol_20", "vol_60", "beta_60", "mom_60"]
    X = np.full((D, N, 4), 0.02, dtype=np.float32)
    tmap, _, _, _ = build_targets_and_lagged_risk(
        X, R.astype(np.float32), feat_names, delist_mask=dl, horizons=(1, 5, 10)
    )
    assert math.isclose(float(tmap["raw_10d"][3, 1]), exp_distress, rel_tol=1e-5)
    assert np.isnan(tmap["raw_10d"][3, 2])


def test_burnin_normalization_does_not_fabricate_constant_zero_rankgauss():
    """Empty burn-in cross-sections must be marked invalid/NaN rather than constant 0.0."""
    rng = np.random.default_rng(17)
    D, N, F = 80, 60, 4
    X = rng.normal(0.0, 1.0, size=(D, N, F)).astype(np.float32)
    mem = np.zeros((D, N), dtype=bool)
    mem[60:, :40] = True  # First 60 days empty universe (simulating burn-in bug)

    Xn, valid_cs = cs_normalize_with_validity(
        X, mem, mode="rankgauss", min_cs_valid=20, invalid_fill=float("nan")
    )
    assert not valid_cs[:60].any()
    assert valid_cs[60:].all()
    assert torch.isnan(Xn[:60]).all()
    assert torch.isfinite(Xn[60:]).all()

    # cs_normalize(mark_invalid_nan=True) matches exact NaN behavior
    Xn2 = cs_normalize(X, mem, mode="rankgauss", min_cs_valid=20, mark_invalid_nan=True)
    assert torch.isnan(Xn2[:60]).all()


def test_active_dense_pca_eliminates_zero_fill_shrinkage_and_preserves_true_zeros():
    """Active-only dense PCA preserves genuine zero returns and avoids new-entrant shrinkage."""
    rng = np.random.default_rng(99)
    T, N = 300, 40
    # Common 2-factor return structure
    f = rng.normal(0.0, 0.015, size=(T, 2))
    B = rng.normal(0.0, 1.0, size=(N, 2))
    B[0] = 0.0  # Stock 0 has genuine 0.0 returns every day (e.g., pegged / flat security)
    R_dense = f @ B.T + rng.normal(0.0, 0.004, size=(T, N))
    R_dense[:, 0] = 0.0  # Genuine observed zero return!

    # Stock 1: new entrant with only 40 days of history before t=260 (< min_obs=189)
    R_dense[:220, 1] = np.nan
    # Stock 2: inactive security
    active_mask = np.ones((T, N), dtype=bool)
    active_mask[:, 2] = False
    # Stock 3: partial missing observations (15% random NaNs inside window, still >= min_obs)
    miss_idx = rng.choice(252, size=35, replace=False)
    R_dense[miss_idx, 3] = np.nan

    # Simulate legacy sparse-pivot zero-filled panel (zeros out missing & inactive)
    R_sparse_buggy = np.where(active_mask, R_dense, np.nan)
    _V_leg, lam_leg = precompute_causal_ewma_pca(
        R_sparse_buggy, n_pca=5, window=252, rebal=21, halflife=126.0
    )
    (V_fix, lam_fix), diag = precompute_causal_active_ewma_pca(
        R_dense,
        active_mask=active_mask,
        n_pca=5,
        window=252,
        rebal=21,
        halflife=126.0,
        min_obs_ratio=0.75,
    )

    t_chk = 260
    st = diag["status"][t_chk]
    assert st[0] == PCA_STATUS_ESTIMATED  # genuine 0.0 return IS finite and estimated
    assert st[1] == PCA_STATUS_NEW_ENTRANT  # insufficient history -> excluded cleanly
    assert st[2] == PCA_STATUS_INACTIVE  # inactive -> excluded cleanly
    assert st[3] == PCA_STATUS_ESTIMATED  # 86% observed -> estimated via pairwise-complete

    assert V_fix[t_chk] is not None and lam_fix[t_chk] is not None
    assert np.all(lam_fix[t_chk] >= 0.0)
    # Inactive and insufficient-history new entrant get exact 0 loading (not distorted):
    assert np.allclose(V_fix[t_chk][1], 0.0)
    assert np.allclose(V_fix[t_chk][2], 0.0)
    # Top eigenvalues are NOT artificially understated by zero-filling:
    assert float(lam_fix[t_chk][:2].sum()) > float(lam_leg[t_chk][:2].sum())


# ---------------------------------------------------------------------------
# Gate 3: PIT Universe Provenance Quarantine
# ---------------------------------------------------------------------------
def test_universe_provenance_quarantines_source_c_and_spepro():
    master = pd.DataFrame(
        [
            {
                "security_id": 1001,
                "source": "A",
                "russell_list_years": [2005, 2010, 2020],
                "in_clean_russell_list": True,
                "membership_unverified": False,
                "membership_basis": "russell_list",
            },
            {
                "security_id": 1002,
                "source": "C",
                "russell_list_years": [2025, 2026],
                "in_clean_russell_list": True,
                "membership_unverified": False,
                "membership_basis": "russell_list_2025_2026",
            },
            {
                "security_id": 1003,
                "source": "A",
                "russell_list_years": [],
                "in_clean_russell_list": False,
                "membership_unverified": True,
                "membership_basis": "spepro_unverified",
            },
            {
                "security_id": 1004,
                "source": "A",
                "russell_list_years": [],
                "in_clean_russell_list": False,
                "membership_unverified": False,
                "membership_basis": "spepro_list_missing_year",
            },
            {
                "security_id": 1005,
                "source": "D",
                "russell_list_years": [],
                "in_clean_russell_list": False,
                "membership_unverified": False,
                "membership_basis": "spinoff_possible",
            },
        ]
    )
    cls = classify_master_list_provenance(master, historical_cutoff_year=2024)
    bmap = dict(zip(cls["security_id"], cls["provenance_bucket"]))
    assert bmap[1001] == "eligible_verified_russell"
    assert bmap[1002] == "quarantine_future_only_source_c"
    assert bmap[1003] == "quarantine_unverified_spepro"
    assert bmap[1004] == "quarantine_unverified_spepro"
    assert bmap[1005] == "quarantine_unverified_spinoff"

    dates = pd.DatetimeIndex(["2003-01-02", "2006-01-03"])
    sids = np.array([1001, 1002, 1003, 1004, 1005], dtype=np.int64)
    shrcd = np.array([[11, 11, 11, 11, 11], [31, 11, 11, 11, 11]], dtype=np.int64)

    # Default policy quarantines C/spepro/spinoff, keeps verified Russell, filters SHRCD=31 ADR
    elig, counts = build_pit_eligibility_mask(
        dates, sids, cls, shrcd_mat=shrcd, allowed_shrcds=RUSSELL_CONSISTENT_SHRCDS
    )
    assert bool(elig[0, 0]) is True  # 1001 in 2003 with SHRCD=11 preserved
    assert bool(elig[1, 0]) is False  # 1001 in 2006 with SHRCD=31 filtered
    assert not elig[:, 1:].any()  # All quarantined records blocked
    assert counts["future_only_source_c"] == 1
    assert counts["unverified_spepro"] == 2

    # Strict post-first-Russell-year option also blocks 2003 (< 2005)
    elig_strict, counts_s = build_pit_eligibility_mask(
        dates,
        sids,
        cls,
        shrcd_mat=np.full((2, 5), 11, dtype=np.int64),
        strict_post_first_russell_year=True,
        allowed_shrcds=STRICT_US_COMMON_SHRCDS,
    )
    assert bool(elig_strict[0, 0]) is False
    assert bool(elig_strict[1, 0]) is True
    assert counts_s["pre_first_russell_year_stock_days"] == 1


# ---------------------------------------------------------------------------
# Gate 4: Live-Available Local PIT Macro Factor Proxies
# ---------------------------------------------------------------------------
def test_live_pit_macro_proxies_strictly_causal_and_no_ff6():
    """Perturbing all market data on t >= cutoff produces exact 0.0 diff at t <= cutoff."""
    rng = np.random.default_rng(2026)
    T, N = 120, 60
    dates = pd.date_range("2021-01-04", periods=T, freq="B")
    ret = rng.normal(0.0005, 0.018, size=(T, N))
    mem = np.ones((T, N), dtype=bool)
    size_c = rng.normal(20.0, 1.5, size=(T, N))
    mom_c = rng.normal(0.05, 0.20, size=(T, N))
    vol_c = np.abs(rng.normal(0.02, 0.008, size=(T, N))) + 0.005
    illiq_c = np.abs(rng.normal(0.01, 0.005, size=(T, N)))
    dv20 = np.exp(size_c * 0.8)
    secs = np.tile(np.array([f"Sec{i % 6}" for i in range(N)], dtype=object), (T, 1))

    max_diff = verify_live_macro_causality(
        dates, ret, mem, size_c, mom_c, vol_c, illiq_c, dv20, secs, cutoff_idx=90
    )
    assert max_diff == 0.0

    bundle = build_live_pit_macro_proxies(
        dates, ret, mem, size_c, mom_c, vol_c, illiq_c, dv20, secs
    )
    assert bundle.spec["uses_ken_french_ff6"] is False
    assert bundle.spec["uses_fundamental_accounting_labels"] is False
    assert not any(
        tok in col.lower()
        for col in bundle.feature_names
        for tok in ("hml", "rmw", "cma", "ff6", "mktrf")
    )
    assert LIVE_MACRO_FACTOR_SPEC["signal_cutoff"] == "Close[t-1]"


# ---------------------------------------------------------------------------
# Gate 5: CRSP Closing Quote Filters & TCA Scenario Monotonicity
# ---------------------------------------------------------------------------
def test_crsp_quote_filtering_and_tca_scenarios():
    bid = np.array([10.00, 10.00, 10.05, np.nan, -1.0, 10.00])
    ask = np.array([10.02, 10.00, 10.00, 10.02, 10.02, 11.00])
    q = classify_crsp_quotes(bid, ask, extreme_full_spread_bps=500.0)
    assert q["is_valid"].tolist() == [True, False, False, False, False, True]
    assert q["is_locked"].tolist() == [False, True, False, False, False, False]
    assert q["is_crossed"].tolist() == [False, False, True, False, False, False]
    assert q["is_null"].tolist() == [False, False, False, True, False, False]
    assert q["is_nonpositive"].tolist() == [False, False, False, False, True, False]
    assert q["is_extreme"].tolist() == [False, False, False, False, False, True]

    # Scenario stress monotonicity: 3x open stress <= 2x open stress <= 1x close floor
    rng = np.random.default_rng(7)
    T, N = 320, 20
    dates = pd.date_range("2020-01-02", periods=T, freq="B")
    W = rng.normal(0.0, 0.05, size=(T, N))
    W -= W.mean(axis=1, keepdims=True)
    W /= np.abs(W).sum(axis=1, keepdims=True)
    R = W * 0.015 + rng.normal(0.0, 0.01, size=(T, N))
    adv = np.full((T, N), 30e6)
    sig = np.full((T, N), 0.02)
    rf = np.zeros(T)
    hs = np.full((T, N), 2.0)  # 2 bps closing half-spread

    df_tca = evaluate_tca_scenarios(
        "TestStrat", W, R, dates, "next_open", adv, sig, rf, hs, warmup_days=20
    )
    assert len(df_tca) == len(DEFAULT_TCA_SCENARIOS)
    s_map = dict(zip(df_tca["Scenario"], df_tca["AllIn_Net_Sharpe"]))
    assert s_map["S3_CRSP_CloseFloor_1.0x_20M"] >= s_map["S4_OpenStress_2.0x_CloseSpread_20M"]
    assert (
        s_map["S4_OpenStress_2.0x_CloseSpread_20M"]
        >= s_map["S5_OpenStress_3.0x_CloseSpread_100bpsBorrow_20M"]
    )
    cap_status = dict(zip(df_tca["Scenario"], df_tca["Capacity_Status"]))
    assert "UNVERIFIED" in cap_status["S6_Modeled_100M_Unverified_Extrapolation"]
    assert "UNVERIFIED" in cap_status["S7_Modeled_250M_Unverified_Extrapolation"]


# ---------------------------------------------------------------------------
# Gate 6: Prospective Holdout Governance & Hash-Chained Ledger
# ---------------------------------------------------------------------------
def test_prospective_paper_trading_ledger_invariants(tmp_path: Path):
    manifest = FreezeManifest(
        freeze_timestamp_utc=datetime(2026, 12, 1, 22, 0, tzinfo=UTC),
        first_allowed_prospective_date=date(2026, 12, 2),
        git_commit_sha="298035ec0cedaedc08ccd672562b10571b8d37f6",
        model_version="v27_fixed_s2_v1_frozen",
        checkpoint_hashes={"final_model_risk_t5": "a" * 64},
        feature_schema_version="phase0_remediation_v1",
        data_schema_version="russell1000_duckdb_v1",
        universe_selection_version="pit_russell_quarantined_v1",
        normalization_version="rankgauss_valid_burnin_v1",
        portfolio_config={"strategy": "v27_R6_ENS_Core4_InVT_ERC", "book_usd": 20_000_000},
        execution_convention="next_open",
        tca_assumptions={"linear_bps_per_side": 5.0, "borrow_ann_bps": 50.0},
    )
    ledger = ProspectivePaperLedger(tmp_path / "ledger", manifest)
    mh = ledger.initialize()

    # Pre-freeze date MUST be rejected
    bad_batch = DailyPredictionBatch(
        trade_date=date(2026, 12, 1),
        manifest_hash=mh,
        model_version=manifest.model_version,
        checkpoint_sha256="a" * 64,
        feature_schema_version=manifest.feature_schema_version,
        universe_selection_version=manifest.universe_selection_version,
        signal_data_cutoff_utc=datetime(2026, 11, 30, 21, 0, tzinfo=UTC),
        prediction_generated_utc=datetime(2026, 11, 30, 22, 30, tzinfo=UTC),
        n_universe_eligible=1000,
        n_predictions_recorded=1000,
        predictions_artifact_path="preds_20261201.parquet",
        predictions_artifact_sha256="b" * 64,
    )
    with pytest.raises(ValueError, match="Pre-freeze"):
        ledger.append_record(bad_batch)

    # Out-of-order timestamps MUST be rejected
    with pytest.raises(ValueError, match="Strict causal timestamp chain"):
        DailyDecisionRecord(
            trade_date=date(2026, 12, 2),
            manifest_hash=mh,
            model_version=manifest.model_version,
            checkpoint_sha256="a" * 64,
            feature_schema_version=manifest.feature_schema_version,
            universe_selection_version=manifest.universe_selection_version,
            signal_data_cutoff_utc=datetime(2026, 12, 1, 21, 0, tzinfo=UTC),
            prediction_generated_utc=datetime(2026, 12, 1, 22, 0, tzinfo=UTC),
            portfolio_optimization_utc=datetime(2026, 12, 2, 14, 35, tzinfo=UTC),
            intended_entry_utc=datetime(2026, 12, 2, 14, 30, tzinfo=UTC),
            actual_open_reference_utc=datetime(2026, 12, 2, 14, 30, tzinfo=UTC),
            intended_exit_utc=datetime(2026, 12, 3, 14, 30, tzinfo=UTC),
            holding_period_sessions=1,
            actual_reference_open_source="NYSE_NASDAQ_OFFICIAL_OPEN",
            estimated_tc_bps_per_side=5.0,
            estimated_borrow_ann_bps=50.0,
            gross_exposure=1.80,
            net_exposure=0.0,
            one_way_turnover=0.08,
            n_long_positions=350,
            n_short_positions=350,
            holdings_artifact_path="holdings_20261202.parquet",
            holdings_artifact_sha256="c" * 64,
        )

    # Valid post-freeze prediction + decision append cleanly and verify hash chain
    ok_batch = bad_batch.model_copy(
        update={
            "trade_date": date(2026, 12, 2),
            "signal_data_cutoff_utc": datetime(2026, 12, 1, 21, 0, tzinfo=UTC),
            "prediction_generated_utc": datetime(2026, 12, 1, 22, 15, tzinfo=UTC),
        }
    )
    ok_dec = DailyDecisionRecord(
        trade_date=date(2026, 12, 2),
        manifest_hash=mh,
        model_version=manifest.model_version,
        checkpoint_sha256="a" * 64,
        feature_schema_version=manifest.feature_schema_version,
        universe_selection_version=manifest.universe_selection_version,
        signal_data_cutoff_utc=datetime(2026, 12, 1, 21, 0, tzinfo=UTC),
        prediction_generated_utc=datetime(2026, 12, 1, 22, 15, tzinfo=UTC),
        portfolio_optimization_utc=datetime(2026, 12, 1, 22, 30, tzinfo=UTC),
        intended_entry_utc=datetime(2026, 12, 2, 14, 30, tzinfo=UTC),
        actual_open_reference_utc=datetime(2026, 12, 2, 14, 30, tzinfo=UTC),
        intended_exit_utc=datetime(2026, 12, 3, 14, 30, tzinfo=UTC),
        holding_period_sessions=1,
        actual_reference_open_source="NYSE_NASDAQ_OFFICIAL_OPEN",
        estimated_tc_bps_per_side=5.0,
        estimated_borrow_ann_bps=50.0,
        gross_exposure=1.80,
        net_exposure=0.0,
        one_way_turnover=0.08,
        n_long_positions=350,
        n_short_positions=350,
        holdings_artifact_path="holdings_20261202.parquet",
        holdings_artifact_sha256="c" * 64,
    )
    ledger.append_record(ok_batch)
    ledger.append_record(ok_dec)
    valid, n_rec, msg = ledger.verify_chain()
    assert valid is True and n_rec == 2 and msg == "valid_hash_chain"

    # Tampering with ledger file MUST break hash-chain verification
    raw_txt = ledger.ledger_path.read_text(encoding="utf-8")
    ledger.ledger_path.write_text(raw_txt.replace("0.08", "0.01"), encoding="utf-8")
    valid2, _, msg2 = ledger.verify_chain()
    assert valid2 is False and "tampered" in msg2


def test_active_dense_pca_admm_constraints_and_reproducibility():
    """Verify deterministic reproducibility and C w = 0 / single-name / gross constraints."""
    from v27.cost_resilient.factor_risk_opt import solve_factor_risk_admm

    rng = np.random.default_rng(314)
    T, N = 280, 36
    dates = pd.date_range("2021-01-04", periods=T, freq="B")
    f = rng.normal(0.0, 0.012, size=(T, 3))
    B = rng.normal(0.0, 1.0, size=(N, 3))
    R = f @ B.T + rng.normal(0.0, 0.006, size=(T, N))
    act = np.ones((T, N), dtype=bool)
    R[:210, 0] = np.nan  # new entrant

    scores = pd.DataFrame(rng.standard_normal((T, N)), index=dates, columns=range(N))
    sig = np.full((T, N), 0.02)
    beta = rng.uniform(0.7, 1.3, size=(T, N))
    sectors = np.tile(np.array([f"S{i % 4}" for i in range(N)], dtype=object), (T, 1))
    adv = np.full((T, N), 50e6)

    (V1, lam1), _ = precompute_causal_active_ewma_pca(
        R, active_mask=act, n_pca=5, window=120, rebal=21, halflife=60.0
    )
    (V2, lam2), _ = precompute_causal_active_ewma_pca(
        R, active_mask=act, n_pca=5, window=120, rebal=21, halflife=60.0
    )
    W1 = solve_factor_risk_admm(
        scores,
        sig,
        beta,
        sectors,
        np.nan_to_num(R, nan=0.0),
        adv_np=adv,
        pca_cache=(V1, lam1),
        n_pca=5,
        pca_risk_mult=1.0,
        idio_var_frac=0.35,
        l1_cost_bps=3.5,
        max_single_w=0.05,
        max_gross=2.0,
    )
    W2 = solve_factor_risk_admm(
        scores,
        sig,
        beta,
        sectors,
        np.nan_to_num(R, nan=0.0),
        adv_np=adv,
        pca_cache=(V2, lam2),
        n_pca=5,
        pca_risk_mult=1.0,
        idio_var_frac=0.35,
        l1_cost_bps=3.5,
        max_single_w=0.05,
        max_gross=2.0,
    )

    # Bit-for-bit reproducibility across repeated runs
    np.testing.assert_allclose(W1, W2, rtol=0.0, atol=1e-12)
    # Single-name, gross exposure, and dollar/sector neutrality checks after PCA warmup
    W_post = W1[130:]
    assert float(np.abs(W_post).max()) <= 0.05 + 1e-4
    assert float(np.abs(W_post).sum(axis=1).max()) <= 2.0 + 1e-3
    assert float(np.abs(W_post.sum(axis=1)).max()) <= 1e-2
    for s in range(4):
        s_mask = np.array([i % 4 == s for i in range(N)])
        assert float(np.abs(W_post[:, s_mask].sum(axis=1)).max()) <= 1e-2

