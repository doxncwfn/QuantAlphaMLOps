"""Unit and regression tests for Stage 1 Phase 0 Open-to-Open controlled retraining.

Covers:
1. Open-to-Open 1d & 5d target indexing, zero Close[t-1]->Open[t] overnight leakage,
   and zero Open[t] feature leakage.
2. Corporate actions (splits, reverse splits, ordinary/special dividends), delistings
   (mergers, distressed drops), ordinary missing data, and invalid security-history
   boundary crossings (SHRCD/provenance transitions inside [t..t+h]).
3. Walk-forward fold non-overlap verification for Open-to-Open horizons and strict
   causal preprocessing invariance (market context + per-date RankGauss).
4. Schema-stamped checkpoint save/load and loud rejection of incompatible legacy or
   mismatched schema checkpoints.
5. CPU-staged dataset -> mini-batch GPU/CPU streaming, forward/backward/loss/grad
   stability across all 3 R6-required heads (raw_t1, risk_t1, risk_t5).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from v27.config import DataConfig, ModelConfig, TrainConfig
from v27.features.market_context import build_market_features
from v27.features.stock_features import compute_34_stock_features
from v27.targets.batch_sampler import iter_batches
from v27.targets.target_builder import (
    build_open_to_open_risk_targets,
    build_open_to_open_targets,
    prepare_stage1_phase0_dataset,
)
from v27.training.stage1_phase0 import (
    STAGE1_REQUIRED_HEADS,
    build_and_verify_stage1_folds,
    build_feature_schema_manifest,
    build_target_schema_manifest,
    build_universe_manifest,
    load_and_verify_stage1_checkpoint,
    run_stage1_head_walk_forward,
    save_stage1_checkpoint,
)


def test_o2o_targets_corporate_actions_delistings_and_security_history_boundaries():
    """Verify O2O 1d/5d handles splits, dividends, delistings, missing, and SHRCD boundaries."""
    dates = pd.date_range("2022-01-03", periods=15, freq="B")
    sids = np.array([1, 2, 3, 4, 5], dtype=np.int64)
    D, N = len(dates), len(sids)

    # Base: +1% intraday (open->close), +2% overnight (close->next open) every day
    op = np.full((D, N), 100.0, dtype=np.float64)
    cl = np.full((D, N), 101.0, dtype=np.float64)
    ret_reg = np.full((D, N), 1.02 * 1.01 - 1.0, dtype=np.float64)
    dlret = np.full((D, N), np.nan, dtype=np.float64)
    dl_mask = np.zeros((D, N), dtype=bool)
    valid_sec = np.ones((D, N), dtype=bool)

    # Stock 0 (col 0): massive +25% overnight jump BEFORE Open[3] + 4:1 split on day 4
    ret_reg[3, 0] = 1.25 * 1.01 - 1.0
    op[4:, 0] = 25.0
    cl[4:, 0] = 25.25  # +1% intraday after 4:1 split; ret_reg[4, 0] still 1.02*1.01 - 1

    # Stock 1 (col 1): 10% special cash dividend ex-div on day 4 (included in ret_reg[4, 1])
    # Suppose price drops 10% overnight on ex-div, but total ret_reg[4, 1] is 1.02*1.01 - 1
    op[4:, 1] = 90.0
    cl[4:, 1] = 90.90

    # Stock 2 (col 2): distressed delisting on day 5 with dlret = -0.60 after Close[5]
    dl_mask[5, 2] = True
    dlret[5, 2] = -0.60
    op[6:, 2] = np.nan
    cl[6:, 2] = np.nan
    ret_reg[6:, 2] = np.nan
    valid_sec[6:, 2] = False  # No security_history after delisting!

    # Stock 3 (col 3): ordinary missing open on day 5 (NOT delisted)
    op[5, 3] = np.nan

    # Stock 4 (col 4): converts to disallowed SHRCD=31 on day 5 (invalid security-history boundary!)
    valid_sec[5:, 4] = False

    ret_tot = ret_reg.copy()
    ret_tot[5, 2] = (1.0 + ret_reg[5, 2]) * (1.0 + dlret[5, 2]) - 1.0

    o2o = build_open_to_open_targets(
        full_dates=dates.to_numpy(dtype="datetime64[D]"),
        security_ids=sids,
        open_mat=op,
        close_mat=cl,
        ret_mat=ret_reg,
        ret_total_mat=ret_tot,
        dlret_mat=dlret,
        delist_mask=dl_mask,
        valid_security_mask=valid_sec,
        horizons=(1, 5),
    )

    y1 = o2o["raw_by_h"][1]
    y5 = o2o["raw_by_h"][5]
    tf5 = o2o["terminal_delist_flags"][5]
    bf5 = o2o["boundary_invalid_flags"][5]

    expected_1d = 1.01 * 1.02 - 1.0
    # 1. Stock 0 at t=3: MUST NOT include pre-entry +25% Close[2]->Open[3] jump,
    #    and split on t=4 preserves exact continuous Open[3]->Open[4] return!
    assert math.isclose(float(y1[3, 0]), expected_1d, rel_tol=1e-5)
    # 2. Stock 1 at t=3: ex-div on t=4 is preserved in total Open[3]->Open[4] return!
    assert math.isclose(float(y1[3, 1]), expected_1d, rel_tol=1e-5)
    # 3. Stock 2 (distressed delist on t=5): post-delisting valid_sec[6:]=False MUST NOT
    #    drop valid pre-delisting entry at t=3 (5d settles at t=5 with -60% dlret -> cash 0%)!
    exp_dl_5d = (1.01 * 1.02) * (1.01 * 1.02) * (1.01 * 0.40) - 1.0
    assert math.isclose(float(y5[3, 2]), exp_dl_5d, rel_tol=1e-5)
    assert bool(tf5[3, 2]) is True
    assert np.isnan(y1[6, 2])  # No fabricated post-delisting return
    # 4. Stock 3 (ordinary missing open on t=5): t=4 (1d) and t=3 (5d) MUST be NaN!
    assert np.isnan(y1[4, 3])
    assert np.isnan(y5[3, 3])
    # 5. Stock 4 (SHRCD invalid from t=5 onward, NOT delisted): t=4 (1d) & t=3 (5d) cross
    #    invalid security-history boundary and MUST be masked to NaN with boundary flag True!
    assert np.isnan(y1[4, 4])
    assert np.isnan(y5[3, 4])
    assert bool(bf5[3, 4]) is True


def test_o2o_sigma_prev_and_market_context_strictly_causal():
    """Perturbing features/prices on t >= cutoff produces 0.0 diff in M[<=cutoff] and sigma_prev[<=cutoff]."""
    rng = np.random.default_rng(7)
    T, N = 290, 30
    rt = rng.normal(0.0003, 0.015, size=(T, N)).astype(np.float32)
    adj = 50.0 * np.cumprod(1.0 + rt, axis=0).astype(np.float32)
    op = (adj * (1.0 + rng.normal(0.0, 0.002, size=(T, N)))).astype(np.float32)
    hi = (np.maximum(op, adj) * 1.01).astype(np.float32)
    lo = (np.minimum(op, adj) * 0.99).astype(np.float32)
    vo = rng.uniform(5e5, 2e6, size=(T, N)).astype(np.float32)
    cf = np.ones((T, N), dtype=np.float32)

    fd1, x1, _ = compute_34_stock_features(
        torch.from_numpy(op),
        torch.from_numpy(hi),
        torch.from_numpy(lo),
        torch.from_numpy(adj),
        torch.from_numpy(vo),
        torch.from_numpy(adj),
        torch.from_numpy(rt),
        cfacpr=torch.from_numpy(cf),
    )
    feats = list(fd1.keys())
    X1 = x1.numpy()
    mem = np.ones((T, N), dtype=bool)
    M1 = build_market_features(X1, mem, feats)
    _, sig1, _, _ = build_open_to_open_risk_targets(
        X1, {1: np.zeros((T, N), dtype=np.float32), 5: np.zeros((T, N), dtype=np.float32)}, feats
    )

    cutoff = 275
    rt2, adj2, op2, hi2, lo2 = rt.copy(), adj.copy(), op.copy(), hi.copy(), lo.copy()
    rt2[cutoff:] = 0.12
    op2[cutoff:] *= 1.5
    adj2[cutoff:] *= 1.5
    hi2[cutoff:] *= 1.6
    lo2[cutoff:] *= 1.4
    _, x2, _ = compute_34_stock_features(
        torch.from_numpy(op2),
        torch.from_numpy(hi2),
        torch.from_numpy(lo2),
        torch.from_numpy(adj2),
        torch.from_numpy(vo),
        torch.from_numpy(adj2),
        torch.from_numpy(rt2),
        cfacpr=torch.from_numpy(cf),
    )
    X2 = x2.numpy()
    M2 = build_market_features(X2, mem, feats)
    _, sig2, _, _ = build_open_to_open_risk_targets(
        X2, {1: np.zeros((T, N), dtype=np.float32), 5: np.zeros((T, N), dtype=np.float32)}, feats
    )

    # At decision date t = cutoff, signal uses <= Close[cutoff - 1]: M[<=cutoff] & sigma_prev[<=cutoff] invariant!
    np.testing.assert_allclose(M1[: cutoff + 1], M2[: cutoff + 1], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(
        np.nan_to_num(sig1[: cutoff + 1], nan=-999.0),
        np.nan_to_num(sig2[: cutoff + 1], nan=-999.0),
        atol=0.0,
        rtol=0.0,
    )


def test_walk_forward_folds_no_o2o_overlap_and_era_tags():
    """Verify O2O fold builder rejects horizon overlap and tags 2021-2024 as contaminated."""
    cal = pd.bdate_range("2005-01-03", "2024-12-31").to_numpy(dtype="datetime64[D]")
    dec_idx = np.arange(60, len(cal), dtype=np.int64)
    dcfg = DataConfig(start_date="2005-07-01", test_start="2011-01-01", test_end="2024-12-31", n_folds=14)
    tcfg = TrainConfig(val_days=250, embargo=5)

    folds_5d = build_and_verify_stage1_folds(
        dec_idx, cal, horizon=5, purge=6, data_cfg=dcfg, train_cfg=tcfg, run_mode="full_2011_2024"
    )
    assert len(folds_5d) == 14
    for f in folds_5d:
        assert int(f["train"][-1]) + 5 < int(f["val"][0])
        assert int(f["val"][-1]) + 5 < int(f["test"][0])

    govs = [f["governance_period"] for f in folds_5d]
    assert "dev_2011_2020" in govs
    assert "contaminated_diagnostic_2021_2024" in govs

    dev_only = build_and_verify_stage1_folds(
        dec_idx, cal, horizon=5, purge=6, data_cfg=dcfg, train_cfg=tcfg, run_mode="dev_2011_2020"
    )
    assert all(f["governance_period"] == "dev_2011_2020" for f in dev_only)

    # Insufficient purge for 5d Open-to-Open MUST raise ValueError
    with pytest.raises(ValueError, match="Open-to-Open label overlap"):
        build_and_verify_stage1_folds(
            dec_idx, cal, horizon=5, purge=2, data_cfg=dcfg, train_cfg=tcfg, run_mode="full_2011_2024"
        )


def test_stage1_end_to_end_cpu_stream_smoke_and_checkpoint_schema_guard(tmp_path: Path):
    """End-to-end synthetic smoke test across all 3 R6 heads + schema mismatch rejection."""
    rng = np.random.default_rng(42)
    D, N, K = 360, 40, 30
    cal = pd.bdate_range("2018-01-02", periods=D).to_numpy(dtype="datetime64[D]")
    act_ids = np.arange(1000, 1000 + N, dtype=np.int64)

    rt = rng.normal(0.0004, 0.015, size=(D, N)).astype(np.float32)
    adj = 100.0 * np.cumprod(1.0 + rt, axis=0).astype(np.float32)
    op = (adj * (1.0 + rng.normal(0.0, 0.002, size=(D, N)))).astype(np.float32)
    hi = (np.maximum(op, adj) * 1.008).astype(np.float32)
    lo = (np.minimum(op, adj) * 0.992).astype(np.float32)
    vo = rng.uniform(2e5, 4e6, size=(D, N)).astype(np.float32)
    cf = np.ones((D, N), dtype=np.float32)
    dl_m = np.zeros((D, N), dtype=bool)
    dlr = np.full((D, N), np.nan, dtype=np.float32)

    fd, x_t, _ = compute_34_stock_features(
        torch.from_numpy(op),
        torch.from_numpy(hi),
        torch.from_numpy(lo),
        torch.from_numpy(adj),
        torch.from_numpy(vo),
        torch.from_numpy(adj),
        torch.from_numpy(rt),
        cfacpr=torch.from_numpy(cf),
    )
    feats = list(fd.keys())
    o2o = build_open_to_open_targets(
        cal, act_ids, op, adj, rt, rt, dlr, dl_m, horizons=(1, 5)
    )
    slots = np.tile(np.arange(K, dtype=np.int32), (D, 1))
    dcfg = DataConfig(
        start_date=str(cal[60]),
        test_start=str(cal[310]),
        test_end=str(cal[-1]),
        n_folds=1,
        top_k=K,
        lookback=20,
        mkt_windows=(1, 5, 20),
    )
    mcfg = ModelConfig(hidden_dim=16, lstm_layers=1, tfm_layers=1, heads=2, dropout=0.1)
    tcfg = TrainConfig(
        seed=42, batch_dates=8, max_epochs=2, patience=2, val_days=30, embargo=2, min_stocks=10, train_subsample=K
    )

    manifests = {
        "feature_schema": build_feature_schema_manifest(feats, dcfg, D, N),
        "target_schema": build_target_schema_manifest(dcfg, target_audit=o2o["audit"]),
        "universe_schema": build_universe_manifest(dcfg, N, 0),
    }
    cache = {
        "calendar": cal,
        "active_ids": act_ids,
        "FEATURES": feats,
        "X_dense": x_t.numpy(),
        "Y_o2o_1d": o2o["raw_by_h"][1],
        "Y_o2o_5d": o2o["raw_by_h"][5],
        "slots": slots,
        "decision_indices": np.arange(260, D, dtype=np.int64),
        "schema_manifests": manifests,
    }

    ds = prepare_stage1_phase0_dataset(cache, data_cfg=dcfg, storage_device="cpu", min_cs_valid=10)
    assert ds.Xn_g.device.type == "cpu"
    assert ds.target_convention == "open_to_open"

    # Verify batch_sampler yields exact shape and finite tensors
    b0 = next(iter_batches(ds, ds.decision_indices[:8], batch_size=4, lookback=dcfg.lookback, batch_device="cpu"))
    assert b0["x"].shape == (4, K, dcfg.lookback, 34)
    assert b0["mkt"].shape == (4, 21)

    out_dir = tmp_path / "exp_out"
    ckpt_dir = out_dir / "checkpoints"
    for head in STAGE1_REQUIRED_HEADS:
        res = run_stage1_head_walk_forward(
            head_name=head,
            ds=ds,
            out_dir=out_dir,
            ckpt_dir=ckpt_dir,
            compute_device=torch.device("cpu"),
            data_cfg=dcfg,
            model_cfg=mcfg,
            train_cfg=tcfg,
            run_mode="smoke",
            resume=False,
        )
        assert res["prediction_stats"]["n_rows"] > 0

    # Verify checkpoint loads cleanly under matching hashes and FAILS loudly on mismatch
    ckpt_p = ckpt_dir / "model_risk_t5_fold_01_seed42.pt"
    model_loaded, payload = load_and_verify_stage1_checkpoint(
        ckpt_p,
        expected_feature_sha256=manifests["feature_schema"]["schema_sha256"],
        expected_target_sha256=manifests["target_schema"]["schema_sha256"],
        expected_universe_sha256=manifests["universe_schema"]["schema_sha256"],
    )
    assert payload["checkpoint_format"] == "stage1_phase0_o2o_v1"

    with pytest.raises(ValueError, match="target_schema_sha256 mismatch"):
        load_and_verify_stage1_checkpoint(
            ckpt_p,
            expected_feature_sha256=manifests["feature_schema"]["schema_sha256"],
            expected_target_sha256="deadbeef" * 8,
            expected_universe_sha256=manifests["universe_schema"]["schema_sha256"],
        )

    # Also verify legacy checkpoint format rejection
    legacy_p = tmp_path / "legacy_ckpt.pt"
    torch.save({"state_dict": model_loaded.state_dict()}, legacy_p)
    with pytest.raises(ValueError, match="Incompatible checkpoint format"):
        load_and_verify_stage1_checkpoint(
            legacy_p,
            expected_feature_sha256=manifests["feature_schema"]["schema_sha256"],
            expected_target_sha256=manifests["target_schema"]["schema_sha256"],
            expected_universe_sha256=manifests["universe_schema"]["schema_sha256"],
        )

    # Verify save_stage1_checkpoint helper returns valid 64-char sha256
    sha = save_stage1_checkpoint(
        model_loaded, tmp_path / "resaved.pt", mcfg, dcfg, manifests, {"test": True}
    )
    assert len(sha) == 64
