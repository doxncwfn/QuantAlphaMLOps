import datetime as dt
import shutil

import duckdb
import numpy as np
import polars as pl
import pytest
import torch

from qam import cli
from qam.common.config import load_experiment
from qam.common.types import Batch, ModelInputs, Prices
from qam.data_processing.prices import load_russell_pit
from qam.data_processing.universe import select as select_universe
from qam.model.architectures.base import Model
from qam.model.architectures.hybrid_lstm_peer_graph import (
    HybridLstmPeerGraph,
    build_causal_peer_mask,
)
from qam.model.dataloader import decision_rows, walk_forward_folds
from qam.model.experiment import ModelExperiment


def test_hybrid_lstm_peer_graph_forward_and_masking():
    B, K, L, F, M = 2, 16, 10, 6, 4
    inputs = ModelInputs(n_features=F, market_dims=M, lookback=L)
    model = HybridLstmPeerGraph(inputs, hidden=16, heads=4, lstm_layers=1, tfm_layers=1, k_corr=4)

    mask = torch.ones((B, K), dtype=torch.bool)
    mask[0, -3:] = False
    mask[1, -1:] = False

    batch = Batch(
        x=torch.randn(B, K, L, F),
        market=torch.randn(B, M),
        mask=mask,
        rows=torch.arange(B, dtype=torch.long),
        cols=torch.arange(K, dtype=torch.long).unsqueeze(0).expand(B, K),
        sectors=torch.zeros((B, K), dtype=torch.long),
    )

    scores = model(batch)
    assert scores.shape == (B, K)
    assert torch.isfinite(scores).all()
    assert (scores[~mask] == 0.0).all()

    fw = model.feature_weights(batch)
    assert fw.shape == (B, F)
    assert torch.allclose(fw.sum(dim=-1), torch.full((B,), float(F)), atol=1e-4)

    assert model.last_peer_entropy is not None
    assert 0.0 <= float(model.last_peer_entropy.detach()) <= 1.0

    (scores.sum() - model.entropy_reg_lambda * model.last_peer_entropy).backward()
    assert model.gate.weight.grad is not None


def test_build_causal_peer_mask_sectors_and_empty_row():
    B, K, L = 1, 6, 8
    ret = torch.randn(B, K, L)
    sectors = torch.tensor([[0, 0, 1, 1, 2, -1]])
    mask = torch.tensor([[True, True, True, True, False, False]])
    pm = build_causal_peer_mask(ret, sectors, mask, k_corr=1, k_sec=1)
    assert pm.shape == (B, K, K)
    assert pm[0, 0, 0].item() is True
    assert not pm[0, :4, 4:].any()


def test_variant_registered():
    assert Model._registry["hybrid_lstm_peer_graph"] is HybridLstmPeerGraph


def test_load_russell_pit_june_reconstitution(tmp_path):
    wh = tmp_path / "wh.duckdb"
    con = duckdb.connect(str(wh))
    con.execute("CREATE SCHEMA silver")
    con.execute("CREATE TABLE silver.russell (year INT, security_id BIGINT)")
    con.execute("INSERT INTO silver.russell VALUES (2020, 10), (2021, 20)")
    con.close()

    cal = np.array(["2020-06-30", "2020-07-01", "2021-06-30", "2021-07-01"], dtype="datetime64[D]")
    ids = np.array([10, 20], dtype=np.int64)
    pit = load_russell_pit(wh, cal, ids)
    expected = np.array(
        [
            [False, False],  # before 2020-07-01
            [True, False],   # 2020-07-01 -> year 2020
            [True, False],   # 2021-06-30 -> year 2020
            [False, True],   # 2021-07-01 -> year 2021
        ],
        dtype=bool,
    )
    assert np.array_equal(pit, expected)


def test_universe_select_russell_pit_excludes_non_members():
    cal = np.array(
        [np.datetime64("2020-06-29") + np.timedelta64(i, "D") for i in range(40)],
        dtype="datetime64[D]",
    )
    ids = np.array([1, 2], dtype=np.int64)
    D, N = len(cal), len(ids)
    close = np.full((D, N), 10.0, dtype=np.float32)
    volume = np.full((D, N), 100.0, dtype=np.float32)
    volume[:, 1] = 1000.0  # id 2 has higher dv, but is NOT in russell_pit
    prices = Prices(calendar=cal, ids=ids, fields={"close": close, "volume": volume})
    in_pit = np.zeros((D, N), dtype=bool)
    in_pit[:, 0] = True

    u = select_universe(
        prices,
        first_idx=10,
        last_idx=39,
        top_k=1,
        buffer=0.0,
        refresh_days=60,
        dv_window=5,
        history_window=10,
        burn_in_rows=0,
        russell_pit=True,
        in_russell_pit=in_pit,
    )
    assert list(u.ids) == [1]


def test_walk_forward_folds_explicit_windows():
    cal = np.array(
        [np.datetime64("2020-01-01") + np.timedelta64(i, "D") for i in range(30)],
        dtype="datetime64[D]",
    )
    rows = np.arange(len(cal), dtype=np.int64)
    folds = walk_forward_folds(
        rows,
        cal,
        test_start=dt.date(2020, 1, 20),
        test_end=dt.date(2020, 1, 30),
        n_folds=2,
        purge=1,
        embargo=1,
        val_days=3,
        fold_windows=[
            (dt.date(2020, 1, 20), dt.date(2020, 1, 24)),
            (dt.date(2020, 1, 25), dt.date(2020, 1, 30)),
        ],
    )
    assert len(folds) == 2
    assert str(cal[folds[0].test[0]]) == "2020-01-20"
    assert str(cal[folds[0].test[-1]]) == "2020-01-24"
    assert str(cal[folds[1].test[0]]) == "2020-01-25"
    assert str(cal[folds[1].test[-1]]) == "2020-01-30"


def test_v28_experiment_yamls_load():
    for name in ("v28_raw_t1", "v28_risk_t1", "v28_risk_t5"):
        exp, _ = load_experiment("train", name, ModelExperiment)
        assert exp.data.universe.russell_pit is True
        assert exp.architecture.name == "hybrid_lstm_peer_graph"
        assert exp.splits is not None and len(exp.splits.fold_windows or []) == 9


def test_decision_rows_russell_pit_excludes_burnin_and_high_missing():
    D, K, N, L = 12, 25, 25, 4
    slots = np.full((D, K), -1, dtype=np.int32)
    slots[3:, :] = np.arange(K, dtype=np.int32)
    bad_cs = np.zeros((D + 1, N), dtype=np.int32)
    # Row 9 has >2 missing for all stocks in window [6..9]
    bad_cs[9:, :] = 3
    rows = decision_rows(slots, L, bad_cs=bad_cs, max_missing=2, min_stocks=20)
    # Rows 3..6 fail active_ok_cs (need L=4 active days before t, so t>=7); rows 9..11 fail miss<=2
    assert list(rows) == [7, 8]


def test_v28_cli_data_and_train_end_to_end(tmp_path, synth_warehouse_wide):
    from tests.qam_model_env import set_env, write_experiment

    wh = tmp_path / "wh_v28.duckdb"
    shutil.copy2(synth_warehouse_wide, wh)
    con = duckdb.connect(str(wh))
    con.execute("CREATE TABLE silver.russell (year INT, security_id BIGINT)")
    # Keep first 110 security_ids in silver.russell and exclude the rest
    allowed = [
        r[0]
        for r in con.sql("SELECT DISTINCT security_id FROM silver.v_prices ORDER BY security_id LIMIT 110").fetchall()
    ]
    max_allowed = max(allowed)
    con.execute(
        f"""
        INSERT INTO silver.russell
        SELECT y.year, s.security_id
        FROM (VALUES (2015), (2016), (2017), (2018)) AS y(year),
             (SELECT DISTINCT security_id FROM silver.v_prices WHERE security_id <= {max_allowed}) AS s
        """
    )
    con.close()

    exp_cfg = {
        "data": {
            "period": {"start": "2016-07-01", "end": "2019-03-21"},
            "universe": {
                "top_k": 80,
                "buffer": 0.10,
                "refresh_days": 60,
                "dv_window": 20,
                "history_window": 30,
                "burn_in_rows": 0,
                "russell_pit": True,
            },
            "features": {"name": "v27_f34_pit"},
            "market_state": {"name": "v27_mkt7", "params": {"windows": [1, 5, 20, 60]}},
            "normalizer": {"name": "rankgauss_mid"},
        },
        "inputs": {"lookback": 60, "max_missing": 2},
        "splits": {
            "test_start": "2018-07-01",
            "n_folds": 1,
            "val_days": 60,
            "embargo": 5,
            "fold_windows": [["2018-07-01", "2019-03-21"]],
        },
        "architecture": {
            "name": "hybrid_lstm_peer_graph",
            "params": {
                "hidden": 16,
                "lstm_layers": 1,
                "tfm_layers": 1,
                "heads": 4,
                "dropout": 0.1,
                "gate_temp": 5.0,
                "log_ret_idx": 0,
                "k_corr": 10,
                "k_sec": 10,
                "qk_logit_scale_init": 6.0,
                "entropy_reg_lambda": 0.005,
            },
        },
        "loss": {"name": "soft_rank_spearman", "params": {"tau": 0.1}},
        "selection": {"name": "ic_plus_tail", "params": {"tail_q": 0.05, "lam": 0.5}},
        "calibration": {"name": "cs_zscore"},
        "training": {
            "target": "raw_1d",
            "seed": 42,
            "n_seeds": 1,
            "max_epochs": 1,
            "patience": 1,
            "lr": 3.0e-4,
            "weight_decay": 1.0e-4,
            "grad_clip": 1.0,
            "batch_dates": 16,
            "shuffle": True,
            "subsample_stocks": 80,
            "time_decay_halflife": 1500,
        },
        "evaluation": {"target": "raw_1d", "tail_q": 0.05},
    }

    root = tmp_path / "qam_root"
    root.mkdir()
    with pytest.MonkeyPatch.context() as mp:
        exp_dir = set_env(mp, root, wh)
        write_experiment(exp_dir, "v28_e2e", exp_cfg)
        mp.setenv("QAM_DEVICE", "cpu")
        mp.setenv("QAM_THREADS", "1")
        assert cli.main(["data", "v28_e2e"]) == 0
        assert cli.main(["train", "v28_e2e"]) == 0

    (train_run,) = (root / "runs" / "train").iterdir()
    preds = pl.read_parquet(train_run / "predictions.parquet")
    assert preds.height > 0
    assert preds["security_id"].max() <= max_allowed
    hist = pl.read_parquet(train_run / "history.parquet")
    assert hist.height == 1
    assert np.isfinite(hist["train_loss"][0])
