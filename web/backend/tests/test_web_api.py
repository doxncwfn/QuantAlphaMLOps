"""Unit and API tests for the QuantAlphaMLOps web backend on synthetic fixtures only."""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import polars as pl
import pytest
from fastapi.testclient import TestClient

from web.backend import analytics, playground
from web.backend.app import create_app
from web.backend.schemas import AllocationSpec, OverlaySpec, PlaygroundMemberSpec
from web.backend.sources import SourceRegistry
from web.backend.warehouse import WarehouseReader


def _make_synth_env(tmp_path: Path) -> tuple[WarehouseReader, SourceRegistry]:
    """Create a self-contained synthetic DuckDB warehouse + v27_fixed-shaped outputs."""
    wh_path = tmp_path / "synth.duckdb"
    dates = pd.bdate_range("2018-01-02", periods=360)
    sids = [10001 + i for i in range(30)]
    rng = np.random.default_rng(7)

    price_rows = []
    for idx, sid in enumerate(sids):
        px = 100.0
        for d_i, dt in enumerate(dates):
            r = float(rng.normal(0.0004, 0.018))
            px = max(2.0, px * (1.0 + r))
            # Introduce a synthetic 2-for-1 split on security 10001 at bar 200 to test split adjustment
            split_fac = 2.0 if (sid == 10001 and d_i < 200) else 1.0
            raw_c = px * split_fac
            raw_o = raw_c * (1.0 + float(rng.normal(0.0, 0.004)))
            raw_h = max(raw_o, raw_c) * 1.008
            raw_l = min(raw_o, raw_c) * 0.992
            price_rows.append((sid, dt.date(), raw_o, raw_h, raw_l, raw_c, px, 1_000_000.0 + idx * 1000.0, r))

    sec_rows = [
        (sid, dates[0].date(), dates[-1].date(), f"STK{i:02d}", f"Synth Corp {i}", str(3570 if i % 2 == 0 else 6020))
        for i, sid in enumerate(sids)
    ]
    ff6_rows = [
        (
            dt.date(),
            float(rng.normal(0.0003, 0.011)),
            float(rng.normal(0.0, 0.005)),
            float(rng.normal(0.0, 0.005)),
            float(rng.normal(0.0, 0.004)),
            float(rng.normal(0.0, 0.004)),
            float(rng.normal(0.0001, 0.007)),
            0.00005,
        )
        for dt in dates
    ]

    with duckdb.connect(str(wh_path)) as con:
        con.execute("CREATE SCHEMA silver")
        con.execute(
            """
            CREATE TABLE silver.v_prices (
                security_id BIGINT, date DATE, open DOUBLE, high DOUBLE, low DOUBLE,
                close DOUBLE, adj_close DOUBLE, volume DOUBLE, ret_total DOUBLE
            )
            """
        )
        con.executemany("INSERT INTO silver.v_prices VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", price_rows)
        con.execute(
            """
            CREATE TABLE silver.security_history (
                security_id BIGINT, valid_from DATE, valid_to DATE,
                ticker VARCHAR, comnam VARCHAR, siccd VARCHAR
            )
            """
        )
        con.executemany("INSERT INTO silver.security_history VALUES (?, ?, ?, ?, ?, ?)", sec_rows)
        con.execute(
            """
            CREATE TABLE silver.market_factor (
                date DATE, mktrf DOUBLE, smb DOUBLE, hml DOUBLE,
                rmw DOUBLE, cma DOUBLE, umd DOUBLE, rf DOUBLE
            )
            """
        )
        con.executemany("INSERT INTO silver.market_factor VALUES (?, ?, ?, ?, ?, ?, ?, ?)", ff6_rows)

    # Synthetic outputs/v27_fixed layout
    out_dir = tmp_path / "outputs" / "v27_fixed"
    w_dir = out_dir / "cost_resilient" / "weights"
    w_dir.mkdir(parents=True)

    pred_dates = dates[80:]
    pred_records = []
    w_records = []
    for dt in pred_dates:
        sc = rng.normal(0.0, 1.0, size=len(sids))
        # Positive noisy correlation between score and label
        lb = 0.003 * sc + rng.normal(0.0, 0.015, size=len(sids))
        order = np.argsort(sc)
        long_set = set(sids[i] for i in order[-5:])
        short_set = set(sids[i] for i in order[:5])
        for sid, s_val, y_val in zip(sids, sc, lb):
            pred_records.append((dt, sid, float(s_val), float(y_val), "fold_01"))
            if sid in long_set:
                w_records.append((dt, sid, 0.2))
            elif sid in short_set:
                w_records.append((dt, sid, -0.2))

    pd.DataFrame(pred_records, columns=["date", "security_id", "score", "label", "fold"]).to_parquet(
        out_dir / "predictions_raw_t1.parquet", index=False
    )
    pd.DataFrame(w_records, columns=["date", "security_id", "weight"]).to_parquet(
        w_dir / "weights_TEST_SLEEVE.parquet", index=False
    )

    # Synthetic gate_alpha (34 features summing to 34.0 per date)
    all_feats = [f for feats in analytics.FEATURE_CLUSTERS.values() for f in feats]
    logits = rng.normal(0.0, 0.25, size=(len(pred_dates), len(all_feats)))
    ex = np.exp(logits)
    alpha = len(all_feats) * ex / ex.sum(axis=1, keepdims=True)
    pd.DataFrame(alpha, index=pred_dates, columns=all_feats).rename_axis("date").to_parquet(
        out_dir / "gate_alpha_raw_t1.parquet"
    )

    # Clear module caches between tests
    analytics._IC_CACHE.clear()
    analytics._SLEEVE_PNL_CACHE.clear()
    analytics._DENSE_PANEL_CACHE.clear()
    analytics._REGIME_CACHE.clear()
    playground.clear_playground_caches()

    return WarehouseReader(wh_path), SourceRegistry(repo_root=tmp_path, runs_root=tmp_path / "runs")


def test_causal_regimes_no_lookahead() -> None:
    dates = pd.bdate_range("2018-01-02", periods=350)
    rng = np.random.default_rng(42)
    ff6 = pd.DataFrame(
        {
            "date": dates,
            "mktrf": rng.normal(0.0003, 0.01, len(dates)),
            "umd": rng.normal(0.0, 0.006, len(dates)),
        }
    )
    ff6_pert = ff6.copy()
    cut = 300
    ff6_pert.loc[cut:, "mktrf"] = -0.15  # Extreme future crash starting at t0 = cut
    ff6_pert.loc[cut:, "umd"] = 0.25

    r1 = analytics.classify_causal_regimes(ff6, min_expanding_days=100)
    r2 = analytics.classify_causal_regimes(ff6_pert, min_expanding_days=100)

    cols = [
        "Bull", "Bear", "Calm_Bull", "Stress_Bear", "Vol_Low", "Vol_High",
        "Vol_Extreme_Top10", "Mom_Pos", "Mom_Neg", "Mom_Crash", "regime_label",
    ]
    # Strictly causal: rows <= cut (decision date cut only uses data <= cut - 1) must be identical!
    pd.testing.assert_frame_equal(r1.iloc[: cut + 1][cols], r2.iloc[: cut + 1][cols])


def test_split_adjustment_removes_cliff(tmp_path: Path) -> None:
    wh, _ = _make_synth_env(tmp_path)
    adj_df = wh.get_stock_ohlcv(10001, adjusted=True)
    raw_df = wh.get_stock_ohlcv(10001, adjusted=False)
    # Raw close has a ~50% cliff at index 200; adjusted close stays smooth.
    raw_jump = abs(raw_df["close"].iloc[200] / raw_df["close"].iloc[199] - 1.0)
    adj_jump = abs(adj_df["close"].iloc[200] / adj_df["close"].iloc[199] - 1.0)
    assert raw_jump > 0.35
    assert adj_jump < 0.12
    assert (adj_df["high"] >= adj_df["close"]).all()
    assert (adj_df["low"] <= adj_df["close"]).all()


def test_full_api_contract(tmp_path: Path) -> None:
    wh, reg = _make_synth_env(tmp_path)
    client = TestClient(create_app(warehouse=wh, registry=reg))

    # Health & sources
    assert client.get("/api/health").json()["status"] == "ok"
    sources = client.get("/api/sources").json()["sources"]
    assert len(sources) == 1 and sources[0]["id"] == "v27_fixed"

    # Tab 1: Stock search & candlestick chart
    res_s = client.get("/api/stocks/search?q=STK00").json()["items"]
    assert res_s[0]["security_id"] == 10001
    ch = client.get("/api/stocks/10001/chart?source=v27_fixed&role=raw_t1&sleeve=TEST_SLEEVE").json()
    assert len(ch["bars"]) == 360
    assert ch["stats"]["n_bars"] == 360

    # Tab 2: Synchronized Strategy Lab timeseries
    ts = client.get("/api/lab/timeseries?source=v27_fixed&sleeve=TEST_SLEEVE&role=raw_t1&window=63").json()
    n = len(ts["dates"])
    assert n > 200
    assert len(ts["nav_net5"]) == n
    assert len(ts["sharpe_net5"]) == n
    assert len(ts["dd_net5"]) == n
    assert len(ts["ic_daily"]) == n
    assert len(ts["turn_1way"]) == n

    # Tab 3: Daily Ranking Paths (default 63d + explicit 126d / 252d trading-day windows)
    rp = client.get("/api/rankings/paths?source=v27_fixed&role=raw_t1&top_k=4&bot_k=4").json()
    assert len(rp["series"]) == 8
    assert len(rp["dates"]) == 63
    assert any(x is not None for x in rp["series"][0]["pred_rank"])
    assert any(x is not None for x in rp["series"][0]["score"])
    rp126 = client.get("/api/rankings/paths?source=v27_fixed&role=raw_t1&days=126&top_k=4&bot_k=4").json()
    assert len(rp126["dates"]) == 126
    rp252 = client.get("/api/rankings/paths?source=v27_fixed&role=raw_t1&days=252&top_k=4&bot_k=4").json()
    assert len(rp252["dates"]) == 252

    # Tab 4: 3D Day Box anchored at date t
    target = rp["dates"][-10]
    box = client.get(f"/api/box3d?source=v27_fixed&role=raw_t1&date={target}&top_k=5&bot_k=5&lookback=40&horizon=5").json()
    assert box["resolved_date"] == target
    assert len(box["slices"]) == 10
    # Base close at t-1 must rebase to 0.0%
    dec_x = box["decision_x_index"]
    c_prev = [c for c in box["slices"][0]["candles"] if c[0] == dec_x - 1][0]
    assert abs(c_prev[4]) < 1e-2

    # Tab 5: Signal & Gate Alpha by Regime
    sig = client.get("/api/diagnostics/signal?source=v27_fixed&role=raw_t1").json()
    assert len(sig["deciles"]) == 10
    gate = client.get("/api/diagnostics/gate-alpha?source=v27_fixed&role=raw_t1").json()
    assert gate["available"] is True
    assert len(gate["features"]) == 34
    assert len(gate["clusters"]) == 5

    # Tab 7: What-If Sandbox
    sb = client.post(
        "/api/sandbox/simulate",
        json={"source": "v27_fixed", "mode": "signal_builder", "role": "raw_t1", "top_q": 0.15, "hold_days": 3, "cost_bps": 8.0},
    )
    assert sb.status_code == 200
    body = sb.json()
    assert len(body["nav_baseline"]) == len(body["nav_whatif"]) > 200

    # Tab 4 custom_only & exclude_ids
    box_c = client.get(f"/api/box3d?source=v27_fixed&role=raw_t1&date={target}&custom_only=true&pin_ids=10001,10002").json()
    assert [s["security_id"] for s in box_c["slices"]] == [10001, 10002]

    # Tab 8: Sleeves & Tranches
    st = client.get("/api/sleeves/tranches?source=v27_fixed&role=raw_t1").json()
    assert len(st["tranche_sweep"]) == 5
    assert st["tranche_sweep"][-1]["turn_reduction_pct"] > 0

    # Tab 9: Strategy Playground catalog + mixed weight/rule/Method-B ensemble
    cat = client.get("/api/playground/catalog").json()
    assert len(cat["allocators"]) == 8
    pg = client.post(
        "/api/playground/run",
        json={
            "name": "Mixed Test Ensemble",
            "base_source": "v27_fixed",
            "members": [
                {"id": "w1", "kind": "weight_sleeve", "source": "v27_fixed", "sleeve": "TEST_SLEEVE"},
                {"id": "r1", "kind": "rule_sleeve", "source": "v27_fixed", "role": "raw_t1", "rule": "top10_HOLD5", "hold_days": 3},
                {
                    "id": "b1",
                    "kind": "score_blend",
                    "source": "v27_fixed",
                    "norm": "rank",
                    "blend_roles": [{"source": "v27_fixed", "role": "raw_t1", "weight": 1.0}],
                    "rule": "top10_Buf10_20",
                },
            ],
            "allocation": {"method": "erc", "warmup": 60, "rebal_freq": 21, "purge": 6, "w_max": 0.60},
            "overlay": {"exec_mode": "l1_band", "band_bps": 10.0, "vol_target_enabled": True, "dd_brake_enabled": True},
            "cost_bps": 5.0,
            "oos_only": True,
        },
    )
    assert pg.status_code == 200, pg.text
    pbody = pg.json()
    assert len(pbody["constituents"]) == 3
    assert len(pbody["nav_ens"]) == len(pbody["nav_ew"]) > 100
    assert pbody["netting"]["netted_1way_pct"] <= pbody["netting"]["unnetted_1way_pct"] + 1e-6

    # Peer Influence: graceful empty fallback when peer_influence_raw_t1.parquet absent
    pi_miss = client.get("/api/diagnostics/peer-influence?source=v27_fixed&role=raw_t1&security_id=10001")
    assert pi_miss.status_code == 200
    assert pi_miss.json()["available"] is False

    # Peer Influence: synthetic outputs/v27_refined with sorted peer_influence + peer_meta
    v27r = tmp_path / "outputs" / "v27_refined"
    v27r.mkdir(parents=True, exist_ok=True)
    (v27r / "predictions_raw_t1.parquet").write_bytes((tmp_path / "outputs" / "v27_fixed" / "predictions_raw_t1.parquet").read_bytes())
    pred_dates = sorted(pl.read_parquet(v27r / "predictions_raw_t1.parquet")["date"].unique().to_list())
    rng_p = np.random.default_rng(99)
    p_rows, m_rows = [], []
    for d in pred_dates:
        m_rows.append({"target_id": 10001, "date": d, "self_attn": 0.14, "attn_entropy": 2.15, "peer_infl_sum": 0.08})
        for j, pid in enumerate(range(10002, 10012)):
            w = float(0.08 / (j + 1))
            infl = float((1 if j % 2 == 0 else -1) * w * (0.5 + rng_p.random()))
            p_rows.append({"target_id": 10001, "date": d, "peer_id": pid, "attn_l2": w, "attn_rollout": w * 1.1, "signed_infl": infl})
    pl.DataFrame(p_rows).sort(["target_id", "date"]).write_parquet(v27r / "peer_influence_raw_t1.parquet")
    pl.DataFrame(m_rows).sort(["target_id", "date"]).write_parquet(v27r / "peer_meta_raw_t1.parquet")
    reg.refresh()

    pi_ok = client.get("/api/diagnostics/peer-influence?source=v27_refined&role=raw_t1&security_id=10001&days=120&top_k=8")
    assert pi_ok.status_code == 200
    pib = pi_ok.json()
    assert pib["available"] is True and pib["empty"] is False
    assert pib["n_days"] == 120
    assert len(pib["peers"]) == 8
    assert len(pib["pos_peers"]) > 0 and len(pib["neg_peers"]) > 0
    assert len(pib["sectors"]) > 0
    assert len(pib["timeline"]["dates"]) == 120
    assert any(p["ret_corr"] is not None for p in pib["peers"])
    # Regime filter narrows active days cleanly
    pi_reg = client.get("/api/diagnostics/peer-influence?source=v27_refined&role=raw_t1&security_id=10001&days=500&regime=Bull")
    assert pi_reg.status_code == 200 and pi_reg.json()["available"] is True


def test_playground_allocation_and_overlays_no_lookahead() -> None:
    dates = pd.bdate_range("2019-01-02", periods=220)
    rng = np.random.default_rng(123)
    R_cand = pd.DataFrame(rng.normal(0.0005, 0.01, size=(len(dates), 3)), index=dates, columns=["a", "b", "c"])
    R_pert = R_cand.copy()
    cut = 160
    R_pert.iloc[cut:] = -0.12  # Severe future shock starting at t0 = cut

    members = [
        PlaygroundMemberSpec(id="a", kind="weight_sleeve", sleeve="a"),
        PlaygroundMemberSpec(id="b", kind="weight_sleeve", sleeve="b"),
        PlaygroundMemberSpec(id="c", kind="weight_sleeve", sleeve="c"),
    ]
    alloc = AllocationSpec(method="erc", warmup=60, rebal_freq=21, purge=6, w_max=0.60)
    s1 = playground.build_allocation_schedule(R_cand, dates, members, alloc)
    s2 = playground.build_allocation_schedule(R_pert, dates, members, alloc)
    pd.testing.assert_frame_equal(s1.iloc[: cut + 1], s2.iloc[: cut + 1])

    # Causal lag-1 Method G overlays must also be strictly invariant up to cut
    W = rng.normal(0.0, 0.02, size=(len(dates), 10))
    ret1 = rng.normal(0.0003, 0.015, size=(len(dates), 10))
    ret2 = ret1.copy()
    ret2[cut:] = -0.25
    ov = OverlaySpec(exec_mode="l1_band", band_bps=15.0, vol_target_enabled=True, dd_brake_enabled=True)
    W1 = playground.apply_causal_overlays(W, ret1, ov)
    W2 = playground.apply_causal_overlays(W, ret2, ov)
    np.testing.assert_array_equal(W1[: cut + 1], W2[: cut + 1])
