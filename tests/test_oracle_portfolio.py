"""The oracle `portfolio` and `cost_resilient` stages, the portfolio `units` cases and the qam role runs: what every
P3 parity test compares against (notes-p3 §9.1, §9.3)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
import yaml

from qam.common.runs import latest_done
from qam.model.predictor import PREDICTIONS_SCHEMA
from tests.oracle.parity import (
    BT_SERIES,
    PORTFOLIO_ROLES,
    ROLE_TARGETS,
    portfolio_unit_cases,
    run_units,
)

N_GROUPS = {  # notes-p3 §1.1: 87 ensembles (A 16 = 15 static + A9, B 20, D 16, E 7, F 4, G 24)
    "Method_A_Static": 15,
    "Method_A_5dRebal": 1,
    "Method_B_ScoreBlend": 20,
    "Method_D_RiskOpt": 10,
    "Method_D_ReturnRisk": 6,
    "Method_E_Dynamic": 7,
    "Method_F_Hierarchical": 4,
    "Method_G_RiskOverlay": 24,
}
G_PREFIXES = ["G_HierBest", "G_ERCOrtho", "G_ScoreBest", "G_DynBest"]


def _meta(out: Path) -> dict:
    return json.loads((out / "meta.json").read_text())


def _check_entries(npz: Path, names: list[str], shape: tuple[int, int], prefixes: tuple[str, ...]) -> None:
    with np.load(npz) as z:
        for name in names:
            w = z[f"W.{name}"]
            assert w.dtype == np.float64 and w.shape == shape, name
            for prefix in prefixes:
                for series in BT_SERIES:
                    s = z[f"{prefix}.{name}.{series}"]
                    assert s.dtype == np.float64 and s.shape == (shape[0],), (prefix, name, series)


def test_portfolio_stage_dumps(oracle_portfolio):
    out = oracle_portfolio("portfolio_wide").suite
    meta = _meta(out)
    bundle = pd.read_pickle(out / "bundle.pkl")
    T, N = len(bundle["dates"]), len(bundle["security_ids"])
    assert (T, N) == (meta["T"], meta["N"]) and T > 252
    for role in PORTFOLIO_ROLES:
        assert bundle["scores"][role].shape == (T, N) and bundle["scores"][role].dtypes.eq(np.float64).all()

    assert len(meta["candidates"]) == 24
    _check_entries(out / "candidates.npz", meta["candidates"], (T, N), ("bt",))
    ensembles = meta["ensembles"]
    assert len(ensembles) == 87
    groups = pd.Series([e["group"] for e in ensembles]).value_counts().to_dict()
    assert groups == N_GROUPS
    _check_entries(out / "ensembles.npz", [e["name"] for e in ensembles], (T, N), ("bt",))
    schedules = pd.read_pickle(out / "schedules.pkl")
    assert set(schedules) == {e["name"] for e in ensembles}
    assert sum(s is not None for s in schedules.values()) == sum(e["has_schedule"] for e in ensembles) > 0

    # The orthogonal core's size depends on the predictions (12 in the notes' setup, where risk_t5 had 1 seed); its
    # shape does not: sorted candidates, with every experiment represented (CO:142-147).
    ortho = meta["ortho_cols"]
    assert ortho == sorted(ortho) and set(ortho) <= set(meta["candidates"]) and len(ortho) < 24
    assert {c.split("__")[0] for c in ortho} == set(PORTFOLIO_ROLES)
    assert list(meta["picks"]) == G_PREFIXES
    assert meta["picks"]["G_ERCOrtho"] == "D2_ExpERC_LW_Ortho"
    names = {e["name"] for e in ensembles}
    assert all(meta["picks"][p] in names for p in G_PREFIXES)
    assert meta["flagship"] == "G_HierBest_G5_FullConstrainedOverlay"

    frames = pd.read_pickle(out / "frames.pkl")
    lb = frames["leaderboard"]
    assert len(lb) == 112 and lb["Net2_Sharpe"].is_monotonic_decreasing
    rows = frames["metrics_rows_unrounded"]
    rounded = frames["metrics_rows_rounded"]
    assert len(rows) == len(rounded) == 112
    assert list(rows["Strategy"]) == [*meta["candidates"], "Bench_EW_Russell1000", *(e["name"] for e in ensembles)]
    # The rounded rows are the ones v27 built its leaderboard from (BS:180-185).
    pd.testing.assert_frame_equal(
        rounded.sort_values("Net2_Sharpe", ascending=False).reset_index(drop=True), lb, check_exact=True
    )
    # Unrounded: the same rows before v27's builtin round(), so they differ from the rounded ones somewhere.
    assert [round(x, 3) for x in rows["Net2_Sharpe"]] == list(rounded["Net2_Sharpe"])
    assert (rows["Net2_Sharpe"] != rounded["Net2_Sharpe"]).any()
    for key in ("audit", "ablation", "method_b_table", "cost", "folds", "ff6", "sig"):
        assert isinstance(frames[key], pd.DataFrame) and len(frames[key]), key
    tables = pd.read_pickle(out / "tables.pkl")
    for name in ("tab08_master_leaderboard.csv", "tab08_sector_exposure.csv", "tab08_allocation_weights_summary.csv",
                 "tab10_ablation_study.csv", "sec3_audit_24_candidates_parity.csv"):  # fmt: skip
        assert name in tables, name

    exported = {meta["eval"][k] for k in ("best_overall", "best_hier", "best_dyn", "best_overlay")} | {"A1_EW_All24"}
    for name in exported:
        w = pl.read_parquet(out / "weights" / f"weights_{name}.parquet")
        assert w.columns == ["date", "security_id", "weight"] and w["weight"].dtype == pl.Float32, name


def test_cost_resilient_stage_dumps(oracle_portfolio):
    out = oracle_portfolio("portfolio_wide").cr
    meta = _meta(out)
    T, N = meta["T"], meta["N"]
    entries = meta["entries"]
    assert len(entries) == 59
    _check_entries(out / "entries.npz", [e["name"] for e in entries], (T, N), ("bt2", "bt5"))
    signals = pd.read_pickle(out / "signals.pkl")
    assert len(signals) == 22 and all(s.shape == (T, N) for s in signals.values())
    frames = pd.read_pickle(out / "frames.pkl")
    assert len(frames["leaderboard"]) == 59
    unrounded = frames["unrounded"]["leaderboard"]
    assert len(unrounded) == 59 and set(unrounded["Strategy"]) == {e["name"] for e in entries}
    tables = pd.read_pickle(out / "tables.pkl")
    for i in range(1, 8):
        assert any(name.startswith(f"tab0{i}_") for name in tables), i
    assert (out / "weights").is_dir() and len(list((out / "weights").glob("weights_*.parquet"))) == 6
    assert (out / "v7_cost_resilient_report.md").is_file()


def test_units_portfolio_cases_roundtrip(tmp_path):
    cases = portfolio_unit_cases()
    out = run_units(cases, workdir=tmp_path)
    for case in cases:
        assert out[case], f"case {case} returned nothing"

    sim, sim0 = out["sim_inception"], out["sim_full"]
    assert sim["bt.tc"][0] == 0 and sim0["bt.tc"][0] > 0
    assert sim["bt.impact"][0] == sim0["bt.impact"][0] > 0  # impact still charged on day 0 (SI:57)
    assert np.isnan(cases["renorm"]["pf_w"][2]).all() and (out["renorm"]["out"][1:3] == 0).all()  # one leg, all NaN
    nb = out["neutralize_few"]
    assert np.array_equal(nb["out"][0], cases["neutralize_few"]["pf_sc"][0], equal_nan=True)  # < 20 valid: unchanged

    assert not out["erc_infeasible"]["slsqp_success"].all()  # the SLSQP fallback ran
    assert not out["cvar_infeasible"]["lp_success"].all()  # LP failure -> MinVar fallback
    assert out["lw_one"]["out"].shape == (1, 1) and out["lw_short"]["out"].shape == (3, 3)

    tail = out["admm_tail"]["out"]
    few, flat = (int(cases["admm_tail"][k]) for k in ("meta_few_row", "meta_flat_row"))
    assert (tail[few] == 0).all() and np.abs(tail[few - 1]).sum() > 0  # n_act < 20: empty book
    proj = out["admm_proj"]["out"]
    assert (proj[int(cases["admm_proj"]["meta_few_row"])] == 0).all()  # n_act < 15: empty book
    assert flat > 0 and np.isfinite(tail[flat]).all()

    hieu = out["hieu_portfolio"]
    assert {"gross", "net", "traded", "agg.Sharpe", "yearly", "yearly_index", "yearly_columns"} <= set(hieu)
    assert {"w_rank", "w_norm11", "w_top10", "decayed", "w_decay"} <= set(out["hieu_schemes"])
    ortho = out["ortho_ties"]["out"]
    assert ortho.dtype.kind == "U" and len(ortho) >= 1


def test_crafted_exercises_edges(oracle_portfolio):
    oracle = oracle_portfolio("portfolio_crafted")
    craft = oracle.crafted
    bundle = pd.read_pickle(oracle.suite / "bundle.pkl")
    dates = set(bundle["dates"].strftime("%Y-%m-%d"))
    preds = {r: pl.read_parquet(oracle.qh / f"predictions_{r}.parquet") for r in PORTFOLIO_ROLES}

    # Dates with < 20 base-role rows exist in the predictions and are dropped from the bundle (BU:149-154).
    sparse = craft["sparse_base_dates"]
    counts = preds["raw_t1"].group_by("date").len()
    for d in sparse:
        n = counts.filter(pl.col("date") == pl.lit(d).str.to_date())["len"].item()
        assert n < 20 and d not in dates, d
    # Ids only in risk_t5 are dropped silently (BU:155, 172-181).
    only = craft["only_risk_t5_ids"]
    assert only and not set(only) & set(bundle["security_ids"].tolist())
    assert preds["risk_t5"].filter(pl.col("security_id").is_in(only)).height > 0
    for role in ("raw_t1", "risk_t1"):
        assert preds[role].filter(pl.col("security_id").is_in(only)).height == 0
    # An id whose only base row is on a dropped date is still a bundle column (ids over every raw_t1 date, BU:155).
    lone = craft["sparse_only_base_id"]
    lone_dates = preds["raw_t1"].filter(pl.col("security_id") == lone)["date"].cast(pl.String).to_list()
    assert lone_dates == [sparse[0]] and lone in set(bundle["security_ids"].tolist())
    assert bundle["ret1d_df"][lone].isna().all() and bundle["scores"]["risk_t1"][lone].notna().any()

    # Rows with a NaN score or label are dropped before the scatter (BU:139-147), on kept dates too.
    keys = ["date", "security_id"]
    usable = {
        r: p.filter(pl.col("score").is_not_nan() & pl.col("label").is_not_nan()).select(keys)
        for r, p in preds.items()
    }
    in_bundle = pl.col("date").cast(pl.String).is_in(sorted(dates)) & pl.col("security_id").is_in(
        bundle["security_ids"].tolist()
    )
    for role, column in (("raw_t1", "label"), ("risk_t1", "score")):
        nan_rows = preds[role].filter(pl.col(column).is_nan() & in_bundle)
        assert nan_rows.height > 0, role
        for day, sid in nan_rows.select(keys).iter_rows():
            assert np.isnan(bundle["scores"][role].at[pd.Timestamp(day), sid]), (role, day, sid)
    # Other roles have (date, id) rows on bundle cells that raw_t1 lacks: scored there, but no return (NaN).
    for role in ("risk_t1", "risk_t5"):
        extra = usable[role].filter(in_bundle).join(usable["raw_t1"], on=keys, how="anti")
        assert extra.height > 0, role
        day, sid = extra.row(0)
        assert np.isnan(bundle["ret1d_df"].at[pd.Timestamp(day), sid])
        assert np.isfinite(bundle["scores"][role].at[pd.Timestamp(day), sid])

    # A role with < 20 names on a kept date: the ADMM tail solver sells the whole book that day (CRO:223-224).
    meta = _meta(oracle.cr)
    idx = [bundle["dates"].get_loc(pd.Timestamp(d)) for d in craft["starved"]["dates"]]
    assert all(i >= 252 for i in idx)
    with np.load(oracle.cr / "entries.npz") as z:
        hit = [
            e["name"]
            for e in meta["entries"]
            if any(not z[f"W.{e['name']}"][i].any() and z[f"W.{e['name']}"][i - 1].any() for i in idx)
        ]
    assert "P3A_SLV_r5_L1_3bp" in hit, hit


@pytest.mark.parametrize("config_id", ["portfolio_crafted", "portfolio_wide"])
def test_qam_role_runs_are_valid(qam_role_runs, oracle_portfolio, monkeypatch, config_id):
    rr = qam_role_runs(config_id)
    qh = oracle_portfolio(config_id).qh
    rr.env(monkeypatch)
    docs, periods = {}, {}
    for role in PORTFOLIO_ROLES:
        run = latest_done("train", rr.experiments[role])
        assert run == rr.runs[role]
        meta = json.loads((run / "meta.json").read_text())
        assert meta["status"] == "done" and meta["task"] == "train"
        assert meta["data"]["data_run"] == rr.data_runs[role]
        periods[role] = meta["data"]["period"]
        docs[role] = json.loads((run / "model.json").read_text())
        assert docs[role]["period"] == periods[role] and docs[role]["data_run_id"] == rr.data_runs[role]
        assert docs[role]["runtime"]["device"] == "cpu"
        assert docs[role]["tables"] == {k: meta["data"][k] for k in ("features", "targets")}
        resolved = yaml.safe_load((run / "experiment.resolved.yaml").read_text())
        assert resolved["training"]["target"] == ROLE_TARGETS[role]
        preds = pl.read_parquet(run / "predictions.parquet")
        assert preds.schema == pl.Schema(PREDICTIONS_SCHEMA)
        assert preds.equals(pl.read_parquet(qh / f"predictions_{role}.parquet"))
        assert (run / "gate_alpha.parquet").is_file() == (qh / f"gate_alpha_{role}.parquet").is_file()
        # Every prediction lies in the test block model.json gives its fold (qam's folds on this data run).
        blocks = preds.group_by("fold").agg(pl.col("date").min().alias("first"), pl.col("date").max().alias("last"))
        assert set(blocks["fold"]) == set(docs[role]["fold_dates"])
        for fold, first, last in blocks.iter_rows():
            test = docs[role]["fold_dates"][fold]["test"]
            assert test["first"] <= first.isoformat() and last.isoformat() <= test["last"], (role, fold)
    assert len({json.dumps(d["tables"], sort_keys=True) for d in docs.values()}) == 1
    assert len({json.dumps(p, sort_keys=True) for p in periods.values()}) == 1


def test_copy_outputs_requires_source(tmp_path):
    from tests.oracle.driver import _copy_outputs

    with pytest.raises(FileNotFoundError, match="missing"):
        _copy_outputs(tmp_path / "absent", tmp_path / "dst")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "w.parquet").write_bytes(b"x")
    _copy_outputs(tmp_path / "src", tmp_path / "dst")
    assert (tmp_path / "dst" / "w.parquet").read_bytes() == b"x"
