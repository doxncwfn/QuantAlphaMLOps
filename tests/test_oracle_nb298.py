"""The frozen "v27 fixed" notebook (oracles/nb_v27_fixed_298035e) and its driver (tests/oracle/nb298_driver.py).

These tests check the oracle itself: the frozen bytes, the loader, the stages and the dumps every later P5 parity test
reads. The figures are those of notes-p5 §1.3 and §3.2 on the synthetic setups of tests/oracle/nb298.py.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.oracle import nb298
from tests.oracle.nb298 import (
    BOOK_NAMES,
    NB_PATH,
    NB_SHA256,
    NB_TABLES,
    load_npz,
    read_frame,
    run_nb_stage,
    run_nb_units,
)

# The frozen cell extract that `# parity: NB:L` comments cite (line L of this file); see its ORACLE.md.
NB_PY = NB_PATH.parent / "nb.py"


def test_notebook_bytes_frozen():
    assert hashlib.sha256(NB_PATH.read_bytes()).hexdigest() == NB_SHA256


def test_code_cells_equal_research_extract():
    # nb.py is the extract that the code and the research notes cite as NB:L; its code text must be the frozen
    # notebook's, cell by cell.
    nb = json.loads(NB_PATH.read_bytes())
    parts = re.split(r"^# %%%% \[(\d+)\] (\w+) \(\d+ lines\)\n", NB_PY.read_text(), flags=re.M)
    extract = {int(parts[i]): (parts[i + 1], parts[i + 2]) for i in range(1, len(parts), 3)}
    assert sorted(extract) == list(range(len(nb["cells"])))
    code = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]
    assert code == [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24]
    for i in code:
        kind, text = extract[i]
        assert kind == "code", i
        # The extract separates cells with blank lines; the code itself is equal character for character.
        assert text.rstrip("\n") == "".join(nb["cells"][i]["source"]).rstrip("\n"), f"cell {i}"


# --- data stage ---------------------------------------------------------------------------------------------------


def test_nb_data_aligned_figures(nb_aligned):
    meta = json.loads((nb_aligned / "meta.json").read_text())
    trace = load_npz(nb_aligned / "trace.npz")
    assert (meta["DS"]["D"], meta["DS"]["N"]) == (756, 79)
    assert meta["trace"]["first_idx"] == 390
    assert meta["trace"]["pit_start_idx"] == 90
    assert meta["trace"]["cut"] == 330
    assert len(trace["refreshes"]) == 17
    # Five burn-in refreshes 90, 150, ..., 330, then the main grid from first_idx (notes-p5 §3.2).
    assert trace["refreshes"][:6].tolist() == [90, 150, 210, 270, 330, 390]


def test_nb_data_aligned_dump_layout(nb_aligned):
    meta = json.loads((nb_aligned / "meta.json").read_text())
    cache, ds, trace = (load_npz(nb_aligned / f"{n}.npz") for n in ("cache", "DS", "trace"))
    D_all, N_all = trace["mem_all"].shape
    assert trace["calendar"].shape == (D_all,) and trace["all_ids"].shape == (N_all,)
    assert cache["calendar"].tolist() == trace["calendar"][meta["trace"]["cut"] :].tolist()
    # r_mkt is f32, NaN before the first refresh; the burn-in rows from pit_start_idx are members.
    r_mkt = trace["r_mkt_pit_1d"]
    assert r_mkt.dtype == np.float32 and r_mkt.shape == (D_all, 1)
    assert np.isnan(r_mkt[: meta["trace"]["pit_start_idx"]]).all()
    assert np.isfinite(r_mkt[meta["trace"]["pit_start_idx"] :]).all()
    assert not trace["mem_all"][: meta["trace"]["pit_start_idx"]].any()
    # The dtypes of notes-p5 §2.
    assert ds["Xn_g"].dtype == np.float16
    assert ds["adv20_prev"].dtype == np.float32 and ds["sigma_prev"].dtype == np.float32
    assert cache["sectors_pit"].dtype == np.int8 and cache["sectors_pit"].shape == (756, 79)
    assert set(ds) >= {"Y_map__raw_1d", "Y_map__risk_1d", "Y_map__raw_5d", "Y_map__risk_5d", "M_g", "beta_prev"}
    assert len(meta["FEATURES"]) == 34 and meta["cfg_tag"].endswith("_F34_v7_pit")
    # Refresh rows and the security history as the notebook holds them.
    u_rows = pd.read_parquet(nb_aligned / "u_rows.parquet")
    assert list(u_rows.columns) == ["r_date", "until", "slot", "sid", "is_pad"]
    assert len(u_rows) == 17 * 60
    assert list(pd.read_parquet(nb_aligned / "sec_hist.parquet").columns) == ["security_id", "valid_from", "siccd"]
    folds = load_npz(nb_aligned / "folds.npz")
    assert {k.split("__")[0] for k in folds} == {"purge2", "purge6"}


def test_nb_data_unaligned_burn_in_starts_at_y_win(nb_unaligned):
    meta = json.loads((nb_unaligned / "meta.json").read_text())
    # first_idx - 300 < 0: max(Y_WIN + 1, ...) picks Y_WIN + 1 (notes-p5 §3.2).
    assert meta["trace"]["first_idx"] == 216
    assert meta["trace"]["pit_start_idx"] == meta["constants"]["Y_WIN"] + 1 == 31
    refreshes = load_npz(nb_unaligned / "trace.npz")["refreshes"]
    assert refreshes[:5].tolist() == [31, 91, 151, 211, 216]


def _d1_carried(data_out: Path, n_refreshes: int) -> list[int]:
    """Per main refresh, the notebook's members a v27-style chain (hysteresis starting empty at first_idx) lacks."""
    meta = json.loads((data_out / "meta.json").read_text())
    trace = load_npz(data_out / "trace.npz")
    c = meta["constants"]
    K, buf = c["K"], int(c["K"] * c["BUFFER_RATIO"])
    close, volume, ids = trace["mats__close"], trace["mats__volume"], trace["all_ids"]
    has = ~np.isnan(close)
    has_cs = np.vstack([np.zeros((1, len(ids)), np.int32), has.astype(np.int32).cumsum(0)])
    dv_cs = np.vstack([np.zeros((1, len(ids))), np.nan_to_num(close * volume, nan=0.0).astype(np.float64).cumsum(0)])
    u_rows = pd.read_parquet(data_out / "u_rows.parquet")
    prev, carried = set(), []
    for idx in [r for r in trace["refreshes"].tolist() if r >= meta["trace"]["first_idx"]][:n_refreshes]:
        elig = has[idx - 1] & ((has_cs[idx] - has_cs[idx - c["Y_WIN"]]) >= c["X_WIN"])
        cand, score = ids[elig], dv_cs[idx, elig] - dv_cs[idx - c["X_WIN"], elig]
        top = cand[np.lexsort((cand, -score))][: K + buf]
        kept = [s for s in top if s in prev]
        prev = set(kept) | set([s for s in top if s not in set(kept)][: K - len(kept)])
        on_day = (u_rows["r_date"] == np.datetime64(trace["calendar"][idx], "D")) & ~u_rows["is_pad"]
        carried.append(len(set(u_rows.loc[on_day, "sid"]) - prev))
    return carried


@pytest.mark.parametrize(
    ("setup", "carried", "burn_in_only"), [("nb_aligned", [2, 0, 0, 0], 7), ("nb_unaligned", [4, 2, 1, 1], 6)]
)
def test_nb_data_d1_burn_in(request, setup, carried, burn_in_only):
    """D1 of notes-p5 §3.2: burn-in names carried into the main refreshes, and ids that are members of a burn-in
    refresh only (in mem_all and r_mkt, never in active_ids)."""
    out = request.getfixturevalue(setup)
    assert _d1_carried(out, 4) == carried
    trace, cache = load_npz(out / "trace.npz"), load_npz(out / "cache.npz")
    member = trace["mem_all"].any(axis=0)
    assert int((member & ~np.isin(trace["all_ids"], cache["active_ids"])).sum()) == burn_in_only


def test_nb_data_d2_rows_before_start(nb_aligned):
    """D2 of notes-p5 §3.2: rows cut .. first_idx - 1 have no member, so every finite cell maps to -0.674 in f16 and
    every NaN cell to 0."""
    meta = json.loads((nb_aligned / "meta.json").read_text())
    pre = meta["trace"]["first_idx"] - meta["trace"]["cut"]
    xn, x = load_npz(nb_aligned / "DS.npz")["Xn_g"][:pre], load_npz(nb_aligned / "cache.npz")["X_dense"][:pre]
    assert int((xn == np.float16(-0.67431640625)).sum()) == 138_376
    assert (xn[np.isfinite(x)] == np.float16(-0.67431640625)).all() and (xn[np.isnan(x)] == 0).all()


def test_sector_cases_reach_active_ids(nb_aligned):
    """The opt-in sector cases of synth_warehouse_nb298 (notes-p5 §8.3) land on ids the notebook keeps."""
    from tests.fixtures.synth_warehouse import SECTOR_CASES

    cases = {k: v for k, v in nb298.setup_case_ids("nb_aligned").items() if k in SECTOR_CASES}
    cache = load_npz(nb_aligned / "cache.npz")
    ids, sectors, calendar = cache["active_ids"], cache["sectors_pit"], cache["calendar"]
    col = {name: int(np.searchsorted(ids, sid)) for name, sid in cases.items()}
    for name, sid in cases.items():
        assert ids[col[name]] == sid, f"{name} ({sid}) is not an active id"
    # No history, or a code the notebook cannot parse: Other_Services (11) on every row.
    for name in ("no_history", "sic_12345", "sic_2834A", "sic_empty", "sic_null"):
        assert (sectors[:, col[name]] == 11).all(), name
    # The change takes effect on its own valid_from day (side="right": sector <= t).
    change = col["valid_from_trading_day"]
    switch = int(np.flatnonzero(np.diff(sectors[:, change]))[0]) + 1
    sec_hist = pd.read_parquet(nb_aligned / "sec_hist.parquet")
    rows = sec_hist[sec_hist["security_id"] == cases["valid_from_trading_day"]]
    assert calendar[switch] == np.datetime64(rows["valid_from"].iloc[-1], "D")
    # Two rows on one valid_from: the notebook takes the last one DuckDB returns.
    tie = sec_hist[sec_hist["security_id"] == cases["valid_from_tie"]]
    tie_day = tie.loc[tie["valid_from"].duplicated(keep=False), "valid_from"]
    assert len(tie_day) == 2
    # The tied rows in the order DuckDB returned them; the notebook's searchsorted(side="right") - 1 takes the last,
    # "6022" (Financials_RealEstate, 10), from the tie day on; before it, "2834" (Healthcare, 9). Task 7 relies on it.
    assert tie.loc[tie_day.index, "siccd"].tolist() == ["4911", "6022"]
    sectors_tie = sectors[:, col["valid_from_tie"]]
    from_tie = calendar >= np.datetime64(tie_day.iloc[0], "D")
    assert from_tie.any() and (~from_tie).any()
    assert (sectors_tie[from_tie] == 10).all() and (sectors_tie[~from_tie] == 9).all()


def test_low_vol_id_sits_on_the_floor(nb_aligned):
    cache, ds = load_npz(nb_aligned / "cache.npz"), load_npz(nb_aligned / "DS.npz")
    sid = nb298.setup_case_ids("nb_aligned")["low_vol"]
    col = int(np.searchsorted(cache["active_ids"], sid))
    assert cache["active_ids"][col] == sid
    sigma = ds["sigma_prev"][:, col]
    assert (sigma[np.isfinite(sigma)] == np.float32(0.005)).mean() > 0.9


# --- refusals -----------------------------------------------------------------------------------------------------


def _raw_driver(workdir: Path, stage: str, args: dict) -> subprocess.CompletedProcess:
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / f"{stage}_args.json").write_text(json.dumps(args))
    return subprocess.run(
        [sys.executable, "-I", str(nb298.DRIVER), stage, str(workdir)],
        capture_output=True,
        text=True,
        cwd=workdir,
    )


def test_driver_refuses_a_warehouse_outside_the_workdir(tmp_path, synth_warehouse):
    proc = _raw_driver(tmp_path / "work", "nb_data", {"warehouse": str(synth_warehouse), "overrides": {}})
    assert proc.returncode != 0
    assert "refusing" in proc.stderr and "workdir" in proc.stderr
    assert not (tmp_path / "work" / "out" / "nb_data").exists()


def test_driver_refuses_without_a_warehouse(tmp_path):
    proc = _raw_driver(tmp_path / "work", "nb_data", {"overrides": {}})
    assert proc.returncode != 0 and "refusing" in proc.stderr


def test_driver_refuses_unknown_overrides(tmp_path, synth_warehouse):
    with pytest.raises(RuntimeError, match="not a cell-2 constant"):
        run_nb_stage("nb_data", tmp_path, {"warehouse": str(synth_warehouse), "overrides": {"WAREHOUSE": "x"}})


# --- units --------------------------------------------------------------------------------------------------------


def test_nb_units_calls_notebook_functions(tmp_path):
    out = run_nb_units(
        {
            "sic_12345": {"fn": "sic_to_sector12_idx", "kwargs": {"sic_val": "12345"}},
            "sic_float": {"fn": "sic_to_sector12_idx", "kwargs": {"sic_val": "2834.0"}},
            # A lone member: n_ref is clamped to 2, so its z is sqrt(2) erfinv(-0.5) (notes-p5 §3.2, D2).
            "lone": {
                "fn": "cs_normalize",
                "arrays": {
                    "X": np.array([[[1.0], [2.0], [np.nan]]], dtype=np.float32),
                    "mem": np.array([[True, False, False]]),
                },
            },
        },
        workdir=tmp_path,
    )
    assert out["sic_12345"]["out"] == 11 and out["sic_float"]["out"] == 9
    z = out["lone"]["out"]
    assert z.dtype == np.float16
    assert z[0, 0, 0] == np.float16(-0.67431640625)
    assert z[0, 2, 0] == 0.0


# --- portfolio ----------------------------------------------------------------------------------------------------


def test_nb_portfolio_crafted_books(nb_pf_crafted):
    out = nb_pf_crafted.portfolio
    books = load_npz(out / "books.npz")
    assert len(BOOK_NAMES) == 59 and sorted(books) == sorted(BOOK_NAMES)
    ctx = load_npz(out / "arrays.npz")
    T, N = len(ctx["CTX.dates"]), len(ctx["CTX.security_ids"])
    for name, W in books.items():
        assert W.dtype == np.float64 and W.shape == (T, N), name
    maps = json.loads((out / "books.json").read_text())
    assert set(maps) == {"cr_pool", "final_portfolios", "r6_ports"}
    assert len(maps["final_portfolios"]) == 13 and len(maps["r6_ports"]) == 15 and len(maps["cr_pool"]) == 7
    assert maps["r6_ports"]["REF_v27_G_HierBest_G5"]["book"] == "W_g5_base"
    meta = json.loads((out / "meta.json").read_text())
    assert meta["pass2_books_equal"] is True


def test_nb_portfolio_crafted_tables(nb_pf_crafted):
    out = nb_pf_crafted.portfolio
    differ = 0
    for name in NB_TABLES:
        rounded = pd.read_parquet(out / "tables_rounded" / f"{name}.parquet")
        unrounded = pd.read_parquet(out / "tables_unrounded" / f"{name}.parquet")
        assert list(rounded.columns) == list(unrounded.columns), name
        assert len(rounded) == len(unrounded) > 0, name
        num = rounded.select_dtypes("number").columns
        differ += int((rounded[num].sort_index(axis=1) != unrounded[num].sort_index(axis=1)).to_numpy().any())
    assert differ >= 6  # round shadowed in the second pass
    folds = pd.read_parquet(out / "tables_rounded" / "df_r6_folds.parquet")
    assert {"F07", "F08", "F09", "Stall(07-09)"} <= set(folds.columns)


def test_nb_portfolio_crafted_frames_and_plots(nb_pf_crafted):
    out = nb_pf_crafted.portfolio
    sched = read_frame(out / "frames", "sch_f4")
    assert sched.shape[1] == 24 and isinstance(sched.index, pd.DatetimeIndex)
    # Predictions enter through PREDS_MAP with run_experiment's in-memory date dtype (notes-p5 §1.3 step 7, §2).
    assert sched.index.dtype == "datetime64[s]"
    assert load_npz(out / "arrays.npz")["CTX.dates"].dtype == np.dtype("datetime64[s]")
    assert read_frame(out / "frames", "CTX.sigma_prev_df").index.dtype == "datetime64[s]"
    scores = read_frame(out / "frames", "CTX.scores__raw_t1")
    assert scores.columns.dtype == np.int64 and scores.columns.name == "security_id"
    assert read_frame(out / "frames", "CTX.fold_ser").name == "fold"
    bt = read_frame(out / "frames", "BTS5__v27_G_HierBest_G5")
    assert "net" in bt.columns
    pca = load_npz(out / "pca.npz")
    assert pca["source"].shape == (len(sched),) and (pca["source"] >= 0).any()
    plots = json.loads((out / "plots.json").read_text())
    assert {p["cell"] for p in plots} == {18, 24}
    assert any(p["method"] == "plot" for p in plots)


def test_nb_pf_crafted_cases_reach_the_context(nb_pf_crafted):
    """The crafted-prediction edits of notes-p5 §8.3 show in the notebook's CTX."""
    manifest, out = nb_pf_crafted.crafted, nb_pf_crafted.portfolio
    arrays = load_npz(out / "arrays.npz")
    dates = arrays["CTX.dates"].astype("datetime64[D]")
    ids = arrays["CTX.security_ids"]
    # The date filter counts scores, not labels.
    assert np.datetime64(manifest["label_thin_date"]) in dates
    assert np.datetime64(manifest["score_thin_date"]) not in dates
    assert not np.isin(manifest["only_risk_t5_ids"], ids).any()
    sigma = read_frame(out / "frames", "CTX.sigma_prev_df")
    t, sid = manifest["nan_sigma_cell"]
    assert np.isfinite(sigma.loc[pd.Timestamp(t), sid])
    assert (sigma[manifest["low_vol_id"]] == 0.005).any()
    assert manifest["thin_risk_t5_dates"]


# --- training -----------------------------------------------------------------------------------------------------


def test_nb_train_smoke(synth_warehouse_nb298, tmp_path):
    out = run_nb_stage(
        "nb_train",
        tmp_path,
        {
            "warehouse": str(synth_warehouse_nb298),
            "overrides": nb298.NB_TRAIN_SMOKE,
            "roles": {"raw_t1": 1},
        },
    )
    preds = pd.read_parquet(out / "predictions_raw_t1.parquet")
    assert list(preds.columns) == ["date", "security_id", "score", "label", "fold"]
    assert preds["score"].dtype == np.float32 and preds["label"].dtype == np.float32
    assert set(preds["fold"]) == {"fold_01"}
    state = load_npz(out / "ckpt__raw_t1__fold_01__seed42.npz")
    assert state and all(v.dtype == np.float32 for v in state.values())
    assert json.loads((out / "ckpt__raw_t1__fold_01__seed42.json").read_text())["meta"]["best_epoch"] == 1
    assert (out / "hist_raw_t1_fold_01.json").is_file() and (out / "gate_alpha_raw_t1.parquet").is_file()


# --- long setup ---------------------------------------------------------------------------------------------------


@pytest.mark.slow
def test_nb_pf_long_populates_every_era_and_fold(nb_pf_long):
    out = nb_pf_long.portfolio
    era = pd.read_parquet(out / "tables_rounded" / "df_forensics_ic.parquet")
    assert (era["Days"] > 0).all()
    folds = pd.read_parquet(out / "tables_rounded" / "df_r6_folds.parquet")
    assert [c for c in folds.columns if re.fullmatch(r"F\d\d", c)] == [f"F{i:02d}" for i in range(1, 15)]
    assert len(load_npz(out / "books.npz")) == 59
