"""Run the frozen "v27 fixed" notebook (oracles/nb_v27_fixed_298035e) on synthetic data, in a subprocess.

`run_nb_stage(stage, workdir, args)` copies the warehouse into the workdir, writes `<stage>_args.json` and runs
tests/oracle/nb298_driver.py there (its docstring holds the dump layout). The setups of notes-p5 §8.3 are NB_SETUPS;
the session fixtures of tests/conftest.py (`nb_aligned`, `nb_unaligned`, `nb_pf_crafted`, `nb_pf_long`, `nb_train3`)
run them once per session.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tests.oracle.nb298_driver import NAMED_BOOKS, NOTEBOOK, NOTEBOOK_SHA256, TABLES, read_frame, write_frame
from tests.oracle.parity import PARITY_THREADS

REPO = Path(__file__).resolve().parents[2]
DRIVER = Path(__file__).with_name("nb298_driver.py")
NB_PATH, NB_SHA256, NB_TABLES = NOTEBOOK, NOTEBOOK_SHA256, TABLES
NB_ROLES = ("raw_t1", "risk_t1", "risk_t5")
NB_PURGE = {"raw_t1": 2, "risk_t1": 2, "risk_t5": 6}  # the notebook's EXPERIMENTS purges
# The 59 books of notes-p5 §8.4 as books.npz names them (W_24 sleeves: role x STRATEGIES_8; r6_ports: cell 22).
_STRATEGIES_8 = ("rank_RAW", "top10_RAW", "top10_InvVol", "top10_Buf10_20", "top10_InvVol_Buf",
                 "top10_BetaNeu_InvVol_Buf", "top10_HOLD5", "top10_InvVol_HOLD5")  # fmt: skip
_R6_PORTS = (
    "REF_v27_G_HierBest_G5", "REF_P3C_Flagship_HierDP", "CEIL_PCA40_EW3_L1_0bp", "CF_L2_GP_PCA40_Kal3_m8",
    "R1_DZ0_Kal3_L1_5bp", "R2_DZ0_Kal3_InVT4_L1_5bp", "R3_DZ0_Kal3+Sz_InVT4_L1_5bp", "R4_SPCA30_Kal3+Sz_InVT4_L1_5bp",
    "R5_PCA40_Kal3+Sz_InVT4_L1_4.5bp", "R5_PCA40_Kal3+Sz_InVT4_L1_5bp", "FAST_PCA40_r1r5+Sz_InVT4_L1_3bp",
    "FAST_PCA40_r1r5+Sz_InVT4_L1_2bp", "R6_ENS_Core4_InVT_ERC", "R6_ENS_Core4_Return150x",
    "R6_ENS_DualHorizon_Net2Champ_ERC",
)  # fmt: skip
BOOK_NAMES = (
    *(f"W_24__{r}__{s}" for r in NB_ROLES for s in _STRATEGIES_8),
    *NAMED_BOOKS,
    *(f"r6_ports__{k}" for k in _R6_PORTS),
)


@dataclass(frozen=True)
class NbSetup:
    """One synthetic setup: the warehouse (fixture name and its build_synth_warehouse kwargs) and the cell-2
    overrides."""

    warehouse: str
    warehouse_kwargs: Mapping[str, Any]
    overrides: Mapping[str, Any] = field(default_factory=dict)


# synth_warehouse_wide (150 stocks, 2015-01-02 + 1100 business days) with the notebook's opt-in cases.
NB298_WAREHOUSE = {"n_stocks": 150, "low_vol": True, "sector_cases": True}
LONG_WAREHOUSE = {"n_stocks": 100, "start": "2008-01-02", "n_days": 4430}
_DATA = {"START_DATE": "2016-07-01", "TEST_END": "2019-03-01", "K": 60, "RESUME": False}
# The small model of P2 (hidden 16, 2 heads; 2 LSTM and 2 transformer layers stay) at a learning rate that moves it.
_SMALL_MODEL = {"HIDDEN_DIM": 16, "HEADS": 2, "LR": 0.003}

NB_SETUPS: dict[str, NbSetup] = {
    # Aligned burn-in: first_idx 390, refreshes 90..330 then 390.. (notes-p5 §1.3, §3.2).
    "nb_aligned": NbSetup(
        "synth_warehouse_nb298", NB298_WAREHOUSE, {**_DATA, "TEST_START": "2017-09-01", "N_FOLDS": 3, "VAL_DAYS": 100}
    ),
    # first_idx 216: pit_start_idx = Y_WIN + 1 by the max, and a last burn-in period of 5 rows.
    "nb_unaligned": NbSetup(
        "synth_warehouse_nb298",
        NB298_WAREHOUSE,
        {**_DATA, "START_DATE": "2015-11-02", "TEST_START": "2017-09-01", "N_FOLDS": 3, "VAL_DAYS": 100},
    ),
    # The nb_aligned data with the test period from START: the out-of-sample rows (after WARMUP_DAYS 252) then hold
    # folds F07-F09, which cell 22 indexes by name.
    "nb_pf_crafted": NbSetup(
        "synth_warehouse_nb298", NB298_WAREHOUSE, {**_DATA, "TEST_START": "2016-07-01", "N_FOLDS": 14}
    ),
    # 15 years: every era of cell 20 and all 14 folds out of sample.
    "nb_pf_long": NbSetup(
        "synth_warehouse_long",
        LONG_WAREHOUSE,
        {"START_DATE": "2009-07-01", "TEST_START": "2010-01-01", "TEST_END": "2024-12-31", "K": 60, "N_FOLDS": 14,
         "RESUME": False},
    ),
    # notes-p5 §8.3: TRAIN_SUBSAMPLE < K so iter_batches' randperm runs, 3 folds; seeds per role below. Changed for
    # P5 Task 6 so every selection path runs: 6 epochs at patience 4 (notes-p5 had 3 and 2), since the plateau
    # scheduler halves LR after 3 bad epochs and the 4th is recorded at that LR before the early stop, which then
    # ends before MAX_EPOCHS; TAIL_Q 0.15, since only 20-29 names a day pass the window mask and daily_tail_ic needs
    # 6 tail names (at 0.05 every val_tail_ic is the -1.0 sentinel).
    "nb_train3": NbSetup(
        "synth_warehouse_nb298",
        NB298_WAREHOUSE,
        {**_DATA, "TEST_START": "2017-09-01", "N_FOLDS": 3, "VAL_DAYS": 100, **_SMALL_MODEL, "MAX_EPOCHS": 6,
         "PATIENCE": 4, "TAIL_Q": 0.15, "TRAIN_SUBSAMPLE": 50},
    ),
}
NB_TRAIN3_SEEDS = {"raw_t1": 1, "risk_t1": 1, "risk_t5": 2}
# A one-fold, one-epoch run: the train stage works end to end (Task 1); nb_train3 is the parity run.
NB_TRAIN_SMOKE = {**NB_SETUPS["nb_train3"].overrides, "N_FOLDS": 1, "MAX_EPOCHS": 1}


def setup_case_ids(setup_id: str) -> dict[str, int]:
    """The ids of the warehouse's opt-in cases (tests.fixtures.synth_warehouse.case_ids) for a setup."""
    from tests.fixtures.synth_warehouse import case_ids

    kwargs = {k: v for k, v in NB_SETUPS[setup_id].warehouse_kwargs.items() if k not in ("low_vol", "sector_cases")}
    return case_ids(**kwargs)


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def run_nb_stage(stage: str, workdir: Path, args: Mapping[str, Any]) -> Path:
    """Run one driver stage in `workdir`; returns workdir/out/<stage>.

    `args["warehouse"]`, unless it already lies inside the workdir, is copied to workdir/warehouse/<name> and the copy
    is what the driver reads. `threads` defaults to PARITY_THREADS.
    """
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    args = dict(args)
    args.setdefault("threads", PARITY_THREADS)
    if args.get("warehouse"):
        src = Path(args["warehouse"]).resolve()
        if not src.is_relative_to(workdir):
            dst = workdir / "warehouse" / src.name
            dst.parent.mkdir(exist_ok=True)
            shutil.copyfile(src, dst)
            args["warehouse"] = str(dst)
    (workdir / f"{stage}_args.json").write_text(json.dumps(args, indent=2))
    env = dict(os.environ, POLARS_MAX_THREADS=str(args["threads"]))
    # -I: the notebook is extracted code; nothing from the cwd or PYTHONPATH is importable in its process.
    proc = subprocess.run(
        [sys.executable, "-I", str(DRIVER), stage, str(workdir)],
        env=env,
        capture_output=True,
        text=True,
        cwd=workdir,
    )
    (workdir / f"{stage}.log").write_text(proc.stdout + proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"notebook stage {stage!r} failed:\n{proc.stderr[-4000:]}")
    return workdir / "out" / stage


def run_nb_data(setup_id: str, warehouse: Path, workdir: Path) -> Path:
    overrides = dict(NB_SETUPS[setup_id].overrides)
    return run_nb_stage("nb_data", workdir, {"warehouse": str(warehouse), "overrides": overrides})


def run_nb_train(setup_id: str, warehouse: Path, workdir: Path, roles: Mapping[str, int]) -> Path:
    return run_nb_stage(
        "nb_train",
        workdir,
        {"warehouse": str(warehouse), "overrides": dict(NB_SETUPS[setup_id].overrides), "roles": dict(roles)},
    )


def run_nb_units(
    cases: Mapping[str, Mapping[str, Any]], *, workdir: Path, overrides: Mapping[str, Any] | None = None
) -> dict[str, dict[str, Any]]:
    """Call notebook functions on crafted inputs. Each case is {"fn": name, "kwargs": {json values or the driver's
    `_unit_arg` markers}, "arrays": {arg: ndarray}, "frames": {arg: DataFrame | Series}}; returns {case: {output
    name: value}} (outputs `out`, or `out0`, `out1`, ... for a tuple, `<out>_<j>` for a list's items; arrays, frames,
    or json scalars). `overrides` are cell-2 constants (WARMUP_DAYS, PURGE_DAYS, ...) for every case of the call."""
    workdir = Path(workdir).resolve()
    units_in = workdir / "units_in"
    shutil.rmtree(units_in, ignore_errors=True)
    units_in.mkdir(parents=True)
    arrays, spec = {}, {}
    for case, c in cases.items():
        if "__" in case:
            raise ValueError(f"case name {case!r} must not contain '__'")
        spec[case] = {"fn": c["fn"], "kwargs": dict(c.get("kwargs", {}))}
        arrays.update({f"{case}__{k}": np.asarray(v) for k, v in c.get("arrays", {}).items()})
        for k, v in c.get("frames", {}).items():
            write_frame(units_in / "frames", f"{case}__{k}", v)
    np.savez(units_in / "arrays.npz", **arrays)
    # The units stage opens no warehouse; the path only has to lie inside the workdir.
    out = run_nb_stage(
        "nb_units",
        workdir,
        {"warehouse": str(workdir / "unused.duckdb"), "cases": spec, "overrides": dict(overrides or {})},
    )
    meta = json.loads((out / "meta.json").read_text())
    result: dict[str, dict[str, Any]] = {case: {} for case in cases}
    for key, value in [*load_npz(out / "units_out.npz").items(), *meta["scalars"].items()]:
        case, name = key.split("__", 1)
        result[case][name] = value
    if (out / "frames").is_dir():
        for p in sorted((out / "frames").glob("*.parquet")):
            case, name = p.stem.split("__", 1)
            result[case][name] = read_frame(out / "frames", p.stem)
    return result


# --- crafted predictions (notes-p5 §8.3) ---------------------------------------------------------------------------

NB_CRAFT_SEED = 11
_ROLE_SEED = {"raw_t1": 1, "risk_t1": 2, "risk_t5": 3}  # pf_stage.py's per-role generators
THIN_EVERY = 97  # risk_t5 keeps 12 names on calendar rows t % 97 == 0: below the ADMM (20) and projection (15) minima


def craft_nb_predictions(data_out: Path, *, low_vol_id: int | None = None) -> tuple[dict[str, pd.DataFrame], dict]:
    """Per role, predictions in the notebook's own schema (run_experiment's frame) from an nb_data dump.

    As notes-p5 §8.3 ran them (pf_stage.py): every slot the notebook's window mask keeps on each test row of the
    role's folds; score = 0.15 raw_1d / 0.02 + N(0, 1) as f32 (NaN returns as 0), label = raw_1d (NaN kept);
    risk_t5 keeps 12 names on rows t % 97 == 0. Then the cases the notes add:
    - two ids scored only by risk_t5 (the reindex onto raw_t1's ids drops them);
    - a raw_t1 date with all its scores but 5 labels (kept: the date filter counts scores) and a raw_t1 date cut to
      19 scores (dropped, with the other roles' rows on it);
    - a raw_t1 score on a cell whose sigma_prev is NaN (the row-median fill), added when the mask keeps none;
    - the low-vol id of the warehouse, when given, is checked to be scored (sigma at the f32 floor).
    Returns ({role: frame}, manifest with ISO dates and int ids).
    """
    d = Path(data_out)
    meta = json.loads((d / "meta.json").read_text())
    lookback, max_missing = meta["constants"]["LOOKBACK"], meta["constants"]["MAX_MISSING"]
    cache, ds, folds = load_npz(d / "cache.npz"), load_npz(d / "DS.npz"), load_npz(d / "folds.npz")
    calendar, ids, bad_cs = cache["calendar"], cache["active_ids"], cache["bad_cs"]
    slots, Y, sigma = ds["slots"], ds["Y_map__raw_1d"], ds["sigma_prev"]
    names = sorted({k.split("__")[1] for k in folds if k.startswith("purge2__")})

    frames: dict[str, pd.DataFrame] = {}
    thin_rows: set[int] = set()
    for role in NB_ROLES:
        rng = np.random.default_rng(_ROLE_SEED[role])
        parts = []
        for name in names:
            test = folds.get(f"purge{NB_PURGE[role]}__{name}__test")
            if test is None:
                continue
            t_all, col_all = [], []
            for t in test.tolist():
                cols = slots[t]
                real = cols >= 0
                safe = np.where(real, cols, 0)
                miss = bad_cs[t, safe] - bad_cs[t - lookback, safe]
                sl = np.nonzero(real & (miss <= max_missing))[0]
                if role == "risk_t5" and t % THIN_EVERY == 0:
                    sl = sl[:12]
                    thin_rows.add(t)
                t_all.append(np.full(len(sl), t))
                col_all.append(cols[sl])
            t_arr, col = np.concatenate(t_all), np.concatenate(col_all).astype(np.int64)
            y = Y[t_arr, col]
            score = (0.15 * np.nan_to_num(y) / 0.02 + rng.normal(0, 1, len(t_arr))).astype(np.float32)
            # The notebook builds its frame the same way: date from the datetime64[D] calendar, a scalar fold name.
            parts.append(pd.DataFrame({"date": calendar[t_arr], "security_id": ids[col], "score": score,
                                       "label": y.astype(np.float32), "fold": name}))
        frames[role] = pd.concat(parts, ignore_index=True)

    rng = np.random.default_rng(NB_CRAFT_SEED)
    base = frames["raw_t1"]
    protected = {low_vol_id} if low_vol_id is not None else set()
    pool = np.array(sorted(set(base["security_id"].unique().tolist()) - protected))
    # Only 20-29 names a day pass the window mask on the synthetic data: an id is taken only if every raw_t1 date
    # keeps the 20 scores of the date filter without it, so the edit drops no date.
    per_day = base.groupby("date").size()
    only_r5: list[int] = []
    for sid in rng.permutation(pool):
        days = base.loc[base["security_id"].isin([*only_r5, sid]), "date"].value_counts()
        if (per_day.sub(days, fill_value=0) >= 20).all():
            only_r5.append(int(sid))
        if len(only_r5) == 2:
            break
    if len(only_r5) < 2:
        raise ValueError("no two ids can leave raw_t1 without dropping a date")
    only_r5 = np.sort(only_r5)
    for role in ("raw_t1", "risk_t1"):
        frames[role] = frames[role][~frames[role]["security_id"].isin(only_r5)].reset_index(drop=True)
    base = frames["raw_t1"]
    dates = np.sort(base["date"].unique())
    label_day, score_day = dates[40], dates[60]
    on_label_day = np.flatnonzero((base["date"] == label_day).to_numpy())
    base.loc[on_label_day[5:], "label"] = np.float32(np.nan)
    on_score_day = np.flatnonzero((base["date"] == score_day).to_numpy())
    if len(on_score_day) < 20 or len(on_label_day) < 20:
        raise ValueError("the thinned dates need at least 20 raw_t1 rows each")
    base = base.drop(index=on_score_day[19:]).reset_index(drop=True)

    # A scored cell whose sigma_prev is NaN: the first one the mask keeps, else one added on a kept date.
    col_of = {int(s): i for i, s in enumerate(ids)}
    row_of = {np.datetime64(c, "D"): i for i, c in enumerate(calendar)}
    t_idx = np.array([row_of[np.datetime64(x, "D")] for x in base["date"].to_numpy()])
    c_idx = np.array([col_of[int(s)] for s in base["security_id"]])
    edited = base["date"].isin([label_day, score_day]).to_numpy()
    nan_sig = np.flatnonzero(np.isnan(sigma[t_idx, c_idx]) & ~edited)
    if len(nan_sig):
        t_nan, sid_nan, added = int(t_idx[nan_sig[0]]), int(base["security_id"].iloc[nan_sig[0]]), False
    else:
        t_nan, c_nan = _nan_sigma_cell(sigma, base, row_of, exclude=[label_day, score_day])
        sid_nan, added = int(ids[c_nan]), True
        extra = pd.DataFrame({"date": calendar[[t_nan]], "security_id": [sid_nan], "score": np.float32([0.5]),
                              "label": Y[[t_nan], [c_nan]].astype(np.float32), "fold": base.loc[
                                  base["date"] == calendar[t_nan], "fold"].iloc[0]})
        base = pd.concat([base, extra], ignore_index=True)
    frames["raw_t1"] = base

    if low_vol_id is not None and not (base["security_id"] == low_vol_id).any():
        raise ValueError(f"the low-vol id {low_vol_id} is never scored")
    iso = lambda days: [str(np.datetime64(x, "D")) for x in days]  # noqa: E731
    manifest = {
        "seed": NB_CRAFT_SEED,
        "only_risk_t5_ids": [int(i) for i in only_r5],
        "label_thin_date": iso([label_day])[0],
        "score_thin_date": iso([score_day])[0],
        "nan_sigma_cell": [iso([calendar[t_nan]])[0], sid_nan],
        "nan_sigma_cell_added": added,
        "low_vol_id": low_vol_id,
        "thin_risk_t5_dates": iso(calendar[sorted(thin_rows)]),
    }
    return frames, manifest


def _nan_sigma_cell(sigma: np.ndarray, base: pd.DataFrame, row_of: dict, exclude: list) -> tuple[int, int]:
    for day in np.sort(base["date"].unique()):
        if any(day == e for e in exclude):
            continue
        t = row_of[np.datetime64(day, "D")]
        cols = np.flatnonzero(np.isnan(sigma[t]))
        if len(cols):
            return t, int(cols[0])
    raise ValueError("no NaN sigma_prev cell on any scored date")


def write_predictions(frames: Mapping[str, pd.DataFrame], directory: Path) -> Path:
    """predictions_<role>.parquet as run_experiment writes them (`to_parquet(index=False)`)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for role, frame in frames.items():
        frame.to_parquet(directory / f"predictions_{role}.parquet", index=False)
    return directory


@dataclass(frozen=True)
class NbPortfolio:
    """A portfolio setup: `data` the nb_data dump the predictions were crafted from, `preds` their directory,
    `crafted` the manifest of the edits, `portfolio` the nb_portfolio dump."""

    data: Path
    preds: Path
    crafted: dict
    portfolio: Path


def build_nb_portfolio(setup_id: str, warehouse: Path, workdir: Path, *, low_vol_id: int | None = None) -> NbPortfolio:
    workdir = Path(workdir)
    data = run_nb_data(setup_id, warehouse, workdir / "data")
    frames, manifest = craft_nb_predictions(data, low_vol_id=low_vol_id)
    preds = write_predictions(frames, workdir / "crafted")
    (preds / "crafted.json").write_text(json.dumps(manifest, indent=2))
    out = run_nb_stage(
        "nb_portfolio",
        workdir / "portfolio",
        {"warehouse": str(warehouse), "overrides": dict(NB_SETUPS[setup_id].overrides), "preds_dir": str(preds)},
    )
    return NbPortfolio(data, preds, manifest, out)
