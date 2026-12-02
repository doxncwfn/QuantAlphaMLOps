"""Subprocess entry point that runs the frozen "v27 fixed" notebook (oracles/nb_v27_fixed_298035e) and dumps its state.

Usage: python -I nb298_driver.py <stage> <workdir>   (cwd = workdir; tests/oracle/nb298.py::run_nb_stage launches it)

The loader is notes-p5 §1.3. It checks the notebook's sha256, installs a recording matplotlib stub (a MagicMock;
`plt.subplots` returns a fresh 2x2 object array of axis mocks), then executes code cells parsed by `ast` into one
namespace:
- cell 2 filtered to its imports, defs and the constant assignments of CELL2_CONSTANTS (no install, Drive, warehouse
  search, mkdir, device or thread setup);
- the overrides of `<stage>_args.json` and the environment names (WAREHOUSE, OUT_DIR, CKPT_DIR, CACHE_FILE, DEVICE=cpu,
  USE_AMP=False, N_THREADS, IN_COLAB=False), before cells 4 and 6, since their defaults bind when the `def` runs;
- cells 4 and 6 as definitions only (cell 4's last four statements, which build DS at import, are dropped);
- for the portfolio stage, cell 14 whole (its only work is a print), then cells 16, 18, 20, 22, 24 verbatim.

`<stage>_args.json` keys: `warehouse` (must resolve inside the workdir: the runner copies the synthetic warehouse
there; the driver refuses anything else, since the notebook would otherwise search for the real one), `overrides`
(cell-2 constants only), `threads` (torch threads, tests.oracle.parity.PARITY_THREADS), plus per stage `roles`
({role: N_SEEDS}, nb_train), `preds_dir` (nb_portfolio) and `cases` (nb_units). The notebook writes its own files
under workdir/nb_out/<stage>/ (OUT_DIR); the dumps go to workdir/out/<stage>/, emptied first.

Dump layout. Arrays are .npz (keys named after the notebook variable; `a__b` is key b of dict a, `A.b` attribute b
of namespace A), frames and series are parquet files read back with `read_frame` (non-string column labels, such as
security ids, and series names are restored from the frame's `.json` sidecar), scalars go to meta.json.
- every stage: `meta.json` with `stage`, `notebook_sha256`, `overrides`, `threads`, `constants` (the cell-2 constants
  after the overrides), `timings`.
- nb_data, nb_train, nb_portfolio (all run the data stage first, under the line tracer):
  - nb_data only: `cache.npz` (the dict build_or_load_dataset returns; FEATURES and cfg_tag in meta), `DS.npz`
    (setup_dataset's namespace, tensors as numpy, `Y_map__<target>`; D, N, n_feat, m_dim, features in meta["DS"]),
    `trace.npz` (build_or_load_dataset's intermediates before their `del`: the uncut `calendar`, `all_ids`,
    `refreshes`, `mem_all`, `r_mkt_pit_1d`, `mats__<column>`; `first_idx`, `last_idx`, `pit_start_idx`, `cut` in
    meta["trace"]), `u_rows.parquet` (one row per refresh slot: r_date, until, slot, sid, is_pad), `sec_hist.parquet`
    (the SIC history as read, polars order), `folds.npz` (`purge<p>__<fold>__<train|val|test>` from the notebook's
    build_walk_forward_folds for each purge in EXPERIMENTS).
- nb_train: per role, the notebook's own `predictions_<role>.parquet`, `gate_alpha_<role>.parquet`,
  `hist_<role>_<fold>.json`, and per checkpoint `ckpt__<role>__<fold>__seed<s>.npz` (state_dict) with
  `ckpt__<role>__<fold>__seed<s>.json` (arch, data_cfg, meta); `folds__<role>.npz` (the folds run_experiment returned).
- nb_portfolio: the predictions of `preds_dir` enter through PREDS_MAP with `date` as datetime64[s], as cell 8
  hands run_experiment's frames to cell 16, so CTX.dates and every frame index of the dump are datetime64[s];
  pass 1 (as the notebook runs) and pass 2 (with `round` shadowed by the identity):
  - `books.npz` (compressed; the 59 books of notes-p5 §8.4: `W_24__<sleeve>`, the 20 named `W_*` books,
    `r6_ports__<name>`), `books.json` (cr_pool, final_portfolios and r6_ports entries: group and the books.npz key of
    the same array object);
  - `arrays.npz` (CTX arrays, the r1/adv/sig/bet/rf panels and the other named arrays), `frames/` (CTX frames, every
    schedule, return panel and signal; `<BTS2|BTS5|R6_BT2|R6_BT5>__<name>`: the dict of series
    backtest_weights_daily_full returns, as one frame with a column per series), `pca.npz` (PCA252_CACHE: the
    `V_<i>`/`lam_<i>` of each refresh and `source[t]`, the refresh row t uses, -1 when None);
  - `tables_rounded/<df>.parquet` (pass 1) and `tables_unrounded/<df>.parquet` (pass 2, whose sorted tables follow
    the unrounded values: values, not row order);
  - `plots.npz` / `plots.json` (pass 1: every call on each stub axis of cells 18 and 24; array arguments in the npz
    under the call's `key`).
  meta["pass2_books_equal"] records that both passes built the same books.
- nb_units: `units_out.npz` (`<case>__out`, tuples as `<case>__out<i>`, list items as `<case>__out<i>_<j>`), frames
  in `frames/`, scalars (and None list items) in meta["scalars"].

Defects of the notebook are kept (oracles/nb_v27_fixed_298035e/ORACLE.md); a config without folds F07-F09 in the
out-of-sample rows stops cell 22 with its KeyError.
"""
from __future__ import annotations

import ast
import functools
import hashlib
import json
import os
import shutil
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
NOTEBOOK = REPO / "oracles" / "nb_v27_fixed_298035e" / "QH_v27_fixed_colab.ipynb"
NOTEBOOK_SHA256 = "d053e1beb1fde1d351c4634ef166550e348760b755cfb5171d1af58d91729dba"
CACHE_NAME = "dataset_top1000_f34_pit_cache.pt"  # cell 2's CACHE_FILE name, which _load_eval_context's fallback globs

# Cell 2's constants (NB:128-192). Every other top-level statement of cell 2 sets up Colab, Drive or the machine.
CELL2_CONSTANTS = frozenset({
    "SEED", "START_DATE", "TEST_START", "TEST_END", "N_FOLDS", "K", "TTL", "BUFFER_RATIO", "X_WIN", "Y_WIN",
    "LOOKBACK", "MAX_MISSING", "FEATURE_NORM", "FEATURE_CLIP", "MKT_WINDOWS", "GATE_TEMP", "VOL_FLOOR",
    "HIDDEN_DIM", "LSTM_LAYERS", "TFM_LAYERS", "HEADS", "DROPOUT", "BATCH_DATES", "MAX_EPOCHS", "PATIENCE",
    "LR", "WEIGHT_DECAY", "TRAIN_SUBSAMPLE", "VAL_DAYS", "EMBARGO", "TIME_DECAY_HALFLIFE", "N_SEEDS",
    "MIN_STOCKS", "SOFT_TAU", "RESUME", "TAIL_Q", "TAIL_IC_LAMBDA", "HIT_Q", "EXPERIMENTS", "RUN", "BOOK_SIZE",
    "ANN_DAYS", "WARMUP_DAYS", "PURGE_DAYS", "PLOT_COST_BPS", "HOLD_DAYS", "BUF_ENTER_Q", "BUF_EXIT_Q",
    "SECTOR12_NAMES", "FEATURE_CLUSTERS",
})  # fmt: skip
# The statements of cells 4 and 6 that are not definitions: cell 4 builds DS at import (NB:700-703); cell 6 has none.
CELL_WORK = {4: ["cache = build_or_load_dataset()", "DS = setup_dataset(cache)", "del cache", "gc.collect()"], 6: []}
PORTFOLIO_CELLS = (16, 18, 20, 22, 24)
PLOT_CELLS = (18, 24)

# The tables cells 16, 20 and 22 build (rounded with `round(..., n)`).
TABLES = ("df_24", "df_ens", "df_sig", "df_forensics_ic", "df_forensics_lag", "df_forensics_era", "df_r6_lb",
          "df_r6_folds")  # fmt: skip
# The books of notes-p5 §8.4, besides the 24 bases (W_24) and the 15 r6_ports entries.
NAMED_BOOKS = (
    "W_ew24", "W_f4", "W_g5_base", "W_b5", "W_g1_score", "W_admm_kal3", "W_admm_all3", "W_admm_r5", "W_admm_ew3",
    "W_admm_r5r1", "W_admm_dz0", "W_f4_ntb8", "W_f4_proj15", "W_cross_erc", "W_hier_dp", "W_sub10", "W_ret150",
    "W_core4_erc", "W_core4_150x", "W_dual_erc",
)  # fmt: skip
PF_ARRAYS = ("r1_np", "adv_np", "sig_np", "bet_np", "rf_np", "pr_f4", "v20", "v63", "sc_vt", "sc_sm", "X_ff", "rf_oos",
             "g5_r2", "g5_r5", "r5b_r5", "ldv_np", "fl_r5_ref", "m_pre", "m_st", "m_po", "oos_dates")  # fmt: skip
PF_FRAMES = (
    "R2_24_df", "sch_1d", "sch_5d", "grp_f4", "sch_f4_l1", "sch_f4", "rk3", "z_raw", "z_r1", "z_r5", "z_ew3",
    "z_all3_ema3", "z_all3_kal", "z_r5r1_ema3", "R5_cr", "s_admm", "s_f4", "grp_dp", "s_l1", "s_hier", "z_raw_f",
    "z_r1_f", "z_r5_f", "z_ew3_f", "z_kal3_f", "z_r1r5_f", "r6_r5_pool", "sch_core4", "sch_dual",
)  # fmt: skip
BACKTESTS = ("BTS2", "BTS5", "R6_BT2", "R6_BT5")  # {name: backtest_weights_daily_full's {series name: Series}}
PF_SCALARS = ("folds_oos",)
# build_or_load_dataset's locals kept by the line tracer (the latest reference; `calendar`: the first, uncut one).
TRACED = ("calendar", "all_ids", "first_idx", "last_idx", "pit_start_idx", "cut", "refreshes", "u_rows",
          "active_ids", "mem_all", "r_mkt_pit_1d", "mats", "sec_hist")  # fmt: skip
FIRST_SEEN = ("calendar",)


# --- dump helpers (also imported by tests/oracle/nb298.py to read the dumps) ----------------------------------------


def _jsonable(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


def write_frame(directory: Path, name: str, obj: pd.DataFrame | pd.Series) -> None:
    """obj to directory/<name>.parquet. Parquet needs string column labels and stores no seconds unit (datetime64[s]
    reads back as [ms]): the real labels, their dtype and name, the datetime dtypes of the index and of the columns,
    and a series' name go to directory/<name>.json, which read_frame applies. The read-back is checked exactly."""
    directory.mkdir(parents=True, exist_ok=True)
    is_series = isinstance(obj, pd.Series)
    frame = obj.to_frame(name="__series__") if is_series else obj
    side = {"kind": "series" if is_series else "frame"}
    if is_series:
        side["series_name"] = _jsonable(obj.name)
    if isinstance(frame.index, pd.DatetimeIndex):
        side["index_dtype"] = str(frame.index.dtype)
    side["datetime_columns"] = {str(c): str(t) for c, t in frame.dtypes.items() if pd.api.types.is_datetime64_dtype(t)}
    cols = frame.columns
    if not all(isinstance(c, str) for c in cols):
        side["columns"] = {"values": _jsonable(cols.tolist()), "dtype": str(cols.dtype), "name": _jsonable(cols.name)}
        frame = frame.set_axis([str(c) for c in cols], axis=1)
    frame.to_parquet(directory / f"{name}.parquet")
    (directory / f"{name}.json").write_text(json.dumps(side))
    back = read_frame(directory, name)
    if is_series:
        pd.testing.assert_series_equal(back, obj, check_exact=True)
    else:
        pd.testing.assert_frame_equal(back, obj, check_exact=True)


def read_frame(directory: Path, name: str) -> pd.DataFrame | pd.Series:
    directory = Path(directory)
    frame = pd.read_parquet(directory / f"{name}.parquet")
    side_path = directory / f"{name}.json"
    side = json.loads(side_path.read_text()) if side_path.is_file() else {"kind": "frame"}
    if "index_dtype" in side:
        frame.index = frame.index.astype(side["index_dtype"])
    for col, dtype in side.get("datetime_columns", {}).items():
        frame[col] = frame[col].astype(dtype)
    if "columns" in side:
        c = side["columns"]
        frame.columns = pd.Index(c["values"], dtype=c["dtype"], name=c["name"])
    if side["kind"] == "series":
        return frame["__series__"].rename(side["series_name"])
    return frame


def _to_numpy(value: Any) -> np.ndarray | None:
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    if isinstance(value, (pd.DatetimeIndex, pd.Index)):
        return value.to_numpy()
    if isinstance(value, np.ndarray) and value.dtype != object:
        return value
    return None


def _save_npz(path: Path, arrays: dict[str, np.ndarray], *, compressed: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    (np.savez_compressed if compressed else np.savez)(path, **arrays)


# --- loader ---------------------------------------------------------------------------------------------------------


def _refuse(msg: str) -> None:
    sys.exit(f"nb298_driver: refusing to run: {msg}")


@functools.cache
def notebook_cells() -> list[str | None]:
    """The code text of each cell of the frozen notebook (None for markdown), after checking its sha256."""
    raw = NOTEBOOK.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != NOTEBOOK_SHA256:
        _refuse(f"{NOTEBOOK} has sha256 {digest}, not the frozen {NOTEBOOK_SHA256}")
    nb = json.loads(raw)
    return ["".join(c["source"]) if c["cell_type"] == "code" else None for c in nb["cells"]]


def _targets(node: ast.expr) -> set[str]:
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, (ast.Tuple, ast.List)):
        return set().union(*(_targets(e) for e in node.elts))
    return {"<not a name>"}


def _cell2_constants_only(src: str) -> ast.Module:
    tree = ast.parse(src)
    body = []
    for st in tree.body:
        if isinstance(st, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
            body.append(st)
        elif isinstance(st, ast.Assign) and all(_targets(t) <= CELL2_CONSTANTS for t in st.targets):
            body.append(st)
    tree.body = body
    kept = {n for st in body if isinstance(st, ast.Assign) for t in st.targets for n in _targets(t)}
    if kept != CELL2_CONSTANTS:
        raise RuntimeError(f"cell 2 constants changed: missing {sorted(CELL2_CONSTANTS - kept)}")
    return tree


def _definitions_only(src: str, cell: int) -> ast.Module:
    tree = ast.parse(src)
    defs = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)
    work = [ast.unparse(st) for st in tree.body if not isinstance(st, defs)]
    if cell in CELL_WORK and work != CELL_WORK[cell]:
        raise RuntimeError(f"cell {cell}: unexpected top-level work {work}")
    tree.body = [st for st in tree.body if isinstance(st, defs)]
    return tree


def _exec(ns: dict, tree: ast.Module, cell: int) -> None:
    exec(compile(tree, f"<nb298 cell {cell}>", "exec"), ns)


class PlotStub:
    """matplotlib stand-in. Each `plt.subplots` call gets a fresh 2x2 object array of axis mocks (np.array of mocks
    would iterate them), tagged with the cell being run, so the calls on every axis can be read back."""

    def __init__(self) -> None:
        from unittest.mock import MagicMock

        self._mock = MagicMock
        self.cell: int | None = None
        self.figures: list[tuple[int | None, np.ndarray]] = []
        self.plt = MagicMock(name="plt")
        self.plt.subplots.side_effect = self._subplots
        mpl = types.ModuleType("matplotlib")
        mpl.pyplot = self.plt
        sys.modules["matplotlib"] = mpl
        sys.modules["matplotlib.pyplot"] = self.plt

    def _subplots(self, *args, **kwargs):
        if args[:2] != (2, 2):
            raise RuntimeError(f"plt.subplots{args}: the stub only builds the notebook's 2x2 grids")
        axes = np.empty(4, dtype=object)
        for i in range(4):
            axes[i] = self._mock(name=f"cell{self.cell}_ax{i}")
        axes = axes.reshape(2, 2)
        self.figures.append((self.cell, axes))
        return self._mock(name="fig"), axes


def load_namespace(args: dict, workdir: Path, stage: str, *, upto: int) -> tuple[dict, PlotStub]:
    """Cells 2 (constants), the overrides and environment, 4 and 6 (definitions); cell 14 too when upto >= 14."""
    import torch

    stub = PlotStub()
    cells = notebook_cells()
    ns: dict = {"__name__": "nb298"}
    _exec(ns, _cell2_constants_only(cells[2]), 2)
    overrides = args.get("overrides", {})
    unknown = sorted(set(overrides) - CELL2_CONSTANTS)
    if unknown:
        raise SystemExit(f"nb298_driver: {unknown} is not a cell-2 constant")
    ns.update(overrides)
    out_dir = workdir / "nb_out" / stage
    shutil.rmtree(out_dir, ignore_errors=True)
    (out_dir / "checkpoints").mkdir(parents=True)
    threads = int(args.get("threads", 4))
    ns.update(
        IN_COLAB=False,
        WAREHOUSE=str(_warehouse(args, workdir, must_exist=stage != "nb_units")),
        OUT_DIR=out_dir,
        CKPT_DIR=out_dir / "checkpoints",
        CACHE_FILE=out_dir / CACHE_NAME,
        DEVICE=torch.device("cpu"),
        USE_AMP=False,
        N_THREADS=threads,
    )
    torch.set_num_threads(threads)
    _exec(ns, _definitions_only(cells[4], 4), 4)
    _exec(ns, _definitions_only(cells[6], 6), 6)
    if upto >= 14:
        _exec(ns, ast.parse(cells[14]), 14)
    return ns, stub


def _warehouse(args: dict, workdir: Path, *, must_exist: bool) -> Path:
    # The notebook's cell 2 would search the repo for data/warehouse/russell1000.duckdb, and _load_eval_context falls
    # back to that relative path when WAREHOUSE does not exist: only a copy inside the workdir is accepted.
    if not args.get("warehouse"):
        _refuse("no warehouse in the stage args")
    path = Path(args["warehouse"]).resolve()
    if not path.is_relative_to(workdir.resolve()):
        _refuse(f"warehouse {path} is not inside the workdir {workdir.resolve()}")
    if must_exist and not path.is_file():
        _refuse(f"warehouse {path} does not exist")
    return path


def _constants(ns: dict) -> dict:
    return {k: _jsonable(ns[k]) for k in sorted(CELL2_CONSTANTS)}


def _meta(stage: str, args: dict, ns: dict, **extra) -> dict:
    return {
        "stage": stage,
        "notebook_sha256": NOTEBOOK_SHA256,
        "overrides": _jsonable(args.get("overrides", {})),
        "threads": int(args.get("threads", 4)),
        "constants": _constants(ns),
        **extra,
    }


# --- data -----------------------------------------------------------------------------------------------------------


def run_data(ns: dict) -> tuple[dict, Any, dict]:
    """build_or_load_dataset + setup_dataset, with a line tracer on build_or_load_dataset keeping its locals before
    the function deletes them (notes-p5 §1.3 step 5)."""
    if Path(ns["CACHE_FILE"]).exists():
        raise RuntimeError("a cache file exists: build_or_load_dataset would load it instead of building")
    cap: dict = {}
    code = ns["build_or_load_dataset"].__code__

    def local(frame, event, arg):
        loc = frame.f_locals
        for name in TRACED:
            if name in loc and not (name in FIRST_SEEN and name in cap):
                cap[name] = loc[name]
        return local

    def tracer(frame, event, arg):
        return local if frame.f_code is code else None

    sys.settrace(tracer)
    try:
        cache = ns["build_or_load_dataset"]()
    finally:
        sys.settrace(None)
    ns["DS"] = ns["setup_dataset"](cache)
    missing = set(TRACED) - cap.keys()
    if missing:
        raise RuntimeError(f"tracer missed {sorted(missing)}")
    return cache, ns["DS"], cap


def dump_data(out: Path, ns: dict, cache: dict, ds: Any, cap: dict) -> dict:
    _save_npz(out / "cache.npz", {k: v for k, v in cache.items() if isinstance(v, np.ndarray)})
    ds_arrays, ds_meta = {}, {}
    for key, value in vars(ds).items():
        if key == "Y_map":
            ds_arrays.update({f"Y_map__{t}": _to_numpy(v) for t, v in value.items()})
        elif (arr := _to_numpy(value)) is not None:
            ds_arrays[key] = arr
        else:
            ds_meta[key] = _jsonable(value)
    _save_npz(out / "DS.npz", ds_arrays)
    trace = {
        "calendar": cap["calendar"],
        "all_ids": cap["all_ids"],
        "refreshes": np.asarray(cap["refreshes"], dtype=np.int64),
        "mem_all": cap["mem_all"],
        "r_mkt_pit_1d": _to_numpy(cap["r_mkt_pit_1d"]),
        **{f"mats__{k}": v for k, v in cap["mats"].items()},
    }
    _save_npz(out / "trace.npz", trace)
    u = cap["u_rows"]
    pd.DataFrame({
        "r_date": np.array([r[0] for r in u], dtype="datetime64[D]"),
        "until": np.array([r[1] for r in u], dtype="datetime64[D]"),
        "slot": np.array([r[2] for r in u], dtype=np.int64),
        "sid": np.array([r[3] for r in u], dtype=np.int64),
        "is_pad": np.array([r[4] for r in u], dtype=bool),
    }).to_parquet(out / "u_rows.parquet")
    cap["sec_hist"].write_parquet(out / "sec_hist.parquet")
    folds = {}
    for purge in sorted({int(e["purge"]) for e in ns["EXPERIMENTS"].values()}):
        for f in ns["build_walk_forward_folds"](ds.decision_indices, ds.calendar, purge=purge):
            for part in ("train", "val", "test"):
                folds[f"purge{purge}__{f['name']}__{part}"] = np.asarray(f[part])
    _save_npz(out / "folds.npz", folds)
    return {
        "FEATURES": list(cache["FEATURES"]),
        "cfg_tag": cache["cfg_tag"],
        "DS": ds_meta,
        "trace": {k: int(cap[k]) for k in ("first_idx", "last_idx", "pit_start_idx", "cut")},
    }


# --- stages ---------------------------------------------------------------------------------------------------------


def stage_nb_data(workdir: Path, args: dict, out: Path) -> dict:
    ns, _ = load_namespace(args, workdir, "nb_data", upto=6)
    t0 = time.time()
    cache, ds, cap = run_data(ns)
    t_data = time.time() - t0
    return _meta("nb_data", args, ns, **dump_data(out, ns, cache, ds, cap), timings={"data": t_data})


def stage_nb_train(workdir: Path, args: dict, out: Path) -> dict:
    """run_experiment(role) per role with N_SEEDS set per role (read at call time); the final-production model of
    cell 8 is not trained (P5-4)."""
    import torch

    roles = args.get("roles")
    if not roles:
        _refuse("nb_train needs `roles` ({role: n_seeds})")
    ns, _ = load_namespace(args, workdir, "nb_train", upto=6)
    if ns["RESUME"]:
        _refuse("RESUME=True would reuse files of an earlier run")
    run_data(ns)
    timings = {}
    for role, n_seeds in roles.items():
        ns["N_SEEDS"] = int(n_seeds)
        t0 = time.time()
        _preds, _alpha, folds = ns["run_experiment"](role)
        timings[role] = time.time() - t0
        _save_npz(out / f"folds__{role}.npz",
                  {f"{f['name']}__{part}": np.asarray(f[part]) for f in folds for part in ("train", "val", "test")})
    nb_out, ckpt = Path(ns["OUT_DIR"]), Path(ns["CKPT_DIR"])
    for role in roles:
        for path in [nb_out / f"predictions_{role}.parquet", nb_out / f"gate_alpha_{role}.parquet",
                     *sorted(nb_out.glob(f"hist_{role}_fold_*.json"))]:
            shutil.copyfile(path, out / path.name)
        for path in sorted(ckpt.glob(f"model_{role}_fold_*_seed*.pt")):
            payload = torch.load(path, map_location="cpu", weights_only=False)
            fold, seed = path.stem[len(f"model_{role}_"):].rsplit("_seed", 1)
            stem = f"ckpt__{role}__{fold}__seed{seed}"
            _save_npz(out / f"{stem}.npz", {k: v.numpy() for k, v in payload["state_dict"].items()})
            (out / f"{stem}.json").write_text(json.dumps(_jsonable({k: v for k, v in payload.items()
                                                                     if k != "state_dict"}), indent=2))
    return _meta("nb_train", args, ns, roles=_jsonable(roles), timings=timings)


def _record_plots(stub: PlotStub, arrays: dict, calls: list) -> None:
    for fig_i, (cell, axes) in enumerate(stub.figures):
        for ax_i, ax in enumerate(axes.ravel()):
            for call_i, (method, cargs, ckwargs) in enumerate(ax.method_calls):
                key = f"c{cell}_fig{fig_i}_ax{ax_i}_{call_i:03d}"
                entry = {"key": key, "cell": cell, "fig": fig_i, "ax": ax_i, "method": method, "args": [], "kwargs": {}}
                for slot, value in [*((str(i), v) for i, v in enumerate(cargs)), *ckwargs.items()]:
                    if isinstance(value, (np.ndarray, pd.Series, pd.Index, list, tuple)):
                        arr = np.asarray(value)
                        arrays[f"{key}__{slot}"] = arr.astype(str) if arr.dtype == object else arr
                        rec = {"array": f"{key}__{slot}"}
                    else:
                        rec = _jsonable(value)
                    if slot.isdigit():
                        entry["args"].append(rec)
                    else:
                        entry["kwargs"][slot] = rec
                calls.append(entry)


def _books(ns: dict) -> dict[str, np.ndarray]:
    books = {f"W_24__{k}": v for k, v in ns["W_24"].items()}
    books.update({k: ns[k] for k in NAMED_BOOKS})
    books.update({f"r6_ports__{k}": v[1] for k, v in ns["r6_ports"].items()})
    return books


def _book_maps(ns: dict, books: dict[str, np.ndarray]) -> dict:
    # A dict entry points at the first books.npz key holding the same array object (the notebook shares them).
    first: dict[int, str] = {}
    for key, arr in books.items():
        first.setdefault(id(arr), key)
    return {
        "cr_pool": {k: {"book": first[id(v)]} for k, v in ns["cr_pool"].items()},
        "final_portfolios": {k: {"group": g, "book": first[id(v)]} for k, (g, v) in ns["final_portfolios"].items()},
        "r6_ports": {k: {"group": g, "book": first[id(v)]} for k, (g, v) in ns["r6_ports"].items()},
    }


def _dump_pca(path: Path, cache: tuple) -> None:
    V_list, lam_list = cache
    arrays, source, seen = {}, np.full(len(V_list), -1, dtype=np.int64), {}
    for t, V in enumerate(V_list):
        if V is None:
            continue
        if id(V) not in seen:
            i = seen[id(V)] = len(seen)
            arrays[f"V_{i}"], arrays[f"lam_{i}"] = V, lam_list[t]
            arrays[f"t_{i}"] = np.int64(t)
        source[t] = seen[id(V)]
    arrays["source"] = source
    _save_npz(path, arrays)


def stage_nb_portfolio(workdir: Path, args: dict, out: Path) -> dict:
    preds_dir = args.get("preds_dir")
    if not preds_dir:
        _refuse("nb_portfolio needs `preds_dir` (predictions_<role>.parquet for raw_t1, risk_t1, risk_t5)")
    ns, stub = load_namespace(args, workdir, "nb_portfolio", upto=14)
    # The unbroken notebook (notes-p5 §1.3 step 7): cell 8 puts run_experiment's in-memory frames in PREDS_MAP and
    # cell 16 reads them from there. Those frames carry `date` as datetime64[s] (from the datetime64[D] calendar);
    # parquet has no seconds unit and reads back as [ms], so the cast restores the in-memory dtype and with it
    # CTX.dates and every frame index of this stage. The other columns read back with their in-memory dtypes.
    preds_map = {}
    for role in ("raw_t1", "risk_t1", "risk_t5"):
        frame = pd.read_parquet(Path(preds_dir) / f"predictions_{role}.parquet")
        frame["date"] = frame["date"].astype("datetime64[s]")
        preds_map[role] = frame
    ns["PREDS_MAP"] = preds_map
    timings = {}
    t0 = time.time()
    run_data(ns)
    timings["data"] = time.time() - t0

    def run_cells(tag: str) -> None:
        for cell in PORTFOLIO_CELLS:
            stub.cell = cell
            t = time.time()
            _exec(ns, ast.parse(notebook_cells()[cell]), cell)
            timings[f"{tag}_cell{cell}"] = time.time() - t

    run_cells("pass1")
    books = _books(ns)
    _save_npz(out / "books.npz", books, compressed=True)
    (out / "books.json").write_text(json.dumps(_book_maps(ns, books), indent=2))
    ctx = ns["CTX"]
    arrays = {"CTX.dates": ctx.dates.to_numpy(), "CTX.security_ids": ctx.security_ids, "CTX.sectors": ctx.sectors}
    arrays.update({k: _to_numpy(ns[k]) for k in PF_ARRAYS})
    _save_npz(out / "arrays.npz", arrays)
    frames = out / "frames"
    for role, frame in ctx.scores.items():
        write_frame(frames, f"CTX.scores__{role}", frame)
    for attr in ("ret1d_df", "sigma_prev_df", "beta60_df", "adv20_df", "ff6_df", "fold_ser"):
        write_frame(frames, f"CTX.{attr}", getattr(ctx, attr))
    for name in PF_FRAMES:
        write_frame(frames, name, ns[name])
    for bts in BACKTESTS:
        for k, series in ns[bts].items():
            # Five series on one index: one frame, a column per series (gross, net, net_allin, traded, gross_exp).
            write_frame(frames, f"{bts}__{k}", pd.DataFrame(series))
    _dump_pca(out / "pca.npz", ns["PCA252_CACHE"])
    for name in TABLES:
        write_frame(out / "tables_rounded", name, ns[name])
    plot_arrays, plot_calls = {}, []
    _record_plots(stub, plot_arrays, plot_calls)
    _save_npz(out / "plots.npz", plot_arrays)
    (out / "plots.json").write_text(json.dumps(plot_calls, indent=1))
    scalars = {k: _jsonable(ns[k]) for k in PF_SCALARS}

    # Pass 2: the unrounded tables. `round` is looked up in the namespace before the builtins (P3's oracle trick).
    ns["round"] = lambda x, ndigits=None: x
    stub.figures.clear()
    run_cells("pass2")
    for name in TABLES:
        write_frame(out / "tables_unrounded", name, ns[name])
    again = _books(ns)
    differ = sorted(k for k in books if not np.array_equal(books[k], again[k], equal_nan=True))
    if differ:
        raise RuntimeError(f"the second pass built different books: {differ}")
    return _meta("nb_portfolio", args, ns, scalars=scalars, timings=timings, pass2_books_equal=not differ,
                 T=len(ctx.dates), N=len(ctx.security_ids))


def _unit_arg(value: Any, case_arrays: dict[str, np.ndarray], done: dict[str, Any]) -> Any:
    """A json kwarg, or one of the markers for arguments json and npz cannot carry (each names case arrays, which
    are then not passed as kwargs themselves): {"__ref__": case} is the return value of an earlier case (a PCA
    cache), {"__list__": [array, ...]} a list of arrays, {"__namespace__": {attr: array}} a SimpleNamespace (CTX)."""
    if isinstance(value, dict) and len(value) == 1:
        ((tag, spec),) = value.items()
        if tag == "__ref__":
            return done[spec]
        if tag == "__list__":
            return [case_arrays.pop(name) for name in spec]
        if tag == "__namespace__":
            return types.SimpleNamespace(**{attr: case_arrays.pop(name) for attr, name in spec.items()})
    return value


def stage_nb_units(workdir: Path, args: dict, out: Path) -> dict:
    """Crafted calls of single notebook functions. `cases` is {case: {"fn": name, "kwargs": {json values}}}; array
    arguments come from workdir/units_in/arrays.npz (`<case>__<arg>`), frame arguments from workdir/units_in/frames
    (`<case>__<arg>`, written with write_frame); `_unit_arg` lists the markers for list, namespace and earlier-case
    arguments. Cells 2, 4, 6, 14 and the definitions of cell 20 are loaded. A list output (the PCA cache's) is saved
    item by item as `<key>_<i>`, a None item as a json null."""
    import torch

    cases = args.get("cases") or {}
    ns, _ = load_namespace(args, workdir, "nb_units", upto=14)
    _exec(ns, _definitions_only(notebook_cells()[20], 20), 20)
    units_in = workdir / "units_in"
    arrays_in = dict(np.load(units_in / "arrays.npz")) if (units_in / "arrays.npz").is_file() else {}
    frames_in = units_in / "frames"
    results, scalars, done = {}, {}, {}
    for case, spec in cases.items():
        case_arrays = {k.split("__", 1)[1]: v for k, v in arrays_in.items() if k.split("__", 1)[0] == case}
        kwargs = {k: _unit_arg(v, case_arrays, done) for k, v in spec.get("kwargs", {}).items()}
        kwargs.update(case_arrays)
        if frames_in.is_dir():
            for p in sorted(frames_in.glob(f"{case}__*.parquet")):
                kwargs[p.stem.split("__", 1)[1]] = read_frame(frames_in, p.stem)
        value = done[case] = ns[spec["fn"]](**kwargs)
        parts = value if isinstance(value, tuple) else (value,)
        for i, part in enumerate(parts):
            key = f"{case}__out" if not isinstance(value, tuple) else f"{case}__out{i}"
            if isinstance(part, (pd.DataFrame, pd.Series)):
                write_frame(out / "frames", key, part)
            elif isinstance(part, (torch.Tensor, np.ndarray)):
                results[key] = _to_numpy(part)
            elif isinstance(part, list) and all(x is None or isinstance(x, np.ndarray) for x in part):
                for j, item in enumerate(part):
                    if item is None:
                        scalars[f"{key}_{j}"] = None
                    else:
                        results[f"{key}_{j}"] = item
            else:
                scalars[key] = _jsonable(part)
    _save_npz(out / "units_out.npz", results)
    return _meta("nb_units", args, ns, scalars=scalars)


STAGES = {
    "nb_data": stage_nb_data,
    "nb_train": stage_nb_train,
    "nb_portfolio": stage_nb_portfolio,
    "nb_units": stage_nb_units,
}


def main(stage: str, workdir: Path) -> None:
    if stage not in STAGES:
        _refuse(f"unknown stage {stage!r}; stages: {sorted(STAGES)}")
    args_path = workdir / f"{stage}_args.json"
    if not args_path.is_file():
        _refuse(f"{args_path} is missing")
    args = json.loads(args_path.read_text())
    out = workdir / "out" / stage
    shutil.rmtree(out, ignore_errors=True)
    # Checked before anything is written, so a refused run leaves no dump directory.
    _warehouse(args, workdir, must_exist=stage != "nb_units")
    out.mkdir(parents=True)
    meta = STAGES[stage](workdir, args, out)
    (out / "meta.json").write_text(json.dumps(_jsonable(meta), indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    os.environ.setdefault("POLARS_MAX_THREADS", "4")
    main(sys.argv[1], Path(sys.argv[2]).resolve())
