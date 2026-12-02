"""Helpers for the parity tests (P1 data, P2 model): qam is compared bit for bit with outputs captured from v27."""
from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from qam.portfolio.strategies.base import KNOWN_ROLE_TARGETS
from tests.oracle.runner import ORACLE_ROOT, SYNTH, _merge, run_oracle


@dataclass(frozen=True)
class TraceConfig:
    """One `dataset_trace` run: which synthetic warehouse fixture, and the v27 overrides on top of v27_synth.yaml."""

    warehouse: str
    overrides: Mapping[str, Any] = field(default_factory=dict)


TRACE_CONFIGS: dict[str, TraceConfig] = {
    "default": TraceConfig("synth_warehouse"),
    "padding": TraceConfig("synth_warehouse", {"data": {"top_k": 60, "buffer_ratio": 0.25, "ttl_days": 20}}),
    "robust": TraceConfig("synth_warehouse", {"data": {"feature_norm": "robust"}}),
    "mkt15": TraceConfig("synth_warehouse", {"data": {"mkt_windows": [1, 5]}}),
    "wide": TraceConfig("synth_warehouse_wide", {"data": {"top_k": 120}}),
    # The last row before the default's refresh at row 990 (about 96 rows before the default test_end),
    # so that refresh and the ids it adds drop out. Compared with `default`, it shows that the end date
    # changes past values: active_ids → r_mkt → beta_60/idio_vol_20, and RankGauss ties.
    "earlier_end": TraceConfig("synth_warehouse", {"data": {"test_end": "2018-10-18"}}),
}


def v27_config(v27_overrides: Mapping[str, Any]) -> dict:
    """The config v27 runs with: v27.yaml, then v27_synth.yaml, then the overrides (as run_oracle merges them)."""
    cfg = yaml.safe_load((ORACLE_ROOT / "config" / "v27.yaml").read_text())
    cfg = _merge(cfg, yaml.safe_load(SYNTH.read_text()))
    return _merge(cfg, v27_overrides)


def qam_data_section(v27_overrides: Mapping[str, Any]) -> dict:
    """The qam `data:` section equivalent to a v27 run with these overrides (run_oracle's form: {"data": {...}})."""
    d = v27_config(v27_overrides)["data"]
    return {
        "period": {"start": str(d["start_date"]), "end": str(d["test_end"])},
        "universe": {
            "top_k": int(d["top_k"]),
            "buffer": float(d["buffer_ratio"]),
            "refresh_days": int(d["ttl_days"]),
            "dv_window": int(d["x_win"]),
            "history_window": int(d["y_win"]),
            "burn_in_rows": 0,  # v27 has no burn-in
        },
        "features": {"name": "v27_f34", "params": {}},
        "market_state": {"name": "v27_mkt7", "params": {"windows": [int(w) for w in d["mkt_windows"]]}},
        "normalizer": {"name": str(d["feature_norm"])},
    }


def assert_bitexact(qam: np.ndarray, oracle: np.ndarray, name: str) -> None:
    """Same dtype, same shape, and equal cell by cell (NaN equals NaN). No tolerance."""
    qam, oracle = np.asarray(qam), np.asarray(oracle)
    assert qam.dtype == oracle.dtype, f"{name}: dtype {qam.dtype} != oracle {oracle.dtype}"
    assert qam.shape == oracle.shape, f"{name}: shape {qam.shape} != oracle {oracle.shape}"
    equal_nan = qam.dtype.kind in "fc"
    if np.array_equal(qam, oracle, equal_nan=equal_nan):
        return
    same = qam == oracle
    if equal_nan:
        same |= np.isnan(qam) & np.isnan(oracle)
    diff = np.argwhere(~same)
    first = tuple(int(i) for i in diff[0])
    raise AssertionError(
        f"{name}: {len(diff)} cells differ; first at {first}: qam {qam[first]!r} vs oracle {oracle[first]!r}"
    )


def run_units(
    cases: Mapping[str, Mapping[str, np.ndarray]], *, workdir: Path, threads: int | None = None
) -> dict[str, dict[str, np.ndarray]]:
    """Run v27's primitives on crafted inputs (driver stage `units`; see its docstring for the keys).

    `threads` pins torch's thread count in the oracle subprocess; the model (`md_*`) cases require it, and the
    qam side of such a test must pin the same (PARITY_THREADS). Returns {case: {output: array}}.
    """
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    flat = {}
    for case, args in cases.items():
        if "__" in case:
            raise ValueError(f"case name {case!r} must not contain '__'")
        for arg, value in args.items():
            flat[f"{case}__{arg}"] = np.asarray(value)
    np.savez(workdir / "units_in.npz", **flat)
    # The units stage never opens the warehouse; the path only fills v27's config.
    out = run_oracle(
        "units",
        warehouse=workdir / "unused.duckdb",
        workdir=workdir,
        args=None if threads is None else {"threads": int(threads)},
    )
    result: dict[str, dict[str, np.ndarray]] = {case: {} for case in cases}
    for path in sorted(out.glob("*__*.npy")):
        case, name = path.stem.split("__", 1)
        result[case][name] = np.load(path, allow_pickle=False)
    return result


def trace_overrides(config_id: str) -> dict:
    return copy.deepcopy(dict(TRACE_CONFIGS[config_id].overrides))


# parity: torch CPU kernels give different bits with a different thread count (notes-p2 T18: 1 vs 6 threads moved
# trained z-scores by up to 0.55), so the oracle subprocess and every qam model parity test pin this same count.
PARITY_THREADS = 4

_SMALL_MODEL = {"hidden_dim": 16, "heads": 2}


@dataclass(frozen=True)
class TrainRun:
    """One oracle `train` run: warehouse fixture, v27 overrides on top of v27_synth.yaml, experiment, seeds."""

    warehouse: str
    overrides: Mapping[str, Any]
    experiment: str = "risk_t5"
    n_seeds: int = 1


# notes-p2 §8.3. The model is shrunk to hidden 16 / 2 heads; 2 LSTM and 2 transformer layers stay, so the
# inter-layer dropout and the deep-copied transformer layers are exercised.
_TRAIN_WIDE = {
    "data": {"top_k": 120},
    "model": _SMALL_MODEL,
    "train": {"max_epochs": 8, "patience": 4, "lr": 0.003, "train_subsample": 100},
}

TRAIN_CONFIGS: dict[str, TrainRun] = {
    # Main parity config: real tail-IC days at min_stocks 20 / tail_q 0.05, early stops, LR halving, randperm.
    "train_wide": TrainRun("synth_warehouse_wide", _TRAIN_WIDE, n_seeds=2),
    # The other two roles of the P3 portfolio_wide setup (notes-p3 §9.3), on the same data as train_wide.
    "train_wide_raw_t1": TrainRun("synth_warehouse_wide", _TRAIN_WIDE, experiment="raw_t1"),
    "train_wide_risk_t1": TrainRun("synth_warehouse_wide", _TRAIN_WIDE, experiment="risk_t1"),
    # fold_01 has no day with min_stocks valid names: zero-loss AdamW steps (T1) and the -1.5 sentinel (T4).
    "train_degenerate": TrainRun("synth_warehouse", {"model": _SMALL_MODEL}),
}


def train_overrides(config_id: str) -> dict:
    return copy.deepcopy(dict(TRAIN_CONFIGS[config_id].overrides))


def run_train(config_id: str, *, warehouse: Path, workdir: Path) -> Path:
    """Run the oracle `train` stage for a TRAIN_CONFIGS id, pinned to PARITY_THREADS; returns out/train."""
    cfg = TRAIN_CONFIGS[config_id]
    return run_oracle(
        "train",
        warehouse=warehouse,
        workdir=workdir,
        overrides=train_overrides(config_id),
        args={"experiment": cfg.experiment, "n_seeds": cfg.n_seeds, "threads": PARITY_THREADS},
    )


def qam_model_sections(v27_overrides: Mapping[str, Any], *, experiment: str = "risk_t5", n_seeds: int = 1) -> dict:
    """The qam model-experiment sections after `data:` equivalent to v27's `run_experiment(experiment, n_seeds=...)`
    with these overrides (run_oracle's form). Pair with qam_data_section for a whole experiment."""
    cfg = v27_config(v27_overrides)
    d, m, t = cfg["data"], cfg["model"], cfg["train"]
    spec = cfg["experiments"][experiment]
    # qam keeps these as constants (MIN_CROSS_SECTION; v27's hard-coded grad clip): a config it cannot express.
    if int(t["min_stocks"]) != 20:
        raise ValueError(f"train.min_stocks {t['min_stocks']}: qam fixes min_stocks at 20 (MIN_CROSS_SECTION)")
    subsample = int(t["train_subsample"])
    halflife = int(t["time_decay_halflife"])
    return {
        "inputs": {"lookback": int(d["lookback"]), "max_missing": int(d["max_missing"])},
        "splits": {
            "test_start": str(d["test_start"]),
            "n_folds": int(d["n_folds"]),
            "val_days": int(t["val_days"]),
            "embargo": int(t["embargo"]),
        },
        "architecture": {
            "name": "gated_lstm_transformer",
            "params": {
                "hidden": int(m["hidden_dim"]),
                "lstm_layers": int(m["lstm_layers"]),
                "tfm_layers": int(m["tfm_layers"]),
                "heads": int(m["heads"]),
                "dropout": float(m["dropout"]),
                "gate_temp": float(m["gate_temp"]),
            },
        },
        "loss": {"name": "soft_rank_spearman", "params": {"tau": float(t["soft_tau"])}},
        "selection": {
            "name": "ic_plus_tail",
            "params": {"tail_q": float(t["tail_q"]), "lam": float(t["tail_ic_lambda"])},
        },
        "calibration": {"name": "cs_zscore"},
        "training": {
            "target": str(spec["target"]),
            "seed": int(t["seed"]),
            "n_seeds": int(n_seeds),
            "max_epochs": int(t["max_epochs"]),
            "patience": int(t["patience"]),
            "lr": float(t["lr"]),
            "weight_decay": float(t["weight_decay"]),
            "grad_clip": 1.0,  # hard-coded in v27 (trainer.py clip_grad_norm_)
            "batch_dates": int(t["batch_dates"]),
            "shuffle": True,
            # v27 subsamples only when train_subsample < top_k (T12); otherwise it is qam's null.
            "subsample_stocks": subsample if subsample < int(d["top_k"]) else None,
            # v27 weights days only `if halflife`: 0 means no recency weights.
            "time_decay_halflife": halflife or None,
        },
        "evaluation": {"target": str(spec["eval_target"]), "tail_q": float(t["tail_q"])},
    }


# --- P3: portfolio ------------------------------------------------------------------------------------------------

PORTFOLIO_ROLES = ("raw_t1", "risk_t1", "risk_t5")  # v27's EXPERIMENTS_V7, in YAML order
ROLE_TARGETS = KNOWN_ROLE_TARGETS  # plan Q3; the one table, shared with the strategies
# The 13 series of v27's backtest_weights_daily (SI:67-81), in its order.
BT_SERIES = (
    "gross", "net", "net_allin", "traded", "tc", "borrow", "fin", "impact",
    "long_exp", "short_exp", "gross_exp", "net_exp", "eff_n",
)  # fmt: skip


@dataclass(frozen=True)
class PortfolioConfig:
    """One oracle portfolio setup (notes-p3 §9.3): the warehouse fixture, the v27 overrides of the data the roles
    were built on (run_oracle's form), and per role the TRAIN_CONFIGS id that trained it (None: crafted
    predictions written by the test from the oracle `dataset` stage)."""

    warehouse: str
    overrides: Mapping[str, Any] = field(default_factory=dict)
    roles: Mapping[str, str] | None = None


PORTFOLIO_CONFIGS: dict[str, PortfolioConfig] = {
    # risk_t5 reuses train_wide (2 seeds): v27's portfolio stage reads predictions only (plan Q12).
    "portfolio_wide": PortfolioConfig(
        "synth_warehouse_wide",
        _TRAIN_WIDE,
        {"raw_t1": "train_wide_raw_t1", "risk_t1": "train_wide_risk_t1", "risk_t5": "train_wide"},
    ),
    "portfolio_crafted": PortfolioConfig("synth_warehouse"),
}


@dataclass(frozen=True)
class PortfolioOracle:
    """The v27 portfolio stages of one PORTFOLIO_CONFIGS id: `qh` the qh_v7 dir they read, `suite` and `cr` their
    out dirs (driver stage_portfolio / stage_cost_resilient), and for crafted setups the edits made (`crafted`) and
    the dataset dump the predictions came from."""

    workdir: Path
    qh: Path
    suite: Path
    cr: Path
    crafted: dict | None = None
    dataset: Path | None = None


def v27_cache_filename() -> str:
    """v27's PathConfig.cache_filename: the dataset cache its bundle reads from qh_v7 (BU:183-190)."""
    return str(v27_config({}).get("paths", {}).get("cache_filename", "dataset_top1000_f34_cache.pt"))


def portfolio_qh_files(train_outs: Mapping[str, Path]) -> dict[str, Path]:
    """qh_v7 files from oracle `train` runs ({role: out/train}): predictions, gate alpha when written, and the
    dataset cache of the raw_t1 run (every role is trained on the same data)."""
    files: dict[str, Path] = {}
    for role in PORTFOLIO_ROLES:
        alpha = Path(train_outs[role]) / "alpha"
        files[f"predictions_{role}.parquet"] = alpha / f"predictions_{role}.parquet"
        if (gate := alpha / f"gate_alpha_{role}.parquet").is_file():
            files[gate.name] = gate
    cache = Path(train_outs["raw_t1"]).parents[1] / "v27_out" / v27_cache_filename()
    missing = [str(p) for p in (*files.values(), cache) if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"oracle train outputs missing: {missing}")
    files[cache.name] = cache
    return files


def v27_test_folds(
    dataset_out: Path, workdir: Path, v27_overrides: Mapping[str, Any]
) -> dict[str, list[tuple[str, np.ndarray]]]:
    """Per role, v27's walk-forward test blocks [(fold name, calendar rows)] for the crafted predictions: its own
    build_walk_forward_folds with every argument as run_experiment passes it for that role (the function's own
    defaults are v27.yaml's full-history ones, not the run's)."""
    calendar = np.load(Path(dataset_out) / "calendar.npy")
    decision = np.load(Path(dataset_out) / "decision_indices.npy")
    cfg = v27_config(v27_overrides)
    d, t = cfg["data"], cfg["train"]
    common = {
        "fo_decision": decision,
        "fo_calendar": calendar,
        "fo_test_start": np.array(str(d["test_start"])),
        "fo_test_end": np.array(str(d["test_end"])),
        "fo_n_folds": np.int64(d["n_folds"]),
        "fo_embargo": np.int64(t["embargo"]),
        "fo_val_days": np.int64(t["val_days"]),
    }
    cases = {role: {**common, "fo_purge": np.int64(cfg["experiments"][role]["purge"])} for role in PORTFOLIO_ROLES}
    out = run_units(cases, workdir=workdir)
    return {role: [(str(f), out[role][f"{f}_test"]) for f in out[role]["fold_names"]] for role in PORTFOLIO_ROLES}


CRAFT_SEED = 7
_PREDICTION_COLUMNS = ("date", "security_id", "score", "label", "fold")


def craft_predictions(
    dataset_out: Path, folds: Mapping[str, list[tuple[str, np.ndarray]]]
) -> tuple[dict[str, Any], dict]:
    """Predictions for the `portfolio_crafted` setup (notes-p3 §9.3), as polars frames in v27's predictions schema.

    Each role scores every universe slot of its test rows: score = the forward return (raw_1d for the t1 roles,
    raw_5d for risk_t5; 0 where missing) plus Gaussian noise of 3× its spread, label = raw_1d (NaN where v27 has
    none). Then, to reach the bundle's alignment rules and the empty-book branches:
    - every role drops 3% of its rows at random (each role has rows the others lack);
    - two ids appear only in risk_t5 (dropped silently by the bundle);
    - raw_t1 keeps 15 rows on three dates (dropped from the bundle's dates, < 20 base rows), and one id has a raw_t1
      row on the first of them only (`sparse_only_base_id`: a bundle id that never has a base row);
    - 1% of raw_t1 labels and 0.5% of risk_t5 labels are NaN, 0.5% of risk_t1 scores are NaN;
    - risk_t5 keeps 12 rows on four dates after the warmup (`starved`), so the ADMM sleeves on z_r5 hold no book.
    Returns ({role: frame}, manifest of these edits with ISO dates and int ids).
    """
    import polars as pl

    d = Path(dataset_out)
    calendar = np.load(d / "calendar.npy").astype("datetime64[D]")
    ids, slots = np.load(d / "active_ids.npy"), np.load(d / "slots.npy")
    y1, y5 = np.load(d / "Y_raw_1d.npy"), np.load(d / "Y_raw_5d.npy")
    rng = np.random.default_rng(CRAFT_SEED)
    frames: dict[str, dict[str, np.ndarray]] = {}
    for role in PORTFOLIO_ROLES:
        fwd_src = y5 if role == "risk_t5" else y1
        parts = []
        for fold, rows in folds[role]:
            t, s = np.nonzero(slots[np.asarray(rows)] >= 0)
            t = np.asarray(rows)[t]
            col = slots[t, s].astype(np.int64)
            parts.append((t, col, np.full(len(t), fold, dtype=object)))
        t = np.concatenate([p[0] for p in parts])
        col = np.concatenate([p[1] for p in parts])
        fold = np.concatenate([p[2] for p in parts])
        fwd = fwd_src[t, col].astype(np.float64)
        noise = rng.normal(0.0, 3.0 * np.nanstd(fwd), len(t))
        frames[role] = {
            "date": calendar[t],
            "security_id": ids[col].astype(np.int64),
            "score": (np.nan_to_num(fwd, nan=0.0) + noise).astype(np.float32),
            "label": y1[t, col].astype(np.float32),
            "fold": fold,
        }

    def keep(role: str, mask: np.ndarray) -> None:
        frames[role] = {k: v[mask] for k, v in frames[role].items()}

    for role in PORTFOLIO_ROLES:
        keep(role, rng.random(len(frames[role]["date"])) > 0.03)
    base_ids = np.unique(frames["raw_t1"]["security_id"])
    only_r5 = np.sort(rng.choice(base_ids, 2, replace=False))
    for role in ("raw_t1", "risk_t1"):
        keep(role, ~np.isin(frames[role]["security_id"], only_r5))

    def thin(role: str, dates: np.ndarray, n: int) -> None:
        f = frames[role]
        drop = np.zeros(len(f["date"]), dtype=bool)
        for day in dates:
            hit = np.flatnonzero(f["date"] == day)
            drop[hit[n:]] = True
        keep(role, ~drop)

    base_dates = np.unique(frames["raw_t1"]["date"])
    sparse = base_dates[[30, 120, 200]]
    thin("raw_t1", sparse, 15)
    starved = base_dates[[-80, -79, -50, -20]]
    thin("risk_t5", starved, 12)
    for role, column, frac in (("raw_t1", "label", 0.01), ("risk_t5", "label", 0.005), ("risk_t1", "score", 0.005)):
        values = frames[role][column]
        values[rng.random(len(values)) < frac] = np.nan
    # One id whose only usable raw_t1 row sits on a sparse date: v27 takes the bundle's ids over every raw_t1 date
    # before the date filter (BU:155), so it is a bundle column with no base row on any kept date.
    f = frames["raw_t1"]
    on_sparse = (f["date"] == sparse[0]) & np.isfinite(f["score"]) & np.isfinite(f["label"])
    sparse_only = int(f["security_id"][on_sparse][0])
    keep("raw_t1", (f["security_id"] != sparse_only) | (f["date"] == sparse[0]))

    schema = {"date": pl.Date, "security_id": pl.Int64, "score": pl.Float32, "label": pl.Float32, "fold": pl.String}
    out = {
        role: pl.DataFrame({k: (f[k].astype(str) if k == "fold" else f[k]) for k in _PREDICTION_COLUMNS}, schema=schema)
        for role, f in frames.items()
    }
    iso = lambda days: [str(x) for x in np.datetime_as_string(days, unit="D")]  # noqa: E731
    manifest = {
        "seed": CRAFT_SEED,
        "sparse_base_dates": iso(sparse),
        "only_risk_t5_ids": [int(i) for i in only_r5],
        "sparse_only_base_id": sparse_only,
        "starved": {"role": "risk_t5", "dates": iso(starved), "rows": 12},
    }
    return out, manifest


def build_portfolio_oracle(
    config_id: str, *, warehouse: Path, workdir: Path, train_outs: Mapping[str, Path] | None = None
) -> PortfolioOracle:
    """Run v27's `portfolio` and `cost_resilient` stages for a PORTFOLIO_CONFIGS id under `workdir`.

    Trained setups take the oracle `train` outputs per role (`train_outs`, {role: out/train}); crafted ones run the
    oracle `dataset` stage and write the predictions (craft_predictions) to workdir/crafted/.
    """
    cfg = PORTFOLIO_CONFIGS[config_id]
    workdir = Path(workdir)
    crafted = dataset = None
    if cfg.roles is not None:
        for role, train_id in cfg.roles.items():
            run = TRAIN_CONFIGS[train_id]
            same_data = run.warehouse == cfg.warehouse and run.overrides["data"] == cfg.overrides["data"]
            if run.experiment != role or not same_data:
                raise ValueError(f"{config_id}: {train_id} does not train role {role} on this setup's data")
        qh_files = portfolio_qh_files(train_outs or {})
    else:
        dataset = run_oracle("dataset", warehouse=warehouse, workdir=workdir / "dataset", overrides=cfg.overrides)
        folds = v27_test_folds(dataset, workdir / "folds", cfg.overrides)
        frames, crafted = craft_predictions(dataset, folds)
        out = workdir / "crafted"
        out.mkdir(parents=True, exist_ok=True)
        qh_files = {}
        for role, frame in frames.items():
            frame.write_parquet(out / f"predictions_{role}.parquet")
            qh_files[f"predictions_{role}.parquet"] = out / f"predictions_{role}.parquet"
        (out / "crafted.json").write_text(json.dumps(crafted, indent=2))
        qh_files[v27_cache_filename()] = workdir / "dataset" / "v27_out" / v27_cache_filename()
    stage_dir = workdir / "portfolio"
    suite = run_oracle(
        "portfolio", warehouse=warehouse, workdir=stage_dir, overrides=cfg.overrides, qh_files=qh_files
    )
    # Same workdir: the qh_v7 dir and config the suite ran on.
    cr = run_oracle("cost_resilient", warehouse=warehouse, workdir=stage_dir, overrides=cfg.overrides)
    return PortfolioOracle(stage_dir, stage_dir / "qh_v7", suite, cr, crafted, dataset)


def _pf_book(rng: np.random.Generator, T: int, N: int) -> np.ndarray:
    """A random long-short book, each leg summing to 1 (v27's gross-2 convention)."""
    raw = rng.normal(size=(T, N))
    pos, neg = np.maximum(raw, 0.0), np.maximum(-raw, 0.0)
    return pos / pos.sum(1, keepdims=True) - neg / neg.sum(1, keepdims=True)


def portfolio_unit_cases() -> dict[str, dict[str, np.ndarray]]:
    """Crafted inputs for the oracle's portfolio units (driver `_unit_portfolio`; notes-p3 §9.1), one case per branch
    worth pinning. Deterministic; later P3 tasks run the same cases through qam and compare bit for bit. Keys that
    are not `pf_*` (`meta_*`) describe the case for the tests and are ignored by the driver."""
    rng = np.random.default_rng(20261130)
    T, N = 80, 30
    dates = np.arange("2018-10-01", "2019-06-01", dtype="datetime64[D]")
    dates = dates[np.is_busday(dates)][:T].astype("datetime64[ns]")
    ids = np.arange(10001, 10001 + N, dtype=np.int64)
    sectors = np.array(["Finance", "Tech", "Energy", "Health"])[np.arange(N) % 4]
    r = rng.normal(0.0, 0.015, (T, N))
    r[rng.random((T, N)) < 0.03] = np.nan
    sc = rng.normal(size=(T, N))
    sc[rng.random((T, N)) < 0.05] = np.nan
    sc_ties = np.round(sc, 1)
    beta = rng.normal(1.0, 0.3, (T, N))
    beta[rng.random((T, N)) < 0.03] = np.nan
    sigma = np.abs(rng.normal(0.02, 0.008, (T, N)))
    sigma[rng.random((T, N)) < 0.03] = np.nan
    sigma[0, :3] = [1e-4, 0.5, 0.0]  # outside SIG's [0.003, 0.25] clip
    adv = np.exp(rng.normal(17.0, 1.5, (T, N)))
    adv[rng.random((T, N)) < 0.03] = np.nan
    adv[:, 0] = 1e3  # below the 1e6 floor: participation clipped at 1
    mom = rng.normal(size=(T, N))
    W = _pf_book(rng, T, N)
    W[5, 2] = np.nan
    rf = np.abs(rng.normal(1e-4, 5e-5, T))
    rf[3] = np.nan
    panel = {"dates": dates, "ids": ids}
    cases: dict[str, dict[str, np.ndarray]] = {}

    def add(name: str, fn: str, **args) -> None:
        cases[name] = {"pf_fn": np.array(fn), **{f"pf_{k}": np.asarray(v) for k, v in args.items()}}

    sim = {"W": W, "r": r, "adv": adv, "sigma": sigma, "rf": rf, "cost_bps": 2.0, "dates": dates, "ids": ids}
    add("sim_full", "backtest_weights_daily", **sim)
    add("sim_inception", "backtest_weights_daily", **sim, inception_zero_trade=True)
    add("sim_cost_only", "backtest_weights_daily", W=W, r=r, cost_bps=5.0, dates=dates)
    W_floor, r_floor = np.zeros((4, 3)), np.zeros((4, 3))
    W_floor[1:, 0] = 1.0
    r_floor[1, 0] = -1.5  # 1 + gross <= 1e-6: the drift floor
    add("sim_floor", "backtest_weights_daily", W=W_floor, r=r_floor, cost_bps=2.0)

    w_legs = rng.normal(size=(6, 8))
    w_legs[1] = np.abs(w_legs[1])  # one leg only
    w_legs[2] = np.nan
    w_legs[3, 0] = np.inf
    w_legs[4] = 0.0
    add("renorm", "renorm_legs", w=w_legs)
    sc_few = rng.normal(size=(4, N))
    sc_few[0, 10:] = np.nan  # < 20 valid: row unchanged
    beta_few = rng.normal(1.0, 0.3, (4, N))
    beta_few[2] = 1.0  # zero beta variance
    beta_few[3, :5] = np.nan
    add("neutralize_few", "neutralize_beta", sc=sc_few, beta=beta_few)
    add("neutralize", "neutralize_beta", sc=sc, beta=beta, **panel)
    with np.errstate(divide="ignore"):
        inv_vol = np.nan_to_num(1.0 / sigma, nan=0.0, posinf=0.0)
    add("rank_raw", "strat_rank_raw", sc=sc_ties, **panel)
    add("top10_raw", "strat_top10_raw", sc=sc_ties, **panel)
    add("top10_invvol", "strat_top10_invvol", sc=sc_ties, inv_vol=inv_vol, q=0.2)
    add("top10_buf", "strat_top10_buf", sc=sc_ties, inv_vol=inv_vol)
    add("top10_buf_ew", "strat_top10_buf", sc=sc_ties, q_in=0.15, q_out=0.3)
    r_crash = r.copy()
    r_crash[10] = -0.9  # tranche gross below -0.75: the 0.25 drift floor
    w_t10 = _pf_book(rng, T, N)
    add("hold", "apply_overlapping_hold", w=w_t10, r=r_crash, hold_days=5)
    add("build8", "build_8_strategies_for_score", sc=sc, r=r, sigma=sigma, beta=beta, hold_days=5)
    add("rebal", "non_overlapping_rebal_weights", w=w_t10, r=r_crash, stride=5)

    K, TL = 6, 320
    names = np.array([f"c{k}" for k in range(K)])
    ret = rng.normal(3e-4, 0.01, (TL, K)) + rng.normal(0.0, 0.004, (TL, 1))
    ret_ties = ret.copy()
    ret_ties[:, 3] = ret_ties[:, 1]  # identical Sharpe and corr 1
    ret_ties[:, 5] = ret_ties[:, 4] * 2.0  # same Sharpe, corr 1
    add("ortho_ties", "select_orthogonal_subset", ret=ret_ties, names=names, warmup=252, corr_thresh=0.88)
    sched = np.abs(rng.normal(size=(T, 3)))
    sched /= sched.sum(1, keepdims=True)
    cw = np.stack([W, w_t10, np.zeros((T, N))])  # the last candidate is all zero (skipped)
    add("consolidate", "consolidate_positions", schedule=sched, names=names[:3], cw=cw)

    W_big = W * 3.0
    W_big[7, 5:] = 0.0  # fewer than 10 actives: the beta step skips the row
    cons = {"W": W_big, "beta": beta, "sectors": sectors, "adv": adv, "r": r}
    add("constraints_full", "apply_portfolio_constraints", **cons, max_single_w=0.05, max_gross=1.8,
        max_abs_beta=0.05, max_sector_net=0.10, max_adv_frac=0.05)  # fmt: skip
    add("constraints_none", "apply_portfolio_constraints", **cons, none=np.array(["max_single_w"]), max_gross=1.5)
    add("constraints_default", "apply_portfolio_constraints", W=W_big)

    add("static", "static_schedule", names=names, weights=np.full(K, 1.0 / K), T=12)
    wf = {"ret": ret, "names": names, "w_max": 0.35, "warmup": 252, "purge": 6}
    for solver in ("D1_inv_vol", "D2_erc_lw", "D3_min_var_lw", "D4_min_var_corr", "D5_max_sharpe", "D6_mean_cvar",
                   "D7_reg_ret_risk"):  # fmt: skip
        add(f"wf_{solver.split('_')[0]}", "causal_wf_schedule", **wf, solver=solver)
    add("wf_roll_ema_hyst", "causal_wf_schedule", **wf, solver="D2_erc_lw", roll_window=126, ema_alpha=0.3,
        hyst_tau=0.015, rebal_freq=10)  # fmt: skip
    add("wf_short", "causal_wf_schedule", ret=ret[:200], names=names, w_max=0.35, solver="D1_inv_vol")  # T <= warmup
    # History < 20 rows: the schedule keeps EW.
    add("wf_small_hist", "causal_wf_schedule", ret=ret[:60], names=names, w_max=0.35, solver="D1_inv_vol",
        warmup=10, roll_window=10)  # fmt: skip

    X = rng.normal(2e-4, 0.01, (120, 5))
    add("lw", "ledoit_wolf_cov", X=X)
    add("lw_one", "ledoit_wolf_cov", X=X[:, :1])
    add("lw_short", "ledoit_wolf_cov", X=X[:3, :3])
    add("lw_flat", "ledoit_wolf_cov", X=np.full((30, 4), 0.01))
    add("corr_shrink", "cov_corr_shrink", X=X, corr_shrink=0.3)
    cov = np.cov(X, rowvar=False)
    add("bayes_stein", "bayes_stein_mu", X=X, cov=cov)
    add("bayes_stein_small", "bayes_stein_mu", X=X[:, :2], cov=cov[:2, :2])
    add("simplex", "project_simplex_bounded", w=np.array([0.5, np.nan, 0.3, 0.9, 0.05]), w_max=0.3)
    add("simplex_zero", "project_simplex_bounded", w=np.zeros(4))
    mu = X.mean(0)
    add("inv_vol", "solve_inv_vol", X=X, w_max=0.4)
    add("erc", "solve_erc", cov=cov, w_max=0.4)
    add("erc_one", "solve_erc", cov=cov[:1, :1])
    add("erc_infeasible", "solve_erc", cov=cov[:3, :3], w_max=0.2)  # 3 × 0.2 < 1: SLSQP fails, w0 kept
    add("min_var", "solve_min_var", cov=cov, w_max=0.4, l2_reg=0.1)
    add("max_sharpe", "solve_max_sharpe", mu=mu, cov=cov, w_max=0.35)
    add("cvar", "solve_mean_cvar_lp", X=X, mu=mu, w_max=0.35)
    add("cvar_infeasible", "solve_mean_cvar_lp", X=X[:, :3], mu=mu[:3], w_max=0.2)  # LP fails: MinVar fallback
    add("reg_ret_risk", "solve_regularized_return_risk", mu=mu, cov=cov, w_prev=np.full(5, 0.2), w_max=0.35)

    pnl = rng.normal(4e-4, 0.01, 300)
    stats_dates = {"dates": np.arange("2017-01-02", "2018-12-31", dtype="datetime64[D]")}
    stats_dates["dates"] = stats_dates["dates"][np.is_busday(stats_dates["dates"])][:300].astype("datetime64[ns]")
    add("hac", "lo_hac_sharpe", r=pnl, **stats_dates)
    add("hac_short", "lo_hac_sharpe", r=pnl[:10])
    add("dd", "compounded_dd_episodes", r=np.concatenate([pnl, np.full(5, -0.05)]))
    add("brain", "compute_legacy_brain_stats", gross=pnl, traded=np.abs(rng.normal(0.4, 0.1, 300)), cost_bps=2.0)
    add("lw_test", "ledoit_wolf_sharpe_test", a=pnl, b=rng.normal(2e-4, 0.01, 300))
    add("bootstrap", "circular_block_bootstrap", r=pnl, n_boot=200)
    Xff = np.column_stack([np.ones(300), rng.normal(size=(300, 3)), np.zeros(300)])  # a zero FF6 column
    add("nw_ols", "newey_west_ols", y=pnl, X=Xff, max_lag=5)

    sig = sc.copy()
    sig[20:23, :] = np.nan  # gaps: EMA restarts, Kalman resets
    sig[40:60, 12:] = np.nan  # < 30 common names: adaptive phi not updated
    add("zscore", "xs_zscore", df=sig, clip=3.0)
    add("xs_rank", "xs_rank", df=sig)
    add("ema", "causal_ema_panel", df=sig, span=3.0)
    sig_wide = rng.normal(size=(T, 40))
    sig_wide[40:60, 25:] = np.nan
    add("kalman", "causal_kalman_panel", df=sig_wide, q_ratio=0.3, phi=0.88, adaptive_phi=True)
    add("kalman_fixed", "causal_kalman_panel", df=sig, q_ratio=0.25, phi=0.92)

    rz = np.nan_to_num(r)
    add("ntb", "apply_l1_no_trade_band", W_tar=W, r=rz, band=0.002)
    add("partial", "apply_partial_rebalance", W_tar=W, r=rz, gamma=0.4)
    add("partial_nocap", "apply_partial_rebalance", W_tar=W * 2.0, r=rz, gamma=0.4, none=np.array(["max_gross"]))
    add("throttle", "apply_turnover_throttle", W_tar=W, r=rz, max_daily_1way=0.2)
    add("throttle_flat", "apply_turnover_throttle", W_tar=W, r=rz, max_daily_1way=0.2, prioritize_largest=False)

    TA, NA = 40, 40
    sc_a = rng.normal(size=(TA, NA))
    sc_a[:, :3] = np.nan
    few, flat = 20, 30
    sc_a[few, 15:] = np.nan  # 15 finite names: empty book
    sc_a[flat] = 0.5  # sd 0: hold the drift
    admm = {
        "sc": sc_a, "sigma": np.abs(rng.normal(0.02, 0.008, (TA, NA))), "beta": rng.normal(1.0, 0.3, (TA, NA)),
        "sectors": np.array(["Finance", "Tech", "Energy", "Health"])[np.arange(NA) % 4],
        "r": rng.normal(0, 0.01, (TA, NA)),
        "mom": rng.normal(size=(TA, NA)), "adv": np.exp(rng.normal(17.0, 1.0, (TA, NA))),
    }  # fmt: skip
    admm["beta"][5, 2] = np.nan
    admm["sigma"][6, 4] = np.nan
    add("admm_tail", "solve_admm_tail_l1", **admm, l1_cost_bps=3.0)
    cases["admm_tail"].update(meta_few_row=np.asarray(few), meta_flat_row=np.asarray(flat))
    add("admm_tail_vt", "solve_admm_tail_l1", **admm, neutralize_mom=True, vol_target_ann=0.08, dd_brake=True,
        tail_deadzone=0.0, l2_cost=0.5)  # fmt: skip
    W_tar = _pf_book(rng, 30, 30) * 0.9
    W_tar[0:2, 5:] = 0.0  # rows 0-1: 5 active names and no drift: empty book
    add("admm_proj", "solve_admm_turnover_projection", W_tar=W_tar, beta=admm["beta"][:30, :30],
        sectors=admm["sectors"][:30], r=admm["r"][:30, :30], adv=admm["adv"][:30, :30], l1_weight=0.0015)  # fmt: skip
    cases["admm_proj"]["meta_few_row"] = np.asarray(1)
    TG = 90
    g = {
        "W0": _pf_book(rng, TG, N), "r": rng.normal(0, 0.012, (TG, N)), "adv": np.exp(rng.normal(17.0, 1.0, (TG, N))),
        "beta": rng.normal(1.0, 0.3, (TG, N)), "sectors": sectors,
    }  # fmt: skip
    add("smooth_g", "apply_smooth_method_g_overlay", **g)
    add("smooth_g_ntb", "apply_smooth_method_g_overlay", **g, post_ntb=0.001)
    add("betaneu_hold", "build_betaneu_invvol_hold", sc=sc, beta_df=beta, sigma_df=sigma, ret_df=r, hold_days=3,
        **panel)  # fmt: skip

    TH = 300
    hdates = np.arange("2017-06-01", "2019-01-01", dtype="datetime64[D]")
    hdates = hdates[np.is_busday(hdates)][:TH].astype("datetime64[ns]")
    sc_h = rng.normal(size=(TH, N))
    sc_h[rng.random((TH, N)) < 0.1] = np.nan
    r_h = rng.normal(0.0, 0.015, (TH, N))
    add("hieu_portfolio", "hieu_portfolio", w=_pf_book(rng, TH, N), r=r_h, cost_bps=2.0, dates=hdates)
    add("hieu_schemes", "hieu_schemes", sc=sc_h, r=np.where(np.isnan(sc_h), 0.0, r_h), dates=hdates)
    n_rows = 40 * 25
    p_dates = np.repeat(hdates[:40], 25)
    p_ids = np.tile(ids[:25], 40)
    label = rng.normal(0, 0.01, n_rows)
    label[::37] = np.nan
    keep = ~((p_dates == hdates[5]) & (p_ids > ids[15]))  # a date with 16 names: dropped
    add("hieu_prep", "hieu_prep", date=p_dates[keep], security_id=p_ids[keep],
        score=rng.normal(size=n_rows)[keep], label=label[keep])  # fmt: skip
    return cases
