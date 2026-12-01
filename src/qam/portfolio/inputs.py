"""PortfolioInputs: v27's `load_v7_data_bundle` (data/bundle.py, BU:125-297; notes-p3 §2) on qam's runs and tables.

Sources, per v27:
- each model role's train run: `predictions.parquet` (v27's `predictions_<exp>.parquet`, same schema);
- the P1 features table: raw `vol_20`, `vol_60`, `beta_60`, `mom_252_20`, `log_dollar_volume_20` at calendar row
  t-1 (v27's X_dense); the targets table: `raw_1d` (v27's Y_dense) for the 5-day forward return;
- the warehouse: FF6 factors and rf (`silver.market_factor`) and SIC sectors (`silver.security_history`).

The roles are checked before any work (plan Q3): every role's train run must name the same tables and period
(their data runs may differ: each `qam train` has its own `qam data` run), and its training target must be the
role's as the strategy declares it (its ROLE_TARGETS). Dates, ids, folds and returns come from the base role's
predictions (Q4), as v27 takes them from raw_t1: a name with no base-role row on a date has a NaN return there,
which strategies and the simulator treat as 0.
A missing warehouse raises ConfigError (Q8; v27 silently used zero factors and one sector), and so does a warehouse
other than the one the roles' tables were built from (the size and mtime their manifests record): FF6, rf and the
sectors would not come from the roles' data.

The tables are uncut (panel rows); v27's cache starts `cut = max(0, first_idx - lookback)` rows later. The arrays
are sliced at `cut` and then indexed exactly as v27 indexes its cache, including its unchecked searchsorted
(a date off the calendar takes the next row; row 0 - 1 wraps to the last row; never hit by real predictions).
The rest copies v27's ops verbatim: the pandas/numpy constructors fix the memory layout, which decides the bits of
later reductions (notes-p3 §9.2), and the f64 casts happen where v27 makes them.

`load_inputs_pit` is the second loader, for strategies with `INPUTS = "pit_nb298"`: the "v27 fixed" notebook's
`_load_eval_context` (oracles/nb_v27_fixed_298035e; notes-p5 §5.1) on the same runs, tables and checked warehouse,
with point-in-time sectors (`sectors_pit`). `load_inputs` is unchanged by it; `INPUT_LOADERS` maps each INPUTS value
to its loader and date count.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import yaml

from qam.common.cache import TableStore
from qam.common.errors import ConfigError
from qam.common.runs import latest_done
from qam.common.settings import settings
from qam.common.types import PortfolioInputs
from qam.data_processing.processor import warehouse_identity
from qam.model.metrics import MIN_CROSS_SECTION
from qam.model.predictor import PREDICTIONS_FILE
from qam.portfolio.construction import renorm_legs

log = logging.getLogger(__name__)

VOL_FLOOR = 0.005  # parity: v27 DataConfig.vol_floor, applied in f64 (the targets table's sigma_prev is f32)
LAGGED_FEATURES = ("vol_20", "vol_60", "beta_60", "mom_252_20", "log_dollar_volume_20")
_LOG_DV_CLIP = (0.0, 28.0)  # parity: BU:206
_ADV_MIN = 1e6  # parity: BU:206
_FWD_DAYS = 5  # parity: ret5d_fwd compounds rows t .. t+4 (BU:208-215)
_FACTOR_Q = (0.80, 0.20)  # parity: top / bottom rank-pct legs of the VOL and MOM factors (BU:219-232)
FF6_COLUMNS = ("mktrf", "smb", "hml", "rmw", "cma", "umd", "rf")
OTHER_SECTOR = "Other_Services"


def sic_to_sector12(sic_val: object) -> str:
    """4-digit SIC code -> one of 12 Fama-French-style sectors (BU:40-104); anything unparsable is Other_Services."""
    if sic_val is None:
        return OTHER_SECTOR
    try:
        s = int(str(sic_val).strip()[:4])
    except (TypeError, ValueError):
        return OTHER_SECTOR
    if (
        (100 <= s <= 999)
        or (2000 <= s <= 2399)
        or (2700 <= s <= 2749)
        or (2770 <= s <= 2799)
        or (3100 <= s <= 3199)
        or (3940 <= s <= 3989)
    ):
        return "Consumer_NonDurables"
    if (
        (2500 <= s <= 2519)
        or (2590 <= s <= 2599)
        or (3630 <= s <= 3659)
        or s in (3710, 3711, 3714, 3716, 3750, 3751, 3792)
        or (3900 <= s <= 3939)
        or (3990 <= s <= 3999)
    ):
        return "Consumer_Durables"
    if (
        (2520 <= s <= 2589)
        or (2600 <= s <= 2699)
        or (2750 <= s <= 2769)
        or (3000 <= s <= 3099)
        or (3200 <= s <= 3569)
        or (3580 <= s <= 3629)
        or (3700 <= s <= 3709)
        or s in (3712, 3713, 3715)
        or (3717 <= s <= 3749)
        or (3752 <= s <= 3791)
        or (3793 <= s <= 3799)
        or (3830 <= s <= 3839)
        or (3860 <= s <= 3899)
    ):
        return "Manufacturing_Ind"
    if (1200 <= s <= 1399) or (2900 <= s <= 2999):
        return "Energy"
    if (2800 <= s <= 2829) or (2840 <= s <= 2899):
        return "Chemicals_Materials"
    if (
        (3570 <= s <= 3579)
        or (3660 <= s <= 3692)
        or (3694 <= s <= 3699)
        or (3810 <= s <= 3829)
        or (7370 <= s <= 7379)
    ):
        return "Tech_BusinessEquip"
    if 4800 <= s <= 4899:
        return "Telecom_Comm"
    if 4900 <= s <= 4949:
        return "Utilities"
    if (5000 <= s <= 5999) or (7200 <= s <= 7299) or (7600 <= s <= 7699):
        return "Retail_Wholesale"
    if (2830 <= s <= 2839) or s == 3693 or (3840 <= s <= 3859) or (8000 <= s <= 8099):
        return "Healthcare"
    if 6000 <= s <= 6999:
        return "Financials_RealEstate"
    return OTHER_SECTOR


# --- role runs (plan Q3) ------------------------------------------------------------------------------------------


def _train_run(role: str, value: str | Mapping) -> Path:
    """The train run a `models` value names: an experiment name (its latest finished run) or {run_id: <id>}."""
    if isinstance(value, str):
        try:
            return latest_done("train", value)
        except ConfigError as err:
            raise ConfigError(f"models.{role}: {err}") from None
    run_id = value.get("run_id") if isinstance(value, Mapping) and set(value) == {"run_id"} else None
    # A bare directory name: a path would reach outside runs/train.
    if isinstance(run_id, str) and run_id not in ("", "..") and Path(run_id).name == run_id:
        root = settings().runs_root / "train"
        path = root / run_id
        try:
            meta = json.loads((path / "meta.json").read_text())
        except (OSError, ValueError):
            meta = None
        if not (isinstance(meta, dict) and meta.get("task") == "train" and meta.get("status") == "done"):
            raise ConfigError(f"models.{role}: no finished train run {run_id!r} under {root}")
        return path
    raise ConfigError(f"models.{role}: give a train experiment name or {{run_id: <train run id>}}, not {value!r}")


def _run_docs(role: str, run: Path) -> tuple[dict, str]:
    """(model.json, training.target of the run's resolved experiment) of a role's train run."""
    try:
        doc = json.loads((run / "model.json").read_text())
        resolved = yaml.safe_load((run / "experiment.resolved.yaml").read_text())
        target = resolved["training"]["target"]
        if missing := [k for k in ("tables", "period", "lookback") if k not in doc]:
            raise KeyError(missing)
    except (OSError, ValueError, yaml.YAMLError, KeyError, TypeError) as err:
        raise ConfigError(
            f"models.{role}: train run {run.name} has no readable model.json/resolved experiment ({err!r}); "
            "rerun `qam train`"
        ) from None
    if not (run / PREDICTIONS_FILE).is_file():
        raise ConfigError(f"models.{role}: train run {run.name} has no {PREDICTIONS_FILE}; rerun `qam train`")
    return doc, target


def _same(what: str, values: Mapping[str, object]) -> None:
    if len({json.dumps(v, sort_keys=True) for v in values.values()}) > 1:
        listed = "; ".join(f"{role}: {v}" for role, v in values.items())
        raise ConfigError(f"the model roles' train runs must share their {what}, they differ ({listed})")


@dataclass(frozen=True)
class ModelRoles:
    """The train run of each role once the Q3 checks pass, and what the roles share."""

    runs: dict[str, Path]  # role -> runs/train/<id>
    period: dict  # the shared data period of their model.json ({start, end})
    tables: dict  # the shared table keys {features, targets}
    base_doc: dict  # the base role's model.json


def resolve_roles(
    models: Mapping[str, str | Mapping], base_role: str, roles: tuple[str, ...], *, role_targets: Mapping[str, str]
) -> ModelRoles:
    """The roles' train runs, checked as `load_inputs` checks them (plan Q3); ConfigError naming the roles otherwise.
    The Simulator calls it before its run starts, so a wrong role leaves no failed run, and records what it returns."""
    runs, base_doc = _check_roles(models, base_role, roles, role_targets)
    tables = {k: base_doc["tables"].get(k) for k in ("features", "targets")}
    return ModelRoles(runs, dict(base_doc["period"]), tables, base_doc)


def _check_roles(
    models: Mapping[str, str | Mapping], base_role: str, roles: tuple[str, ...], role_targets: Mapping[str, str]
) -> tuple[dict[str, Path], dict]:
    """({role: train run dir}, the base role's model.json) once the Q3 checks pass; ConfigError naming the roles
    otherwise."""
    if base_role not in roles:
        raise ConfigError(f"base role {base_role!r} is not one of the strategy's roles {list(roles)}")
    missing, extra = [r for r in roles if r not in models], [r for r in models if r not in roles]
    if missing or extra:
        raise ConfigError(
            f"models must name exactly the strategy's roles {list(roles)}: missing {missing}, extra {extra}"
        )
    runs = {role: _train_run(role, models[role]) for role in roles}
    docs, targets = {}, {}
    for role, run in runs.items():
        docs[role], targets[role] = _run_docs(role, run)
    for role in roles:
        want = role_targets.get(role)
        if want is None:
            log.info("role %s: the strategy declares no training target for it, so it is not checked", role)
        elif targets[role] != want:
            raise ConfigError(
                f"models.{role}: train run {runs[role].name} was trained on {targets[role]}, role {role} needs "
                f"{want} (two roles swapped?)"
            )
    tables = {role: {k: docs[role]["tables"].get(k) for k in ("features", "targets")} for role in roles}
    _same("table keys (features, targets)", tables)
    _same("period", {role: docs[role]["period"] for role in roles})
    return runs, docs[base_role]


def _usable_predictions(run: Path) -> pl.DataFrame:
    """A role's rows with a usable score and label, dates as Datetime(ns) (BU:139-147)."""
    return (
        pl.read_parquet(run / PREDICTIONS_FILE)
        .drop_nulls(subset=["score", "label"])
        .filter(pl.col("score").is_not_nan() & pl.col("label").is_not_nan())
        .with_columns(pl.col("date").cast(pl.Datetime("ns")))
    )


def _valid_dates(base_pl: pl.DataFrame, base_role: str) -> np.ndarray:
    """The bundle's dates (Datetime(ns)): the base role's dates with MIN_CROSS_SECTION usable rows (BU:149-153)."""
    counts = base_pl.group_by("date").len().filter(pl.col("len") >= MIN_CROSS_SECTION).sort("date")
    if counts.height == 0:
        raise ConfigError(f"role {base_role} has no date with {MIN_CROSS_SECTION} usable predictions")
    return counts["date"].to_numpy()


def bundle_date_count(base_run: Path, base_role: str) -> int:
    """How many dates `load_inputs` gives on the base role's train run `base_run`, read the way it reads them: the
    Simulator checks the walk-forward warmup against it before its run starts."""
    return len(_valid_dates(_usable_predictions(base_run), base_role))


def check_warmup(warmup_days: int, n_dates: int) -> None:
    """ConfigError unless `walk_forward.warmup_days` leaves an out-of-sample row among the bundle's `n_dates` dates
    (otherwise every OOS statistic is taken on an empty slice)."""
    if warmup_days >= n_dates:
        raise ConfigError(
            f"walk_forward.warmup_days {warmup_days} leaves no out-of-sample row: the model roles' predictions give "
            f"{n_dates} dates; set warmup_days below {n_dates}"
        )


def _read_predictions(runs: Mapping[str, Path], base_role: str) -> dict[str, pl.DataFrame]:
    """Each role's rows with a usable score and label, dates as Datetime(ns) (BU:139-147)."""
    preds = {role: _usable_predictions(run) for role, run in runs.items()}
    keys = ["date", "security_id"]
    rows = {role: p.select(keys) for role, p in preds.items()}
    base = rows[base_role].sort(keys)
    for role, r in rows.items():
        if role != base_role and (r.height != base.height or not r.sort(keys).equals(base)):
            # v27 never checks: other roles' rows off the base role's dates/ids are dropped, and cells the base
            # role lacks have no return.
            log.warning(
                "roles %s and %s score different (date, security_id) rows (%d vs %d usable rows); aligning every "
                "role to the base role's dates and ids, as v27 does",
                base_role, role, base.height, r.height,
            )  # fmt: skip
    return preds


def _tables(doc: Mapping) -> tuple[Mapping[str, np.ndarray], dict, Mapping[str, np.ndarray]]:
    keys = doc["tables"]
    out = []
    for kind in ("features", "targets"):
        store = TableStore(kind)
        if not keys.get(kind) or not store.exists(keys[kind]):
            raise ConfigError(f"the {kind} table {keys.get(kind)} of the model roles is not under {store.root}")
        out.append(store.read(keys[kind]))
    (features, manifest), (targets, _) = out
    for name in ("calendar", "ids"):
        if not np.array_equal(np.asarray(features[name]), np.asarray(targets[name])):
            raise ConfigError(f"the features and targets tables {keys} are not on the same {name}")
    return features, manifest, targets


def require_warehouse() -> Path:
    """The warehouse file (QAM_WAREHOUSE); ConfigError when it is missing (plan Q8: v27 silently used zero factors
    and one sector)."""
    warehouse = settings().warehouse
    if not warehouse.is_file():
        raise ConfigError(f"the warehouse {warehouse} (QAM_WAREHOUSE) is missing: FF6, rf and sectors come from it")
    return warehouse


def check_warehouse(tables: Mapping[str, str]) -> dict:
    """{path, identity} of the warehouse FF6, rf and sectors are read from (QAM_WAREHOUSE), once it is checked to be
    the one the roles' tables (`tables`: {features, targets} keys) were built from. The identity is the one hashed
    into the table keys (size and mtime_ns, `warehouse_identity`), compared with what each table's manifest records;
    ConfigError naming both otherwise, or when the warehouse or a table is missing."""
    warehouse = require_warehouse()
    identity = warehouse_identity(warehouse)
    for kind in ("features", "targets"):
        store, key = TableStore(kind), tables.get(kind)
        if not key or not store.exists(key):
            raise ConfigError(f"the {kind} table {key} of the model roles is not under {store.root}")
        recorded = store.manifest(key).get("warehouse")
        if recorded != identity:
            raise ConfigError(
                f"the warehouse {warehouse} (QAM_WAREHOUSE) is {identity}, but the {kind} table {key} of the model "
                f"roles was built from the warehouse {recorded} (size, mtime_ns): FF6, rf and sectors must come from "
                "the warehouse of the roles' data; point QAM_WAREHOUSE at it, or rebuild the tables and retrain"
            )
    return {"path": str(warehouse), "identity": identity}


# --- the bundle (BU:107-297) --------------------------------------------------------------------------------------


def _scatter_panel(
    dt_ns: np.ndarray,
    sids: np.ndarray,
    vals: np.ndarray,
    dates_ns: np.ndarray,
    sec_ids: np.ndarray,
    dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Rows (date, id) -> [dates x sec_ids] f64, NaN elsewhere; rows off the grid are dropped (BU:107-122)."""
    r = np.searchsorted(dates_ns, dt_ns)
    c = np.searchsorted(sec_ids, sids)
    ok = (r < len(dates_ns)) & (c < len(sec_ids))
    ok[ok] &= (dates_ns[r[ok]] == dt_ns[ok]) & (sec_ids[c[ok]] == sids[ok])
    mat = np.full((len(dates_ns), len(sec_ids)), np.nan, dtype=np.float64)
    mat[r[ok], c[ok]] = vals[ok]
    return pd.DataFrame(mat, index=dates, columns=sec_ids, copy=False)


def _factor(rank_pct: pd.DataFrame, r_clean: pd.DataFrame) -> pd.Series:
    """Top-minus-bottom quintile legs of a rank, renormalized, times the day's returns, summed (BU:220-232)."""
    hi, lo = _FACTOR_Q
    legs = ((rank_pct > hi).astype(float) - (rank_pct <= lo).astype(float)).fillna(0.0)
    return (renorm_legs(legs) * r_clean).sum(axis=1)


def _warehouse_frames(warehouse: Path, dates: pd.DatetimeIndex, sec_ids: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """FF6 + rf on `dates` (forward-filled, then 0) and the sector of each id, read-only (BU:241-274).

    The SQL is v27's: the sector comes from each id's latest history row (look-ahead, kept for parity), with a tie
    on valid_to broken by DuckDB.
    """
    import duckdb

    con = duckdb.connect(str(warehouse), read_only=True)
    try:
        d_min, d_max = dates[0].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d")
        df_ff_pl = con.sql(
            f"SELECT date AS dt, {', '.join(FF6_COLUMNS)} FROM silver.market_factor "
            f"WHERE date BETWEEN DATE '{d_min}' AND DATE '{d_max}' ORDER BY date"
        ).pl()
        ff_idx = pd.to_datetime(df_ff_pl["dt"].to_numpy())
        ff6 = df_ff_pl.drop("dt").to_pandas().set_axis(ff_idx).reindex(dates).ffill().fillna(0.0)
        df_sec_pl = con.sql(
            "SELECT security_id, siccd FROM ("
            "  SELECT security_id, siccd, ROW_NUMBER() OVER (PARTITION BY security_id ORDER BY valid_to DESC) AS rn "
            "  FROM silver.security_history"
            ") WHERE rn = 1"
        ).pl()
        sec_map = {int(sid): sic_to_sector12(sic) for sid, sic in df_sec_pl.iter_rows()}
        sectors = np.array([sec_map.get(int(s), OTHER_SECTOR) for s in sec_ids], dtype=object)
    finally:
        con.close()
    return ff6, sectors


def load_inputs(
    models: Mapping[str, str | Mapping],
    base_role: str,
    roles: tuple[str, ...],
    *,
    role_targets: Mapping[str, str],
) -> PortfolioInputs:
    """The aligned panel of `roles` (module docstring). `models` maps each role to a train experiment name (its
    latest finished run) or {run_id: <id>}; `base_role` gives the dates, ids, folds and returns. `role_targets` is
    the strategy's ROLE_TARGETS: each listed role's run must have been trained on that target (a swapped role is
    caught by its run); an unlisted role is not checked."""
    resolved = resolve_roles(models, base_role, roles, role_targets=role_targets)
    runs, base_doc = resolved.runs, resolved.base_doc
    warehouse = Path(check_warehouse(resolved.tables)["path"])

    preds_map = _read_predictions(runs, base_role)
    base_pl = preds_map[base_role]
    valid_dates_ns = _valid_dates(base_pl, base_role)
    dates = pd.DatetimeIndex(valid_dates_ns)
    # Over every date, the dropped ones included (BU:155).
    sec_ids = np.sort(base_pl["security_id"].unique().to_numpy()).astype(np.int64)

    fold_df_pl = base_pl.group_by("date").agg(pl.col("fold").first()).sort("date")
    folds = pd.Series(
        fold_df_pl["fold"].to_list(),
        index=pd.DatetimeIndex(fold_df_pl["date"].to_numpy()),
    ).reindex(dates)

    ret1d = _scatter_panel(
        base_pl["date"].to_numpy(),
        base_pl["security_id"].to_numpy(),
        base_pl["label"].to_numpy().astype(np.float64),
        valid_dates_ns,
        sec_ids,
        dates,
    )
    scores: dict[str, pd.DataFrame] = {}
    for role, df_pl in preds_map.items():
        scores[role] = _scatter_panel(
            df_pl["date"].to_numpy(),
            df_pl["security_id"].to_numpy(),
            df_pl["score"].to_numpy().astype(np.float64),
            valid_dates_ns,
            sec_ids,
            dates,
        )

    features, manifest, targets = _tables(base_doc)
    # v27's cache rows: the panel from `cut` on (data/warehouse_loader.py:142-145). Kept as a faithful port, though
    # only the cal_idx == 0 wrap below can see it; the base role's lookback is used, so roles with different
    # lookbacks are not rejected (no field here depends on theirs).
    cut = max(0, int(manifest["first_idx"]) - int(base_doc["lookback"]))
    cal = pd.to_datetime(np.asarray(features["calendar"])[cut:]).to_numpy()
    active_ids = np.asarray(features["ids"])
    feats = list(manifest["names"])
    X = np.asarray(features["raw"])[cut:]
    Y = np.asarray(targets["raw_1d"])[cut:]

    # No match check, as in v27 (BU:192-193).
    cal_idx = np.searchsorted(cal, dates.to_numpy())
    id_idx = np.searchsorted(active_ids, sec_ids)

    def _lag_feat(fname: str) -> pd.DataFrame:
        fi = feats.index(fname)
        arr = X[np.ix_(cal_idx - 1, id_idx, [fi])][:, :, 0].astype(np.float64)
        return pd.DataFrame(arr, index=dates, columns=sec_ids)

    missing = [f for f in LAGGED_FEATURES if f not in feats]
    if missing:
        raise ConfigError(f"the features table {base_doc['tables']['features']} has no {missing} column(s)")
    vol20 = _lag_feat("vol_20")
    vol60 = _lag_feat("vol_60")
    # np.maximum propagates NaN (the targets table's fmax does not), in f64 with the exact 0.005 floor.
    sigma_prev = np.maximum(np.maximum(vol20, vol60), VOL_FLOOR)
    beta_prev = _lag_feat("beta_60")
    mom252 = _lag_feat("mom_252_20")
    log_dv20 = _lag_feat("log_dollar_volume_20")
    adv20 = np.expm1(log_dv20.clip(lower=_LOG_DV_CLIP[0], upper=_LOG_DV_CLIP[1])).clip(lower=_ADV_MIN)

    Y_sub = Y[:, id_idx].astype(np.float64)
    r5_mat = np.full((len(dates), len(sec_ids)), np.nan, dtype=np.float64)
    for k_i, ci in enumerate(cal_idx):
        if ci + _FWD_DAYS - 1 < Y_sub.shape[0]:
            seg = Y_sub[ci : ci + _FWD_DAYS]
            ok = np.isfinite(seg).all(axis=0)
            r5_mat[k_i, ok] = np.prod(1.0 + seg[:, ok], axis=0) - 1.0
    ret5d_fwd = pd.DataFrame(r5_mat, index=dates, columns=sec_ids)

    ew_mkt_1d = ret1d.mean(axis=1).fillna(0.0)
    r_clean = ret1d.fillna(0.0)
    vol_fac = _factor(sigma_prev.where(ret1d.notna()).rank(axis=1, pct=True), r_clean)
    mom_fac = _factor(mom252.where(ret1d.notna()).rank(axis=1, pct=True), r_clean)
    factors_3f = pd.DataFrame({"MKT": ew_mkt_1d, "VOL": vol_fac, "MOM": mom_fac}, index=dates)

    ff6, sectors = _warehouse_frames(warehouse, dates, sec_ids)
    log.info(
        "portfolio inputs: %d days (%s .. %s) x %d stocks, roles %s",
        len(dates), dates[0].date(), dates[-1].date(), len(sec_ids), {r: p.name for r, p in runs.items()},
    )  # fmt: skip
    return PortfolioInputs(
        dates=dates,
        sec_ids=sec_ids,
        folds=folds,
        ret1d=ret1d,
        scores=scores,
        sigma_prev=sigma_prev,
        beta_prev=beta_prev,
        mom252=mom252,
        adv20=adv20,
        ret5d_fwd=ret5d_fwd,
        ew_mkt_1d=ew_mkt_1d,
        factors_3f=factors_3f,
        ff6=ff6,
        sectors=sectors,
        role_runs={role: run.name for role, run in runs.items()},
        period=resolved.period,
        tables=resolved.tables,
    )


# --- point-in-time inputs: the "v27 fixed" notebook's _load_eval_context (NB:1435-1515; notes-p5 §5.1) -------------

# The 12 sectors in the notebook's code order (NB:172-177): `sectors_pit` holds indexes into it.
SECTOR12_NAMES = (
    "Consumer_NonDurables", "Consumer_Durables", "Manufacturing_Ind",
    "Energy", "Chemicals_Materials", "Tech_BusinessEquip",
    "Telecom_Comm", "Utilities", "Retail_Wholesale",
    "Healthcare", "Financials_RealEstate", OTHER_SECTOR,
)  # fmt: skip
OTHER_SECTOR_IDX = 11  # parity: NB:225, 552 (no history, before the first valid_from, or unparsable)
_PIT_MIN_SCORES = 20  # parity: NB:1455, a date needs 20 scores (labels are not counted)
_PIT_SIGMA_FILL = 0.02  # parity: NB:1497, sigma of a row with no sigma at all
# Strategy.INPUTS -> (the loader, its date count), by attribute name: the Simulator looks them up when it runs.
INPUT_LOADERS = {
    "v27": ("load_inputs", "bundle_date_count"),
    "pit_nb298": ("load_inputs_pit", "bundle_date_count_pit"),
}


def sic_to_sector12_idx(sic_val: object) -> int:
    """SIC code -> index into SECTOR12_NAMES, the notebook's function verbatim (NB:222-249). Its parse is
    `int(float(x))`: "12345" reads 12345 (no range: Other_Services), "2834A" and "" do not parse (Other_Services),
    where v27's `[:4]` (sic_to_sector12) reads 1234 and 2834. On every code 0-9999 the ranges agree with v27's."""
    try:
        s = int(float(sic_val))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 11
    if (
        (100 <= s <= 999)
        or (2000 <= s <= 2399)
        or (2700 <= s <= 2749)
        or (2770 <= s <= 2799)
        or (3100 <= s <= 3199)
        or (3940 <= s <= 3989)
    ):
        return 0
    if (
        (2500 <= s <= 2519)
        or (2590 <= s <= 2599)
        or (3630 <= s <= 3659)
        or (3710 <= s <= 3711)
        or (3714 <= s <= 3714)
        or (3716 <= s <= 3716)
        or (3750 <= s <= 3751)
        or (3792 <= s <= 3792)
        or (3900 <= s <= 3939)
        or (3990 <= s <= 3999)
    ):
        return 1
    if (
        (2520 <= s <= 2589)
        or (2600 <= s <= 2699)
        or (2750 <= s <= 2769)
        or (3000 <= s <= 3099)
        or (3200 <= s <= 3569)
        or (3580 <= s <= 3629)
        or (3700 <= s <= 3709)
        or (3712 <= s <= 3713)
        or (3715 <= s <= 3715)
        or (3717 <= s <= 3749)
        or (3752 <= s <= 3791)
        or (3793 <= s <= 3799)
        or (3830 <= s <= 3839)
        or (3860 <= s <= 3899)
    ):
        return 2
    if (1200 <= s <= 1399) or (2900 <= s <= 2999):
        return 3
    if (2800 <= s <= 2829) or (2840 <= s <= 2899):
        return 4
    if (
        (3570 <= s <= 3579)
        or (3660 <= s <= 3692)
        or (3694 <= s <= 3699)
        or (3810 <= s <= 3829)
        or (7370 <= s <= 7379)
    ):
        return 5
    if 4800 <= s <= 4899:
        return 6
    if 4900 <= s <= 4949:
        return 7
    if (5000 <= s <= 5999) or (7200 <= s <= 7299) or (7600 <= s <= 7699):
        return 8
    if (2830 <= s <= 2839) or (3693 <= s <= 3693) or (3840 <= s <= 3859) or (8000 <= s <= 8099):
        return 9
    if 6000 <= s <= 6999:
        return 10
    return 11


def _sectors_pit(warehouse: Path, calendar: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """[len(calendar), len(ids)] int8 sector codes in force on each date (plan R1; NB:359-364, 552-569): per id, the
    last history row with valid_from <= t (`searchsorted(side="right") - 1`; valid_to is ignored, as the notebook
    does), Other_Services before an id's first valid_from or with no history. Rows tied on one valid_from: the last
    one DuckDB returns for the notebook's SQL wins."""
    import duckdb

    con = duckdb.connect(str(warehouse), read_only=True)
    try:
        sec_hist = con.sql(
            """SELECT security_id::BIGINT AS security_id, valid_from::DATE AS valid_from, siccd
               FROM silver.security_history
               WHERE valid_from IS NOT NULL
               ORDER BY security_id, valid_from"""
        ).pl()
    finally:
        con.close()
    calendar = np.asarray(calendar).astype("datetime64[D]")
    out = np.full((len(calendar), len(ids)), OTHER_SECTOR_IDX, dtype=np.int8)
    id_to_col = {int(sid): idx for idx, sid in enumerate(ids)}
    h_sids = sec_hist["security_id"].to_numpy()
    h_vf = sec_hist["valid_from"].to_numpy().astype("datetime64[D]")
    h_sic = sec_hist["siccd"].to_list()
    uniq_h, st_i = np.unique(h_sids, return_index=True)
    en_i = np.append(st_i[1:], len(h_sids))
    for u_sid, s_i, e_i in zip(uniq_h, st_i, en_i, strict=True):
        col = id_to_col.get(int(u_sid))
        if col is None:
            continue
        vf_arr = h_vf[s_i:e_i]
        sec_arr = np.array([sic_to_sector12_idx(x) for x in h_sic[s_i:e_i]], dtype=np.int8)
        pos = np.searchsorted(vf_arr, calendar, side="right") - 1
        ok_p = pos >= 0
        if ok_p.any():
            out[ok_p, col] = sec_arr[pos[ok_p]]
    return out


def _nb_predictions(run: Path) -> pd.DataFrame:
    """A role's predictions as the notebook holds run_experiment's frame: pandas, `date` datetime64[s] (the Task 1
    ruling: CTX.dates and every frame index are [s])."""
    frame = pd.read_parquet(run / PREDICTIONS_FILE)
    frame["date"] = frame["date"].astype("datetime64[s]")
    return frame


def _pit_scores(base: pd.DataFrame, base_role: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """(base role's rows with a score, its score pivot, the kept-date mask) of NB:1451-1456: rows filtered on the
    score only (a NaN label stays, and earns 0), dates kept with _PIT_MIN_SCORES scores."""
    base_df = base.dropna(subset=["score"]).copy()
    base_df["date"] = pd.to_datetime(base_df["date"])
    sc_raw = base_df.pivot(index="date", columns="security_id", values="score").sort_index()
    keep = sc_raw.notna().sum(axis=1) >= _PIT_MIN_SCORES
    if not keep.any():
        raise ConfigError(f"role {base_role} has no date with {_PIT_MIN_SCORES} scores")
    return base_df, sc_raw, keep


def bundle_date_count_pit(base_run: Path, base_role: str) -> int:
    """How many dates `load_inputs_pit` gives on the base role's train run (bundle_date_count's PIT twin)."""
    return int(_pit_scores(_nb_predictions(base_run), base_role)[2].sum())


def _lagged(X: np.ndarray, fi: int) -> np.ndarray:
    """[D, N] f32 feature `fi` at row t-1, NaN on row 0: the notebook's `vstack([nan_row, X[:-1, :, fi]])`
    (NB:659-660) on the cut rows."""
    nan_row = np.full((1, X.shape[1]), np.nan, dtype=np.float32)
    return np.vstack([nan_row, X[:-1, :, fi]]).astype(np.float32)


def load_inputs_pit(
    models: Mapping[str, str | Mapping],
    base_role: str,
    roles: tuple[str, ...],
    *,
    role_targets: Mapping[str, str],
) -> PortfolioInputs:
    """The aligned panel of `roles` as the notebook's `_load_eval_context` builds it (DS branch; notes-p5 §5.1), for
    the strategies with `INPUTS = "pit_nb298"`. The roles and the warehouse are checked as `load_inputs` checks them.

    Rule by rule:
    - rows: the score must be present, the label may be NaN (NaN returns are kept; strategies treat them as 0);
    - dates: the base role's dates with at least 20 scores; ids: every base-role id with a score on any date, the
      dropped dates included; folds: the base role's first fold of each date;
    - scores: the base role's pivot on the kept dates; the other roles' pivots reindexed onto those dates and ids;
    - sigma: the targets table's `sigma_prev` (f32, fmax of vol_20 and vol_60 at t-1, f32 floor) in f64, each row's
      NaN filled with the row's median, then 0.02, clipped at 0.005;
    - beta: raw `beta_60` at t-1; ADV: `expm1(clip(log_dollar_volume_20, 0, 28))` at t-1 in **f32**, then f64,
      clipped at 1e6;
    - sectors_pit: [T, N] int8 codes in force on each date (`_sectors_pit`, plan R1);
    - FF6 and rf: the notebook's SQL through pandas, forward-filled onto the dates, then 0.
    The calendar rows are the tables' from `cut` on, found with the notebook's unchecked searchsorted (prediction
    dates are calendar rows). The fields the notebook does not build (mom252, ret5d_fwd, ew_mkt_1d, factors_3f and
    the [N] `sectors`, each id's sector name on the last date) follow v27's formulas on these frames; the executor's
    generic evaluation reads them.
    """
    resolved = resolve_roles(models, base_role, roles, role_targets=role_targets)
    runs, base_doc = resolved.runs, resolved.base_doc
    warehouse = Path(check_warehouse(resolved.tables)["path"])

    preds_map = {role: _nb_predictions(run) for role, run in runs.items()}
    # NB:1451-1471, verbatim: the pandas pivots fix the frames' layout.
    base_df, sc_raw, keep = _pit_scores(preds_map[base_role], base_role)
    rt_raw = base_df.pivot(index="date", columns="security_id", values="label").reindex_like(sc_raw)
    sc_raw, rt_raw = sc_raw.loc[keep], rt_raw.loc[keep]
    dates = pd.DatetimeIndex(sc_raw.index)
    sec_ids = np.array(sc_raw.columns, dtype=np.int64)
    fold_ser = base_df.groupby("date")["fold"].first().reindex(dates)

    scores = {base_role: sc_raw.astype(np.float64)}
    for role in roles:
        if role == base_role:
            continue
        df_e = preds_map[role].dropna(subset=["score"]).copy()
        df_e["date"] = pd.to_datetime(df_e["date"])
        scores[role] = (
            df_e.pivot(index="date", columns="security_id", values="score")
            .reindex(index=dates, columns=sec_ids)
            .astype(np.float64)
        )
    scores = {role: scores[role] for role in roles}
    ret1d_df = rt_raw.astype(np.float64)

    features, manifest, targets = _tables(base_doc)
    feats = list(manifest["names"])
    if missing := [f for f in LAGGED_FEATURES if f not in feats]:
        raise ConfigError(f"the features table {base_doc['tables']['features']} has no {missing} column(s)")
    if "sigma_prev" not in targets:
        raise ConfigError(f"the targets table {base_doc['tables']['targets']} has no sigma_prev")
    # The notebook's DS rows: the panel from `cut` on (NB:539); a role's lookback as in load_inputs.
    cut = max(0, int(manifest["first_idx"]) - int(base_doc["lookback"]))
    calendar = np.asarray(features["calendar"])[cut:].astype("datetime64[D]")
    active_ids = np.asarray(features["ids"])
    X = np.asarray(features["raw"])[cut:]
    sigma_tab = np.asarray(targets["sigma_prev"])[cut:]
    beta_tab = _lagged(X, feats.index("beta_60"))
    mom_tab = _lagged(X, feats.index("mom_252_20"))
    # NB:661: expm1 in f32 on the whole lagged panel, as the notebook's DS holds it.
    nan_row = np.full((1, X.shape[1]), np.nan, dtype=np.float32)
    ldv = feats.index("log_dollar_volume_20")
    adv_tab = np.vstack([nan_row, np.expm1(np.clip(X[:-1, :, ldv], *_LOG_DV_CLIP))]).astype(np.float32)

    # NB:1470-1477, verbatim (no match check).
    d_idx = np.searchsorted(calendar, dates.to_numpy().astype("datetime64[D]"))
    c_idx = np.searchsorted(active_ids, sec_ids)
    sigma_prev = pd.DataFrame(sigma_tab[np.ix_(d_idx, c_idx)], index=dates, columns=sec_ids, dtype=np.float64)
    beta_prev = pd.DataFrame(beta_tab[np.ix_(d_idx, c_idx)], index=dates, columns=sec_ids, dtype=np.float64)
    adv20_prev = pd.DataFrame(
        adv_tab[np.ix_(d_idx, c_idx)], index=dates, columns=sec_ids, dtype=np.float64
    ).clip(lower=_ADV_MIN)
    # The notebook indexes its [D, N] table; computing it on the indexed dates and ids gives the same cells.
    sec_pit = _sectors_pit(warehouse, calendar[d_idx], active_ids[c_idx])
    sigma_prev = sigma_prev.T.fillna(sigma_prev.median(axis=1)).T.fillna(_PIT_SIGMA_FILL).clip(lower=VOL_FLOOR)

    # NB:1499-1509 (the warehouse is always there: check_warehouse raised otherwise).
    import duckdb

    with duckdb.connect(str(warehouse), read_only=True) as con:
        d0, d1 = dates[0].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d")
        df_ff = con.execute(
            f"SELECT date AS dt, {', '.join(FF6_COLUMNS)} FROM silver.market_factor "
            f"WHERE date BETWEEN DATE '{d0}' AND DATE '{d1}' ORDER BY date"
        ).df()
    df_ff["dt"] = pd.to_datetime(df_ff["dt"])
    ff6_df = df_ff.set_index("dt").reindex(dates).ffill().fillna(0.0)

    # Not in the notebook: v27's formulas (load_inputs) on the PIT frames, for the executor's evaluation.
    mom252 = pd.DataFrame(mom_tab[np.ix_(d_idx, c_idx)], index=dates, columns=sec_ids, dtype=np.float64)
    Y_sub = np.asarray(targets["raw_1d"])[cut:][:, c_idx].astype(np.float64)
    r5_mat = np.full((len(dates), len(sec_ids)), np.nan, dtype=np.float64)
    for k_i, ci in enumerate(d_idx):
        if ci + _FWD_DAYS - 1 < Y_sub.shape[0]:
            seg = Y_sub[ci : ci + _FWD_DAYS]
            ok = np.isfinite(seg).all(axis=0)
            r5_mat[k_i, ok] = np.prod(1.0 + seg[:, ok], axis=0) - 1.0
    ret5d_fwd = pd.DataFrame(r5_mat, index=dates, columns=sec_ids)
    ew_mkt_1d = ret1d_df.mean(axis=1).fillna(0.0)
    r_clean = ret1d_df.fillna(0.0)
    vol_fac = _factor(sigma_prev.where(ret1d_df.notna()).rank(axis=1, pct=True), r_clean)
    mom_fac = _factor(mom252.where(ret1d_df.notna()).rank(axis=1, pct=True), r_clean)
    factors_3f = pd.DataFrame({"MKT": ew_mkt_1d, "VOL": vol_fac, "MOM": mom_fac}, index=dates)
    sectors = np.array([SECTOR12_NAMES[c] for c in sec_pit[-1]], dtype=object)

    log.info(
        "point-in-time portfolio inputs: %d days (%s .. %s) x %d stocks, roles %s",
        len(dates), dates[0].date(), dates[-1].date(), len(sec_ids), {r: p.name for r, p in runs.items()},
    )  # fmt: skip
    return PortfolioInputs(
        dates=dates,
        sec_ids=sec_ids,
        folds=fold_ser,
        ret1d=ret1d_df,
        scores=scores,
        sigma_prev=sigma_prev,
        beta_prev=beta_prev,
        mom252=mom252,
        adv20=adv20_prev,
        ret5d_fwd=ret5d_fwd,
        ew_mkt_1d=ew_mkt_1d,
        factors_3f=factors_3f,
        ff6=ff6_df,
        sectors=sectors,
        role_runs={role: run.name for role, run in runs.items()},
        period=resolved.period,
        tables=resolved.tables,
        sectors_pit=sec_pit,
    )
