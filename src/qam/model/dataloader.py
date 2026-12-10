"""DataLoader: the tables `qam train` reads, its decision rows, walk-forward folds and date batches.

Tables (option B, notes-p2 §10): the latest finished data run of the same experiment name names the two tables
in its meta.json. Its `data` section must equal the experiment's, except `period`, which `qam data --start/--end`
may have overridden; then the data run's period wins (its end is the test end) and a warning says so. The
tables must sit on the same calendar and ids. A table built by code that has changed since is used with a
warning, never rebuilt here.

Rows are panel rows of the uncut tables; v27 works on cut rows (qam row = v27 row + cut). Everything below
copies v27's ops and dtypes (folds: training/folds.py; batches: targets/batch_sampler.py; decision rows:
data/warehouse_loader.py:160-162), because the batch contents and their random order feed bit-exact training.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from pydantic import ValidationError

from qam.common.cache import TableStore
from qam.common.errors import ConfigError
from qam.common.runs import latest_done
from qam.common.types import Batch, Labels, ModelInputs
from qam.data_processing.processor import DataProcessor
from qam.data_processing.targets import TARGET_HORIZONS
from qam.model.experiment import DataSpec, ModelExperiment, PeriodSpec

log = logging.getLogger(__name__)

TRAINING_SECTIONS = ("inputs", "splits", "architecture", "loss", "selection", "calibration", "training", "evaluation")


@dataclass(frozen=True)
class Fold:
    """Panel rows (int64) of one walk-forward fold, each block chronological."""

    name: str
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


@dataclass(frozen=True)
class Tables:
    """The two tables of a data run, as stored (arrays memory-mapped, read-only)."""

    keys: Mapping[str, str]  # {"features": key, "targets": key}
    features: Mapping[str, np.ndarray]
    features_manifest: dict
    targets: Mapping[str, np.ndarray]
    targets_manifest: dict


def block_dates(fold: Fold, calendar: np.ndarray) -> dict[str, dict]:
    """First and last date (ISO) and row count of a fold's train, val and test blocks; dates None when empty.

    model.json records them, so weights reloaded later are refused on blocks other than the ones they were
    trained for (another `splits` section, or a data run with another period end).
    """
    out = {}
    for block, rows in (("train", fold.train), ("val", fold.val), ("test", fold.test)):
        first, last = (str(calendar[rows[0]]), str(calendar[rows[-1]])) if len(rows) else (None, None)
        out[block] = {"first": first, "last": last, "rows": len(rows)}
    return out


def purge_rows(train_target: str, eval_target: str) -> int:
    """Decision rows dropped between train and val (and, with the embargo, between val and test).

    The longest label horizon in use + 1, so no training label overlaps a validation date: v27's 2 for the
    1-day experiments and 6 for risk_t5 (config/v27.yaml experiments.*.purge).
    """
    return max(TARGET_HORIZONS[train_target], TARGET_HORIZONS[eval_target]) + 1


def decision_rows(
    slots: np.ndarray,
    lookback: int,
    *,
    bad_cs: np.ndarray | None = None,
    max_missing: int | None = None,
    min_stocks: int = 20,
) -> np.ndarray:
    """Panel rows with a universe (slot 0 filled) and a full window before them.

    Equal to v27's rule on its cut rows (notes-p2 §10): qam slots are -1 before the period, where v27 cuts.
    When `bad_cs` and `max_missing` are given (v28 russell_pit), enforces >= min_stocks active slots across
    every row of [t - lookback, t) and >= min_stocks valid stocks on t.
    """
    cand = np.where((slots[:, 0] >= 0) & (np.arange(len(slots)) >= lookback))[0].astype(np.int64, copy=False)
    if bad_cs is None or max_missing is None:
        return cand
    n_active_day = (slots >= 0).sum(axis=1)
    active_ok_cs = np.concatenate([[0], np.cumsum((n_active_day >= min_stocks).astype(np.int32))])
    valid = []
    for ti in cand:
        if (active_ok_cs[ti] - active_ok_cs[ti - lookback]) < lookback:
            continue
        sl_ok = slots[ti][slots[ti] >= 0]
        if len(sl_ok) < min_stocks:
            continue
        miss_t = bad_cs[ti, sl_ok] - bad_cs[ti - lookback, sl_ok]
        if int((miss_t <= max_missing).sum()) >= min_stocks:
            valid.append(int(ti))
    return np.asarray(valid, dtype=np.int64)


def walk_forward_folds(
    rows: np.ndarray,
    calendar: np.ndarray,
    *,
    test_start: dt.date | np.datetime64,
    test_end: dt.date | np.datetime64,
    n_folds: int,
    purge: int,
    embargo: int,
    val_days: int,
    fold_windows: list[tuple[dt.date, dt.date]] | None = None,
) -> list[Fold]:
    """v27's expanding walk-forward folds (folds.py:8-37); every count is a position in `rows`, not a day.

    The test positions are split into `n_folds` blocks (earlier blocks take the extra row; empty blocks are
    skipped). Before each block: `purge + embargo` positions dropped, `val_days` of validation, `purge` dropped,
    and training on everything before. Where v27 would slice with a negative end (T10: training on almost every
    row, the validation and test blocks included) or leave no training row (an IndexError in its
    make_day_weights), this raises ConfigError.
    """
    days = calendar[rows]
    if fold_windows is not None:
        splits = [
            np.arange(
                int(np.searchsorted(days, np.datetime64(w_start, "D"), side="left")),
                int(np.searchsorted(days, np.datetime64(w_end, "D"), side="right")),
            )
            for w_start, w_end in fold_windows
        ]
    else:
        t0 = int(np.searchsorted(days, np.datetime64(test_start, "D")))
        t1 = int(np.searchsorted(days, np.datetime64(test_end, "D"), side="right"))
        splits = np.array_split(np.arange(t0, t1), n_folds)
    folds = []
    for i, test_pos in enumerate(splits, 1):
        if len(test_pos) == 0:
            continue
        name = f"fold_{i:02d}"
        hist_end = int(test_pos[0]) - purge - embargo
        val_start = max(0, hist_end - val_days)
        train_end = val_start - purge
        if hist_end < 0 or train_end <= 0:
            raise ConfigError(
                f"{name}: its test block starts at decision row {int(test_pos[0])} (of {len(rows)}), too early for "
                f"purge {purge} + embargo {embargo} + splits.val_days {val_days} + purge {purge} + a training row "
                "before it; move splits.test_start later or lower splits.val_days"
            )
        folds.append(Fold(name, rows[:train_end], rows[val_start:hist_end], rows[test_pos]))
    return folds


class DataLoader:
    def __init__(
        self,
        exp: ModelExperiment,
        tables: Tables,
        *,
        data_run_id: str,
        period: PeriodSpec,
        device: torch.device | str = "cpu",
    ):
        _require_training_sections(exp)
        self.exp, self.tables = exp, tables
        # The data run's period, which may differ from the experiment's (module docstring): the run's records
        # (meta.json, model.json) take it from here, never from the YAML.
        self.data_run_id, self.period = data_run_id, period
        self.period_end = period.end  # the end of the last test block
        self.device = torch.device(device)
        self.lookback, self.max_missing = exp.inputs.lookback, exp.inputs.max_missing
        self.purge = purge_rows(exp.training.target, exp.evaluation.target)
        f, y = tables.features, tables.targets
        self.decision_rows = decision_rows(
            np.asarray(f["slots"]),
            self.lookback,
            bad_cs=np.asarray(f["bad_cs"]) if exp.data.universe.russell_pit else None,
            max_missing=self.max_missing,
        )
        # Torch copies with v27's dtypes, on the training device as v27 keeps them (target_builder.py:125-133):
        # f16 features, int64 slots. On CUDA the batches are then cut on the GPU.
        dev = self.device
        self._xn = torch.from_numpy(np.array(f["normalized"])).to(dev)
        self._market = torch.from_numpy(np.array(f["market"])).to(dev)
        self._slots = torch.from_numpy(np.array(f["slots"])).long().to(dev)
        self._bad_cs = torch.from_numpy(np.array(f["bad_cs"])).to(dev)
        self._sectors = torch.from_numpy(np.array(f["sectors"])).long().to(dev) if "sectors" in f else None
        self._look_off = torch.arange(-self.lookback, 0, device=dev)
        targets = {"train": exp.training.target, "eval": exp.evaluation.target, "raw_1d": "raw_1d"}
        loaded: dict[str, torch.Tensor] = {}
        self._y = {}
        for role, target in targets.items():
            if target not in loaded:  # roles often share a target; copy each table column once
                loaded[target] = torch.from_numpy(np.array(y[target])).to(dev)
            self._y[role] = loaded[target]

    @staticmethod
    def data_run(exp: ModelExperiment, name: str) -> Path:
        """The latest finished `qam data <name>` run, checked as `from_experiment` checks it: every training section,
        the same `data` section but for `period`, both tables present. It reads no table and logs nothing, so
        `qam train` calls it before its run starts: every "run `qam data`" error then leaves no run dir behind.
        """
        _require_training_sections(exp, name)
        try:
            run_dir = latest_done("data", name)
        except ConfigError as err:
            raise ConfigError(f"{err}: run `qam data {name}` first") from None
        meta = _data_meta(run_dir, name)
        _check_data_section(exp, name, run_dir, warn=False)
        _check_tables_exist(meta.get("data") or {}, name, run_dir.name)
        return run_dir

    @classmethod
    def from_experiment(
        cls, exp: ModelExperiment, name: str, *, device: torch.device | str = "cpu", data_run: Path | None = None
    ) -> DataLoader:
        """The tables of a finished `qam data <name>` run, checked against `exp` (module docstring).

        `data_run` is that run's directory, which must be a finished data run of `name`; by default,
        `data_run(exp, name)`. `qam train` finds it before its own run starts, to name it as the run's input and
        to refuse without leaving a failed run behind.
        """
        if data_run is None:
            run_dir = cls.data_run(exp, name)
        else:
            _require_training_sections(exp, name)
            run_dir = Path(data_run)
        meta = _data_meta(run_dir, name)
        period = _check_data_section(exp, name, run_dir)
        tables = _read_tables(meta.get("data") or {}, name, run_dir.name)
        _warn_if_code_changed(exp, name, tables)
        log.info(
            "tables of data run %s: features %s, targets %s",
            run_dir.name, tables.keys["features"], tables.keys["targets"],
        )  # fmt: skip
        return cls(exp, tables, data_run_id=run_dir.name, period=period, device=device)

    @property
    def model_inputs(self) -> ModelInputs:
        """Sizes read from the tables, as v27 reads them from its arrays (T25)."""
        return ModelInputs(
            n_features=int(self._xn.shape[2]), market_dims=int(self._market.shape[1]), lookback=self.lookback
        )

    def folds(self) -> list[Fold]:
        s = self.exp.splits
        folds = walk_forward_folds(
            self.decision_rows,
            np.asarray(self.tables.features["calendar"]),
            test_start=s.test_start,
            test_end=self.period_end,
            n_folds=s.n_folds,
            purge=self.purge,
            embargo=s.embargo,
            val_days=s.val_days,
            fold_windows=s.fold_windows,
        )
        if not folds:
            raise ConfigError(
                f"no test block: no decision row from splits.test_start {s.test_start} to the data run's "
                f"period_end {self.period_end}; move splits.test_start before period_end"
            )
        return folds

    def batches(
        self, rows: np.ndarray, *, shuffle: bool, subsample: int | None, batch_dates: int
    ) -> Iterator[tuple[Batch, Labels]]:
        """Batches of `batch_dates` rows in the given order, or shuffled (notes-p2 §3).

        Random draws, as v27 makes them (they order bit-exact training): `shuffle` calls `np.random.shuffle` once,
        on a copy of `rows`, when the first batch is asked for; `subsample` < K draws `torch.randperm(K)` per batch,
        which keeps a random subset of slots in a random order, and a subsample of K or more draws nothing.
        Labels: "train" (training.target), "eval" (evaluation.target) and "raw_1d", each (y with NaN as 0, valid).
        """
        idx = np.array(rows, copy=True)
        if idx.size and int(idx.min()) < self.lookback:
            # The window would start at a negative row, which torch indexes from the panel's end.
            raise ValueError(f"row {int(idx.min())} has no full window: rows must be >= lookback {self.lookback}")
        if shuffle:
            np.random.shuffle(idx)
        for i in range(0, len(idx), batch_dates):
            t = torch.as_tensor(idx[i : i + batch_dates], dtype=torch.long, device=self.device)
            cols = self._slots[t]
            if subsample is not None and subsample < cols.shape[1]:
                # Drawn from the device's generator, as v27 does (on CUDA, not the CPU generator).
                cols = cols[:, torch.randperm(cols.shape[1], device=self.device)[:subsample]]
            safe = cols.clamp(min=0)
            real = cols >= 0
            # Rows in [t - lookback, t) with a NaN raw feature; bad_cs counts them cumulatively from row 0.
            miss = self._bad_cs[t[:, None], safe] - self._bad_cs[(t - self.lookback)[:, None], safe]
            mask = real & (miss <= self.max_missing)
            window = t[:, None, None] + self._look_off[None, None, :]
            x = self._xn[window, safe[:, :, None]].float().masked_fill(~mask[:, :, None, None], 0.0)
            labels = {}
            for role, y in self._y.items():
                value = torch.where(real, y[t[:, None], safe], float("nan"))
                labels[role] = (torch.nan_to_num(value, nan=0.0), mask & ~torch.isnan(value))
            sectors = (
                self._sectors[t[:, None], safe].masked_fill(~mask, -1)
                if self._sectors is not None
                else None
            )
            yield Batch(x=x, market=self._market[t], mask=mask, rows=t, cols=cols, sectors=sectors), labels


def _require_training_sections(exp: ModelExperiment, name: str | None = None) -> None:
    if missing := [s for s in TRAINING_SECTIONS if getattr(exp, s) is None]:
        where = f"experiment {name!r}" if name else "the experiment"
        raise ConfigError(f"{where} has no {missing} section(s): training needs every one of {list(TRAINING_SECTIONS)}")


def _data_meta(run_dir: Path, name: str) -> dict:
    """meta.json of a finished data run of experiment `name`; ConfigError for any other directory."""
    try:
        meta = json.loads((run_dir / "meta.json").read_text())
    except (OSError, ValueError) as err:
        problem = f"unreadable meta.json: {err}"
    else:
        seen = {k: meta.get(k) for k in ("task", "experiment", "status")} if isinstance(meta, dict) else None
        if seen == {"task": "data", "experiment": name, "status": "done"}:
            return meta
        problem = "meta.json is not an object" if seen is None else f"its meta.json has {seen}"
    raise ConfigError(
        f"{run_dir} is not a finished data run of experiment {name!r} ({problem}); run `qam data {name}`"
    )


def _check_data_section(exp: ModelExperiment, name: str, run_dir: Path, *, warn: bool = True) -> PeriodSpec:
    """The data run's period, once its `data` section is known to match the experiment's but for `period`.

    A different period is warned about once per load; `warn=False` is the pre-check that runs before it.
    """
    rerun = f"run `qam data {name}` to build tables for this experiment"
    try:
        raw = yaml.safe_load((run_dir / "experiment.resolved.yaml").read_text())
        theirs = DataSpec.model_validate(raw["data"])
    except (OSError, yaml.YAMLError, KeyError, TypeError, ValidationError) as err:
        raise ConfigError(f"data run {run_dir.name}: unreadable `data` section ({err}); {rerun}") from None
    mine, built = exp.data.model_dump(mode="json"), theirs.model_dump(mode="json")
    if differ := sorted(k for k in mine.keys() | built.keys() if k != "period" and mine.get(k) != built.get(k)):
        raise ConfigError(f"data run {run_dir.name} was built from another data section ({differ} differ); {rerun}")
    if warn and theirs.period != exp.data.period:
        # The data run's meta does not record overrides, so both causes are possible.
        log.warning(
            "data run %s covers the period %s .. %s, the experiment says %s .. %s: the data run's period differs "
            "(a --start/--end override, or a period edited without rerunning `qam data`); using the data run's "
            "period, so the test blocks end on %s",
            run_dir.name, theirs.period.start, theirs.period.end, exp.data.period.start, exp.data.period.end,
            theirs.period.end,
        )  # fmt: skip
    return theirs.period


def _check_tables_exist(keys: Mapping[str, str], name: str, run_id: str) -> None:
    for kind in ("features", "targets"):
        store, key = TableStore(kind), keys.get(kind)
        if not key or not store.exists(key):
            raise ConfigError(
                f"data run {run_id}: its {kind} table {key} is not under {store.root}; run `qam data {name}`"
            )


def _read_tables(keys: Mapping[str, str], name: str, run_id: str) -> Tables:
    _check_tables_exist(keys, name, run_id)
    read = {kind: TableStore(kind).read(keys[kind]) for kind in ("features", "targets")}
    (f, fm), (y, ym) = read["features"], read["targets"]
    for field in ("calendar", "ids"):
        if not np.array_equal(f[field], y[field]):
            raise ConfigError(
                f"data run {run_id}: the features table {keys['features']} and the targets table {keys['targets']} "
                f"have different {field}; run `qam data {name}`"
            )
    return Tables(dict(keys), f, fm, y, ym)


def _warn_if_code_changed(exp: ModelExperiment, name: str, tables: Tables) -> None:
    """Warn per table whose recorded code hashes differ from the current source; the table is used as built."""
    processor = DataProcessor(exp, exp.model_dump(mode="json"), name)
    for kind, manifest in (("features", tables.features_manifest), ("targets", tables.targets_manifest)):
        built = manifest.get("code") or {}
        # The code files do not depend on the warehouse; passing the recorded identity avoids a stat of a
        # warehouse this machine may not have.
        warehouse = manifest.get("warehouse") or {"unknown": True}
        _, files = processor.table_inputs(warehouse)[kind]
        now = TableStore.code_hashes(files)
        if changed := sorted(f for f in now.keys() | built.keys() if now.get(f) != built.get(f)):
            log.warning(
                "%s table %s was built by other code (%s changed since); using it as built. "
                "Run `qam data %s` to rebuild it with the current code",
                kind, tables.keys[kind], ", ".join(changed), name,
            )  # fmt: skip
