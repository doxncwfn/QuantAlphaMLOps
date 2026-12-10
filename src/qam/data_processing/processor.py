"""DataProcessor: OHLCV -> universe -> features -> targets -> two hashed tables (`qam data`).

One price read over the shared panel (the period plus the feature set's warmup), then universe selection, the
feature set on the universe ids, the normalizer, the market state, and the targets. Everything runs on CPU and on
every panel row: tables are stored uncut, and the P2 dataloader applies `lookback`.

Two tables, each keyed by the hash of the spec and the code that builds it, so they are built once and reused:
- features: the whole `data` section and the warehouse identity; prices, universe, transforms, processor,
  the market-state file and every feature-set file of the set's class hierarchy below FeatureSet (a set that
  inherits its formulas from another file is rebuilt when that file changes).
- targets: `period`, `universe`, the warmup and the warehouse identity; prices, universe, transforms, processor,
  targets. A different feature set (same warmup), market state or normalizer reuses the targets table.
The warehouse identity is the file's size and mtime, not its path: a re-pulled or different warehouse gets new
tables, and an identical file read through another path keeps its tables. `common/types.py` is not hashed: it
holds containers only, and P2/P3 keep extending it.
Each manifest records its provenance: the producing run's id, and the `spec` and `code` hashed into its key.
Library versions are recorded, not hashed; reusing a table built under other versions logs a warning.
"""
from __future__ import annotations

import inspect
import logging
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from qam.common.cache import TableStore
from qam.common.config import log_overrides, overrides
from qam.common.errors import ConfigError
from qam.common.runs import Run
from qam.common.settings import settings
from qam.common.types import PanelContext, Prices, Universe
from qam.common.versions import library_versions
from qam.data_processing import prices as prices_mod
from qam.data_processing import targets as targets_mod
from qam.data_processing import transforms
from qam.data_processing import universe as universe_mod
from qam.data_processing.feature_sets.base import FeatureSet
from qam.data_processing.market_states.base import MarketState, check_required_features
from qam.model.experiment import ModelExperiment

log = logging.getLogger(__name__)


def _source(obj: object) -> Path:
    return Path(inspect.getfile(obj))


def _feature_set_sources(feature_set: FeatureSet) -> list[Path]:
    """The files of the set's class and of every ancestor below FeatureSet, leaf first, without repeats."""
    files: list[Path] = []
    for cls in type(feature_set).__mro__:
        if cls is FeatureSet:
            break
        if _source(cls) not in files:
            files.append(_source(cls))
    return files


def warehouse_identity(path: Path) -> dict[str, int]:
    """Size and mtime of the warehouse file: hashed into both table keys and written to both manifests."""
    try:
        st = path.stat()
    except OSError as err:
        raise ConfigError(f"cannot read the warehouse {path}: {err.strerror}") from None
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


@dataclass(frozen=True)
class _Table:
    store: TableStore
    key: str
    spec: dict
    code: dict[str, str]  # package-relative file -> sha256, as hashed

    @classmethod
    def of(cls, kind: str, spec: dict, files: list[Path]) -> _Table:
        code = TableStore.code_hashes(files)
        return cls(TableStore(kind), TableStore.key_of(spec, code), spec, code)


def _warn_if_built_elsewhere(table: _Table, current: dict[str, str]) -> None:
    """Warn for each library version or platform the reused table was built under that differs from now.

    Versions are not in the key (the same code under a patch release keeps its tables), but they can change low
    bits, so a reuse across environments is logged rather than silent.
    """
    built = table.store.manifest(table.key).get("versions", {})
    for name, now in current.items():
        if built.get(name) != now:
            log.warning(
                "%s table %s was built with %s %s; this environment has %s %s. Reusing it",
                table.store.kind, table.key, name, built.get(name), name, now,
            )  # fmt: skip


class DataProcessor:
    Config = ModelExperiment

    def __init__(self, exp: ModelExperiment, resolved: dict, name: str):
        self.exp, self.resolved, self.name = exp, resolved, name
        data = exp.data
        self.feature_set = FeatureSet.load(data.features.name, data.features.params)
        self.market_state = MarketState.load(data.market_state.name, data.market_state.params)

    def table_inputs(self, warehouse: dict[str, int] | None = None) -> dict[str, tuple[dict, list[Path]]]:
        """{kind: (spec, code files)} hashed into each table's key.

        `warehouse` is the warehouse identity; by default, that of the current QAM_WAREHOUSE file.
        """
        data = self.resolved["data"]
        warehouse = warehouse or warehouse_identity(settings().warehouse)
        shared = [_source(m) for m in (prices_mod, universe_mod, transforms, sys.modules[__name__])]
        extra_code = []
        if self.exp.data.universe.russell_pit:
            from qam.portfolio import inputs as portfolio_inputs

            extra_code.append(_source(portfolio_inputs))
        features_code = [*shared, *extra_code, *_feature_set_sources(self.feature_set), _source(type(self.market_state))]
        targets_spec = {
            "period": data["period"],
            "universe": data["universe"],
            "warmup_calendar_days": self.feature_set.WARMUP_CALENDAR_DAYS,
            "warehouse": warehouse,
        }
        return {
            "features": ({"data": data, "warehouse": warehouse}, features_code),
            "targets": (targets_spec, [*shared, _source(targets_mod)]),
        }

    def table_keys(self, warehouse: dict[str, int] | None = None) -> tuple[str, str]:
        """(features key, targets key)."""
        inputs = self.table_inputs(warehouse)
        return tuple(TableStore(kind).key(*inputs[kind]) for kind in ("features", "targets"))

    def run(self) -> Path:
        # Before any work: a mismatched pair must not leave a run dir or half a build behind.
        check_required_features(self.market_state, self.feature_set.NAMES)
        warehouse = settings().warehouse
        # One stat for the keys and the manifests, so both describe the same file.
        identity = warehouse_identity(warehouse)
        # Code hashed once: the key and the manifest's `code` come from the same bytes.
        tables = {kind: _Table.of(kind, spec, files) for kind, (spec, files) in self.table_inputs(identity).items()}
        with Run.start("data", self.name, self.resolved, inputs=[str(warehouse)]) as run:
            # load_experiment warned before the run existed; again here so run.log has it.
            log_overrides(overrides(self.exp))
            run.set_meta(
                data={kind: table.key for kind, table in tables.items()},
                env={**library_versions(), "device": "cpu"},
            )
            self._build(warehouse, identity, tables, run.id)
        return run.path

    def _build(self, warehouse: Path, identity: dict[str, int], tables: dict[str, _Table], run_id: str) -> None:
        versions = library_versions()
        todo = set()
        for kind, table in tables.items():
            if table.store.exists(table.key):
                log.info("reusing %s table %s", kind, table.key)
                _warn_if_built_elsewhere(table, versions)
            else:
                todo.add(kind)
        if not todo:
            return

        data = self.exp.data
        start, end = data.period.start, data.period.end
        prices = prices_mod.load_prices(warehouse, start, end, self.feature_set.WARMUP_CALENDAR_DAYS)
        first_idx, last_idx = prices_mod.period_rows(prices.calendar, start, end)
        if last_idx < first_idx:
            raise ConfigError(f"no trading day in the period {start} .. {end} of {warehouse}")
        self._check_panel_rows(len(prices.calendar), start, end)
        in_russell_pit = (
            prices_mod.load_russell_pit(warehouse, prices.calendar, prices.ids)
            if data.universe.russell_pit
            else None
        )
        universe = universe_mod.select(
            prices, first_idx, last_idx, **data.universe.model_dump(), in_russell_pit=in_russell_pit
        )
        active = prices_mod.select_columns(prices, universe.ids)
        panel = PanelContext(prices, universe_mod.panel_membership(universe, prices, in_russell_pit=in_russell_pit))

        def manifest(table: _Table, **fields) -> dict:
            return {
                **fields,
                "first_idx": first_idx,
                "last_idx": last_idx,
                "versions": versions,
                "warehouse": identity,
                "run_id": run_id,
                "spec": table.spec,
                "code": table.code,
            }

        if "features" in todo:
            table = tables["features"]
            arrays, fields = self._features(active, universe, panel, warehouse if data.universe.russell_pit else None)
            path = table.store.write(table.key, arrays, manifest(table, **fields))
            log.info("features table %s written: %s", table.key, path)
        if "targets" in todo:
            table = tables["targets"]
            arrays = {**targets_mod.build_targets(active), "calendar": active.calendar, "ids": active.ids}
            path = table.store.write(table.key, arrays, manifest(table))
            log.info("targets table %s written: %s", table.key, path)

    def _check_panel_rows(self, rows: int, start: date, end: date) -> None:
        # Shorter panels fail deep inside the rolling windows with an opaque shape error (v27 does the same).
        minimum = self.feature_set.MIN_PANEL_ROWS
        if rows < minimum:
            raise ConfigError(
                f"the price panel of the period {start} .. {end} has {rows} rows "
                f"({self.feature_set.WARMUP_CALENDAR_DAYS} calendar days of warmup included), below the minimum "
                f"{minimum} of feature set {self.feature_set.name!r}: start the period later"
            )

    def _features(
        self, active: Prices, universe: Universe, panel: PanelContext, warehouse: Path | None = None
    ) -> tuple[dict[str, np.ndarray], dict]:
        raw = self.feature_set.build_with_panel(active, panel)
        # [D] f32; NaN for a set that computes no point-in-time market return (v27_f34: nobody reads it).
        r_mkt = raw.r_mkt if raw.r_mkt is not None else np.full(len(active.calendar), np.nan, dtype=np.float32)
        normalized = transforms.NORMALIZERS[self.exp.data.normalizer.name](raw.values, universe.membership)
        market = self.market_state.build(raw, universe.membership)
        arrays = {
            "calendar": active.calendar,
            "ids": universe.ids,
            "raw": raw.values,
            "normalized": normalized,
            "market": market,
            "slots": universe.slots,
            "membership": universe.membership,
            "bad_cs": transforms.bad_row_counts(raw.values),
            "refresh_row": universe.refresh_row,
            "until_row": universe.until_row,
            "refresh_sid": universe.refresh_sid,
            "burn_refresh_row": universe.burn_refresh_row,
            "burn_refresh_sid": universe.burn_refresh_sid,
            "r_mkt": r_mkt,
        }
        if warehouse is not None:
            from qam.portfolio.inputs import _sectors_pit

            cal_prev = np.concatenate([[active.calendar[0] - np.timedelta64(1, "D")], active.calendar[:-1]])
            arrays["sectors"] = _sectors_pit(warehouse, cal_prev, universe.ids)
        manifest = {"names": list(raw.names), "market_dims": self.market_state.dims()}
        return arrays, manifest
