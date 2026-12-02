"""Evaluator: test-period rank IC and tail IC of the predictions on `evaluation.target`, per date, fold and overall.

v27 computes no test-period metrics in its training stage (notes-p2 §6); qam reports them with v27's metric functions
(`model.metrics`, bit-exact with v27), so the per-date values are what v27's functions give on the same arrays.

- The target is read from the targets table (date -> panel row, security_id -> table column), never from the
  predictions' `label` column, which is raw_1d in every experiment (T13).
- Each test date is scored on its own [1, n] row: only that date's n predicted names, in predictions order
  (date-major, slot order, as the Predictor and v27 write them). Never padded to another date's width: argsort
  orders ties by position, so padding would make a date's value depend on the other dates. valid = finite score and
  finite target; invalid cells are zeroed, as v27 zeroes its labels, since masked_corr multiplies them by 0.
- Per date: rank IC and tail IC where the date qualifies (MIN_CROSS_SECTION valid names; for the tail also
  TAIL_MIN_NAMES names in the tails), NaN otherwise. Never pooled across dates (cross-sectional invariant).
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import torch

from qam.common.errors import ConfigError
from qam.common.io import atomic_write_text
from qam.model.metrics import MIN_CROSS_SECTION, daily_rank_ic, daily_tail_ic, tail_qualifying_days

if TYPE_CHECKING:
    from qam.model.dataloader import DataLoader
    from qam.model.experiment import ModelExperiment

log = logging.getLogger(__name__)

METRICS_FILE = "metrics.json"
PER_DATE_FILE = "metrics_per_date.parquet"
PER_DATE_SCHEMA = {"date": pl.Date, "fold": pl.String, "rank_ic": pl.Float32, "tail_ic": pl.Float32, "n": pl.Int64}


class Evaluator:
    def __init__(self, exp: ModelExperiment):
        self.target = exp.evaluation.target
        self.tail_q = float(exp.evaluation.tail_q)

    def evaluate(self, predictions: pl.DataFrame, loader: DataLoader, out_dir: Path) -> dict:
        """Write `out_dir/metrics_per_date.parquet` and `out_dir/metrics.json`; return the metrics.json document."""
        per_date = self.per_date(predictions, loader)
        doc = {
            "target": self.target,
            "tail_q": self.tail_q,
            "min_cross_section": MIN_CROSS_SECTION,
            "overall": summarize(per_date),
            "folds": {
                fold: summarize(per_date.filter(pl.col("fold") == fold))
                for fold in per_date["fold"].unique(maintain_order=True)
            },
        }
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        per_date.write_parquet(out_dir / PER_DATE_FILE)
        atomic_write_text(out_dir / METRICS_FILE, json.dumps(doc, indent=2, allow_nan=False) + "\n")
        o = doc["overall"]
        log.info(
            "evaluation on %s: rank IC %s over %d days, tail IC %s over %d days",
            self.target, o["rank_ic_mean"], o["n_days_rank_ic"], o["tail_ic_mean"], o["n_days_tail_ic"],
        )  # fmt: skip
        return doc

    @torch.no_grad()
    def per_date(self, predictions: pl.DataFrame, loader: DataLoader) -> pl.DataFrame:
        """One row per test date, in predictions order: date, fold, rank_ic, tail_ic (f32, NaN if the date does
        not qualify) and n (valid names)."""
        dates, folds, days = self.cross_sections(predictions, loader)
        rank_ic = np.full(len(days), np.nan, np.float32)
        tail_ic = np.full(len(days), np.nan, np.float32)
        n = np.zeros(len(days), np.int64)
        for i, (scores, target, valid) in enumerate(days):
            s, y, m = (torch.from_numpy(a[None, :]) for a in (scores, target, valid))
            n[i] = int(valid.sum())
            rank_ic[i] = _one(daily_rank_ic(s, y, m), n[i] >= MIN_CROSS_SECTION)
            tail_ic[i] = _one(daily_tail_ic(s, y, m, q=self.tail_q), tail_qualifying_days(s, m, q=self.tail_q))
        return pl.DataFrame(
            {"date": dates, "fold": folds, "rank_ic": rank_ic, "tail_ic": tail_ic, "n": n},
            schema=PER_DATE_SCHEMA,
        )

    def cross_sections(
        self, predictions: pl.DataFrame, loader: DataLoader
    ) -> tuple[np.ndarray, list[str], list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
        """(dates, folds, per date (scores f32 [n], target f32 [n], valid bool [n])), one per test date."""
        if predictions.is_empty():
            # An empty frame names no fold; a DataLoader does (test fakes may not).
            folds = [f.name for f in loader.folds()] if hasattr(loader, "folds") else []
            where = f" of {', '.join(folds)}" if folds else ""
            raise ConfigError(
                f"no predictions to evaluate: the test blocks{where} hold no scored slot (every slot masked); "
                "check splits.test_start, inputs.max_missing and the data run's period"
            )
        y = loader.tables.targets
        calendar, ids, table = np.asarray(y["calendar"]), np.asarray(y["ids"]), np.asarray(y[self.target])
        frame = predictions.select("date", "security_id", "score", "fold").with_columns(
            pl.struct("date", "fold").rle_id().alias("_day")
        )
        if frame.select(pl.struct("date", "security_id").is_duplicated().any()).item():
            raise ValueError("the predictions hold a (date, security_id) twice")
        days = frame.group_by("_day", maintain_order=True).agg(pl.first("date"), pl.first("fold"), pl.len())
        if days["date"].n_unique() != days.height:
            raise ValueError("the predictions hold a test date twice (not contiguous, or in two folds)")
        rows = _positions(calendar, frame["date"].to_numpy().astype(calendar.dtype), "date")
        cols = _positions(ids, frame["security_id"].to_numpy(), "security_id")
        score = frame["score"].to_numpy().astype(np.float32)
        value = table[rows, cols].astype(np.float32, copy=False)
        ok = np.isfinite(score) & np.isfinite(value)
        score, value = np.where(ok, score, np.float32(0)), np.where(ok, value, np.float32(0))
        # rle_id groups are contiguous runs of the frame, in order.
        bounds = np.concatenate([[0], np.cumsum(days["len"].to_numpy().astype(np.int64))])
        cross = [(score[a:b], value[a:b], ok[a:b]) for a, b in zip(bounds[:-1], bounds[1:], strict=True)]
        return days["date"].to_numpy(), days["fold"].to_list(), cross


def _one(values: torch.Tensor, qualifies: torch.Tensor | bool) -> float:
    """A one-date metric (0 or 1 value) as a float, NaN when the date does not qualify."""
    qualifies = bool(qualifies)
    if len(values) != int(qualifies):
        raise RuntimeError(f"{len(values)} metric values for a date that qualifies: {qualifies}")
    return float(values[0]) if qualifies else math.nan


def _positions(keys: np.ndarray, wanted: np.ndarray, name: str) -> np.ndarray:
    """Index in `keys` of each wanted value; ValueError naming the first one missing.

    `keys` must be unique (calendar dates, table ids): with a repeated key, searchsorted would pick one of them.
    """
    order = np.argsort(keys, kind="stable")
    at = np.searchsorted(keys, wanted, sorter=order).clip(max=len(keys) - 1)
    found = order[at]
    if missing := np.flatnonzero(keys[found] != wanted).tolist():
        raise ValueError(f"{name} {wanted[missing[0]]} of the predictions is not in the targets table")
    return found


def summarize(per_date: pl.DataFrame) -> dict:
    """Mean rank IC, ICIR (mean / std, ddof 1), hit share (rank IC > 0), mean tail IC and day counts, in f64 over the
    qualifying dates; null where there are too few days (strict JSON)."""
    ic = per_date["rank_ic"].drop_nans().to_numpy().astype(np.float64)
    tail = per_date["tail_ic"].drop_nans().to_numpy().astype(np.float64)
    std = float(ic.std(ddof=1)) if len(ic) >= 2 else math.nan
    return {
        "rank_ic_mean": _finite(ic.mean()) if len(ic) else None,
        "rank_ic_ir": _finite(ic.mean() / std) if len(ic) >= 2 and std > 0 else None,
        "rank_ic_hit": _finite((ic > 0).mean()) if len(ic) else None,
        "tail_ic_mean": _finite(tail.mean()) if len(tail) else None,
        "n_days_rank_ic": len(ic),
        "n_days_tail_ic": len(tail),
        "n_dates": per_date.height,
    }


def _finite(x: float) -> float | None:
    x = float(x)
    return x if math.isfinite(x) else None
