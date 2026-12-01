"""Evaluator: test-period rank IC and tail IC of the predictions on `evaluation.target`, per date, fold and overall.

v27 computes no test-period metrics in its training stage (notes-p2 §6), so there is no end-to-end oracle: parity is
v27's metric functions (`units` stage) applied to the same per-date arrays, built here from v27's own predictions
and v27's own target panel (the `dataset_trace` dump), independently of the Evaluator's join.
"""
import json
import math
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from qam.common.errors import ConfigError
from qam.model.dataloader import Tables
from qam.model.evaluator import METRICS_FILE, PER_DATE_FILE, Evaluator
from qam.model.experiment import EvaluationSpec
from qam.model.metrics import MIN_CROSS_SECTION
from qam.model.predictor import PREDICTIONS_SCHEMA
from tests.oracle.parity import PARITY_THREADS, TRAIN_CONFIGS, assert_bitexact, run_units

PER_DATE_SCHEMA = pl.Schema(
    {"date": pl.Date, "fold": pl.String, "rank_ic": pl.Float32, "tail_ic": pl.Float32, "n": pl.Int64}
)


@pytest.fixture(autouse=True)
def _pinned_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(PARITY_THREADS)
    yield
    torch.set_num_threads(before)


def _strict_json(path) -> dict:
    def refuse(token):
        raise ValueError(f"non-strict JSON constant {token}")

    return json.loads(path.read_text(), parse_constant=refuse)


def _oracle_days(preds: pl.DataFrame, trace) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per test date, in predictions order: [1, n] scores, v27's raw_5d and valid over the date's n names in
    predictions order (invalid cells 0); built from v27's dataset (cut panel, active ids), not the qam tables."""
    calendar = np.load(trace / "full_calendar.npy")[int(np.load(trace / "cut.npy")) :]
    active = np.load(trace / "active_ids.npy")
    y = np.load(trace / "Y_raw_5d.npy")
    row_of = {d: i for i, d in enumerate(calendar.astype("datetime64[D]").tolist())}
    col_of = {int(s): j for j, s in enumerate(active.tolist())}
    days = []
    for (date,), day in preds.group_by("date", maintain_order=True):
        r = row_of[date]
        target = np.array([y[r, col_of[int(s)]] for s in day["security_id"]], dtype=np.float32)
        scores = day["score"].to_numpy()
        ok = np.isfinite(scores) & np.isfinite(target)
        days.append((np.where(ok, scores, 0)[None], np.where(ok, target, 0)[None], ok[None]))
    return days


def test_metrics_match_units_on_oracle_predictions(qam_trained, oracle_train, oracle_trace, tmp_path):
    config_id = "train_wide"
    t = qam_trained(config_id)
    torch.set_num_threads(PARITY_THREADS)
    experiment = TRAIN_CONFIGS[config_id].experiment
    preds = pl.read_parquet(oracle_train(config_id) / "alpha" / f"predictions_{experiment}.parquet")
    assert t.exp.evaluation.target == "raw_5d"

    result = Evaluator(t.exp).evaluate(preds, t.loader, tmp_path)
    per_date = pl.read_parquet(tmp_path / PER_DATE_FILE)
    assert per_date.schema == PER_DATE_SCHEMA
    assert per_date["date"].to_list() == preds["date"].unique(maintain_order=True).to_list()

    # The trace `wide` is the data section of train_wide (same warehouse, top_k 120). One units case per date.
    days = _oracle_days(preds, oracle_trace("wide"))
    q = t.exp.evaluation.tail_q
    cases = {f"d{i}": {"mt_scores": s, "mt_y": y, "mt_valid": m, "mt_q": q} for i, (s, y, m) in enumerate(days)}
    want = run_units(cases, workdir=tmp_path / "units", threads=PARITY_THREADS)

    def per_day(metric: str) -> np.ndarray:
        values = [want[f"d{i}"][metric] for i in range(len(days))]
        assert all(len(v) <= 1 for v in values)
        return np.array([v[0] if len(v) else np.nan for v in values], dtype=np.float32)

    n = np.array([m.sum() for _, _, m in days], dtype=np.int64)
    assert_bitexact(per_date["n"].to_numpy(), n, "n")
    v27_rank, v27_tail = per_day("rank_ic"), per_day("tail_ic")
    assert_bitexact(per_date["rank_ic"].to_numpy(), v27_rank, "rank IC per date")
    assert_bitexact(per_date["tail_ic"].to_numpy(), v27_tail, "tail IC per date")
    assert np.array_equal(~np.isnan(v27_rank), n >= MIN_CROSS_SECTION)
    # Teeth: real tail-IC days, and the parquet keeps every test date (NaN where a metric does not qualify).
    n_rank, n_tail = int((~np.isnan(v27_rank)).sum()), int((~np.isnan(v27_tail)).sum())
    assert 0 < n_tail < n_rank < len(days)

    folds = preds["fold"].unique(maintain_order=True).to_list()
    assert list(result["folds"]) == folds
    assert result["overall"]["n_days_rank_ic"] == n_rank
    assert result["overall"]["n_days_tail_ic"] == n_tail
    assert result["overall"]["rank_ic_mean"] == pytest.approx(float(np.nanmean(v27_rank.astype(np.float64))))
    assert _strict_json(tmp_path / METRICS_FILE) == result


def _tables(calendar, ids, **targets) -> Tables:
    arrays = {"calendar": np.array(calendar, dtype="datetime64[D]"), "ids": np.array(ids, dtype=np.int64)}
    return Tables(keys={}, features={}, features_manifest={}, targets={**arrays, **targets}, targets_manifest={})


def _exp(target: str = "raw_5d", tail_q: float = 0.05):
    return SimpleNamespace(evaluation=EvaluationSpec(target=target, tail_q=tail_q))


def _predictions(rows: list[tuple]) -> pl.DataFrame:
    """(date, security_id, score, label, fold) rows in the v27 schema."""
    cols = list(zip(*rows, strict=True))
    return pl.DataFrame(dict(zip(PREDICTIONS_SCHEMA, cols, strict=True)), schema=PREDICTIONS_SCHEMA)


def _hand_case():
    """Four test dates in two folds, on a 4-row targets table with 70 ids stored in reverse id order.

    d1 (fold_a): 60 names, score = target order            -> rank IC 1, tail IC 1 (3 + 3 tail names)
    d2 (fold_a): 20 names, score reversed                  -> rank IC -1, tail IC NaN (2 tail names < 6)
    d3 (fold_b): 23 names; 2 NaN targets, 1 NaN score; the 20 valid ones with one adjacent swap
                                                           -> rank IC 1 - 6*2/(20*399), tail NaN
    d4 (fold_b): 10 names                                  -> both NaN (< MIN_CROSS_SECTION)
    """
    dates = [np.datetime64("2020-01-02") + np.timedelta64(i, "D") for i in range(4)]
    ids = np.arange(170, 100, -1, dtype=np.int64)  # table order is not the id order
    raw_5d = np.full((4, len(ids)), np.nan, np.float32)
    col = {int(s): j for j, s in enumerate(ids)}
    rows = []

    def add(r, fold, sids, scores, targets):
        for s, sc, y in zip(sids, scores, targets, strict=True):
            raw_5d[r, col[s]] = y
            rows.append((dates[r].astype(object), s, float(sc), float("nan"), fold))

    rng = np.random.default_rng(3)
    sids = rng.permutation(np.arange(101, 171))[:60].tolist()
    add(0, "fold_a", sids, np.arange(60) * 0.1, np.arange(60) * 0.01)
    sids = list(range(101, 121))
    add(1, "fold_a", sids, -np.arange(20.0), np.arange(20) * 0.01)
    sids = list(range(130, 153))
    sc = np.arange(23, dtype=np.float64)
    sc[[4, 5]] = sc[[5, 4]]  # one adjacent swap among the valid names
    sc[21] = np.nan
    y = np.arange(23) * 0.01
    y[[0, 22]] = np.nan
    add(2, "fold_b", sids, sc, y)
    add(3, "fold_b", list(range(160, 170)), np.arange(10.0), np.arange(10.0))
    return _predictions(rows), _tables(dates, ids, raw_5d=raw_5d)


def test_handcomputed_small_case(tmp_path):
    preds, tables = _hand_case()
    result = Evaluator(_exp()).evaluate(preds, SimpleNamespace(tables=tables), tmp_path)
    per_date = pl.read_parquet(tmp_path / PER_DATE_FILE)
    assert per_date.schema == PER_DATE_SCHEMA
    assert per_date["fold"].to_list() == ["fold_a", "fold_a", "fold_b", "fold_b"]
    assert per_date["n"].to_list() == [60, 20, 20, 10]
    swap = 1.0 - 6.0 * 2 / (20 * 399)
    # f32 ranks and sqrt: hand values to f32 precision (the oracle test pins the bits).
    rank_ic = per_date["rank_ic"].to_list()
    assert rank_ic[:3] == pytest.approx([1.0, -1.0, swap], abs=1e-6)
    assert math.isnan(rank_ic[3])
    tail_ic = per_date["tail_ic"].to_list()
    assert tail_ic[0] == pytest.approx(1.0, abs=1e-6)
    assert all(math.isnan(v) for v in tail_ic[1:])

    doc = _strict_json(tmp_path / METRICS_FILE)
    assert doc == result
    assert doc["target"] == "raw_5d" and doc["tail_q"] == 0.05
    a, b, overall = doc["folds"]["fold_a"], doc["folds"]["fold_b"], doc["overall"]
    assert a["n_days_rank_ic"] == 2 and a["n_days_tail_ic"] == 1 and a["n_dates"] == 2
    assert a["rank_ic_mean"] == pytest.approx(0.0, abs=1e-6)
    assert a["rank_ic_ir"] == pytest.approx(0.0, abs=1e-6)
    assert a["rank_ic_hit"] == 0.5
    assert a["tail_ic_mean"] == pytest.approx(1.0, abs=1e-6)
    # One qualifying day: no ICIR (std needs 2 days); no tail day: no mean, null in strict JSON.
    assert b["n_days_rank_ic"] == 1 and b["rank_ic_ir"] is None and b["rank_ic_hit"] == 1.0
    assert b["n_days_tail_ic"] == 0 and b["tail_ic_mean"] is None and b["n_dates"] == 2
    ics = np.array([1.0, -1.0, swap])
    assert overall["n_days_rank_ic"] == 3 and overall["n_dates"] == 4
    assert overall["rank_ic_mean"] == pytest.approx(ics.mean(), abs=1e-6)
    assert overall["rank_ic_ir"] == pytest.approx(ics.mean() / ics.std(ddof=1), abs=1e-6)
    assert overall["rank_ic_hit"] == pytest.approx(2 / 3)


def test_eval_target_from_targets_table(tmp_path):
    # risk_t5 trains on risk_5d and is evaluated on raw_5d from the targets table; the predictions' `label` column is
    # raw_1d in every experiment (T13) and must not be used.
    preds, tables = _hand_case()
    raw_5d = tables.targets["raw_5d"]
    reversed_1d = np.where(np.isnan(raw_5d), np.nan, -raw_5d).astype(np.float32)
    targets = {**tables.targets, "raw_1d": reversed_1d, "risk_5d": reversed_1d}
    tables = Tables(keys={}, features={}, features_manifest={}, targets=targets, targets_manifest={})
    col = {int(s): j for j, s in enumerate(tables.targets["ids"])}
    row = {d: i for i, d in enumerate(tables.targets["calendar"].tolist())}
    label = [float(reversed_1d[row[d], col[s]]) for d, s in zip(preds["date"], preds["security_id"], strict=True)]
    preds = preds.with_columns(pl.Series("label", label, dtype=pl.Float32))
    loader = SimpleNamespace(tables=tables)

    on_5d = Evaluator(_exp("raw_5d")).evaluate(preds, loader, tmp_path / "raw_5d")
    on_1d = Evaluator(_exp("raw_1d")).evaluate(preds, loader, tmp_path / "raw_1d")
    first = pl.read_parquet(tmp_path / "raw_5d" / PER_DATE_FILE)["rank_ic"][0]
    assert first == pytest.approx(1.0, abs=1e-6)  # raw_5d, not the reversed label
    assert pl.read_parquet(tmp_path / "raw_1d" / PER_DATE_FILE)["rank_ic"][0] == pytest.approx(-1.0, abs=1e-6)
    assert on_5d["target"] == "raw_5d" and on_1d["target"] == "raw_1d"
    assert on_5d["overall"]["rank_ic_mean"] == pytest.approx(-on_1d["overall"]["rank_ic_mean"], abs=1e-6)


def test_unknown_date_or_id_rejected(tmp_path):
    preds, tables = _hand_case()
    loader = SimpleNamespace(tables=tables)
    with pytest.raises(ValueError, match="security_id"):
        Evaluator(_exp()).evaluate(preds.with_columns(pl.lit(999, pl.Int64).alias("security_id")), loader, tmp_path)
    late = preds.with_columns(pl.col("date").dt.offset_by("1y"))
    with pytest.raises(ValueError, match="date"):
        Evaluator(_exp()).evaluate(late, loader, tmp_path)
    with pytest.raises(ValueError, match="twice"):
        Evaluator(_exp()).evaluate(pl.concat([preds, preds.head(1)]), loader, tmp_path)


def test_date_metrics_do_not_depend_on_other_dates(tmp_path):
    # Tied targets: argsort orders ties by position, so a date computed in a row padded to another date's width
    # would rank them differently. Each date is its own row of only its names: alone or beside a 400-name date,
    # the same bits.
    rng = np.random.default_rng(0)
    dates = [np.datetime64("2021-03-01"), np.datetime64("2021-03-02")]
    ids = np.arange(1, 401, dtype=np.int64)
    raw_5d = np.full((2, len(ids)), np.nan, np.float32)
    raw_5d[0, :60] = rng.integers(0, 3, 60) * np.float32(0.01)
    raw_5d[1] = rng.standard_normal(len(ids)).astype(np.float32)
    tables = _tables(dates, ids, raw_5d=raw_5d)

    def day(r, n):
        scores = rng.standard_normal(n)
        return [(dates[r].astype(object), int(ids[j]), float(scores[j]), float("nan"), "fold_a") for j in range(n)]

    narrow, wide = day(0, 60), day(1, 400)
    loader = SimpleNamespace(tables=tables)
    Evaluator(_exp()).evaluate(_predictions(narrow), loader, tmp_path / "alone")
    Evaluator(_exp()).evaluate(_predictions(narrow + wide), loader, tmp_path / "beside")
    alone = pl.read_parquet(tmp_path / "alone" / PER_DATE_FILE)
    beside = pl.read_parquet(tmp_path / "beside" / PER_DATE_FILE).head(1)
    assert not np.isnan(alone["tail_ic"][0])
    for column in ("rank_ic", "tail_ic", "n"):
        assert_bitexact(beside[column].to_numpy(), alone[column].to_numpy(), column)


def test_empty_predictions_is_config_error(tmp_path):
    # No scored slot in any test block (every slot masked): a config problem, named with the folds when the loader
    # knows them, and nothing is written.
    preds, tables = _hand_case()
    empty = preds.clear()
    with pytest.raises(ConfigError, match="no predictions to evaluate"):
        Evaluator(_exp()).evaluate(empty, SimpleNamespace(tables=tables), tmp_path)
    folds = [SimpleNamespace(name="fold_01"), SimpleNamespace(name="fold_02")]
    loader = SimpleNamespace(tables=tables, folds=lambda: folds)
    with pytest.raises(ConfigError, match=r"no predictions to evaluate.*fold_01, fold_02"):
        Evaluator(_exp()).evaluate(empty, loader, tmp_path)
    assert not (tmp_path / METRICS_FILE).exists() and not (tmp_path / PER_DATE_FILE).exists()
