from datetime import date

import duckdb
import numpy as np
import pytest

from qam.common.errors import ConfigError
from qam.common.types import Prices
from qam.data_processing.prices import load_prices, period_rows, select_columns
from tests.oracle.parity import assert_bitexact, qam_data_section

PRICE_FIELDS = ("open", "high", "low", "close", "volume", "adj_close", "ret_total")
WARMUP_DAYS = 550  # v27 hard-codes INTERVAL 550 DAY


def _period(config_id_overrides=None):
    p = qam_data_section(config_id_overrides or {})["period"]
    return date.fromisoformat(p["start"]), date.fromisoformat(p["end"])


def _load(warehouse):
    start, end = _period()
    return load_prices(warehouse, start, end, WARMUP_DAYS)


def test_prices_bitexact_vs_oracle(oracle_trace, synth_warehouse):
    trace = oracle_trace("default")
    prices = _load(synth_warehouse)
    assert_bitexact(prices.calendar, np.load(trace / "full_calendar.npy"), "calendar")
    assert_bitexact(prices.ids, np.load(trace / "all_ids.npy"), "ids")
    for f in PRICE_FIELDS:
        assert_bitexact(prices.fields[f], np.load(trace / f"prices_{f}.npy"), f)


def test_period_rows_vs_oracle(oracle_trace, synth_warehouse):
    trace = oracle_trace("default")
    prices = _load(synth_warehouse)
    start, end = _period()
    first, last = period_rows(prices.calendar, start, end)
    assert (first, last) == (int(np.load(trace / "first_idx.npy")), int(np.load(trace / "last_idx.npy")))


def test_period_rows_weekend_bounds():
    cal = np.array(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"], dtype="datetime64[D]")
    assert period_rows(cal, date(2020, 1, 4), date(2020, 1, 5)) == (2, 1)
    assert period_rows(cal, date(2020, 1, 3), date(2020, 1, 6)) == (1, 2)


def test_duplicate_rows_rejected(synth_warehouse, tmp_path):
    dup = tmp_path / "dup.duckdb"
    dup.write_bytes(synth_warehouse.read_bytes())
    with duckdb.connect(str(dup)) as con:
        # A row inside the loaded window (the warehouse may extend past test_end).
        start, _ = _period()
        con.execute(f"INSERT INTO silver.v_prices SELECT * FROM silver.v_prices WHERE date = DATE '{start}' LIMIT 1")
        assert con.execute(f"SELECT count(*) FROM silver.v_prices WHERE date = DATE '{start}'").fetchone()[0] > 0
    with pytest.raises(ConfigError, match="duplicate"):
        _load(dup)


def test_select_columns_keeps_order():
    # The logic lives in prices.py (hashed into the table keys), not on the Prices type (not hashed).
    assert not hasattr(Prices, "select")
    cal = np.array(["2020-01-02", "2020-01-03"], dtype="datetime64[D]")
    ids = np.array([1, 5, 9, 12], dtype=np.int64)
    fields = {f: np.arange(8, dtype=np.float32).reshape(2, 4) + i for i, f in enumerate(PRICE_FIELDS)}
    p = Prices(cal, ids, fields)
    sub = select_columns(p, np.array([9, 1]))
    assert sub.ids.tolist() == [9, 1]
    assert sub.calendar is cal or np.array_equal(sub.calendar, cal)
    for f in PRICE_FIELDS:
        assert np.array_equal(sub.fields[f], fields[f][:, [2, 0]])
        assert sub.fields[f].dtype == np.float32
    with pytest.raises(ConfigError):
        select_columns(p, np.array([2]))
