"""The shared price panel: one DuckDB read, scattered dense (dates x securities) with NaN fill.

The column selection lives here, not on the `Prices` type, because this file is hashed into both table keys
and `common/types.py` is not: what decides a table's bytes must be in a hashed file.
"""
from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import duckdb
import numpy as np

from qam.common.errors import ConfigError
from qam.common.types import Prices

log = logging.getLogger(__name__)

PRICE_FIELDS = ("open", "high", "low", "close", "volume", "adj_close", "ret_total")


def load_prices(warehouse: Path, start: date, end: date, warmup_calendar_days: int) -> Prices:
    """Read silver.v_prices from `start - warmup` to `end`, as v27 does."""
    # SQL copied from v27 (the ::FLOAT casts decide the float32 values); parity.
    with duckdb.connect(str(warehouse), read_only=True) as con:
        panel = con.sql(
            f"""
            SELECT security_id::BIGINT AS security_id, date::DATE AS date,
                   open::FLOAT AS open, high::FLOAT AS high, low::FLOAT AS low,
                   close::FLOAT AS close, volume::FLOAT AS volume,
                   adj_close::FLOAT AS adj_close, ret_total::FLOAT AS ret_total
            FROM silver.v_prices
            WHERE date BETWEEN DATE '{start}' - INTERVAL {int(warmup_calendar_days)} DAY AND DATE '{end}'
            ORDER BY date, security_id
            """
        ).pl()

    calendar = np.sort(panel["date"].unique().to_numpy()).astype("datetime64[D]")
    ids = np.sort(panel["security_id"].unique().to_numpy()).astype(np.int64)
    rows = np.searchsorted(calendar, panel["date"].to_numpy().astype("datetime64[D]"))
    cols = np.searchsorted(ids, panel["security_id"].to_numpy())

    # The scatter would silently keep the last of two rows for one cell.
    flat = rows.astype(np.int64) * len(ids) + cols
    if len(np.unique(flat)) != len(flat):
        raise ConfigError("duplicate (date, security_id) rows in silver.v_prices")

    fields: dict[str, np.ndarray] = {}
    for name in PRICE_FIELDS:
        arr = np.full((len(calendar), len(ids)), np.nan, dtype=np.float32)
        arr[rows, cols] = panel[name].fill_null(np.nan).to_numpy()
        fields[name] = arr
    log.info("loaded prices: %d dates x %d securities", len(calendar), len(ids))
    return Prices(calendar=calendar, ids=ids, fields=fields)


def period_rows(calendar: np.ndarray, start: date, end: date) -> tuple[int, int]:
    """(first row >= start, last row <= end) of the calendar."""
    first = int(np.searchsorted(calendar, np.datetime64(start, "D")))
    last = int(np.searchsorted(calendar, np.datetime64(end, "D"), side="right")) - 1
    return first, last


def select_columns(prices: Prices, ids: np.ndarray) -> Prices:
    """The columns of `ids` (a subset of prices.ids), in the order given; same calendar."""
    ids = np.asarray(ids, dtype=np.int64)
    cols = np.searchsorted(prices.ids, ids)
    found = cols < len(prices.ids)
    found[found] = prices.ids[cols[found]] == ids[found]
    if not found.all():
        raise ConfigError(f"ids not in the price panel: {ids[~found].tolist()[:5]}")
    return Prices(prices.calendar, ids, {k: v[:, cols] for k, v in prices.fields.items()})
