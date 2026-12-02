"""Snapshot the column schema (never rows) of the warehouse tables v27 reads.

Run by hand, not by pytest:
    python tests/fixtures/capture_schema.py data/warehouse/russell1000.duckdb "md:stock_data (local copy)"

A table missing from the database falls back to the columns the v27 SQL selects, with
"verified": false, so the fixture can still be built until a complete copy is available.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import duckdb

OUT = Path(__file__).with_name("warehouse_schema.json")
TABLES = ("v_prices", "market_factor", "security_history")
# Columns v27 selects from silver.market_factor (data/bundle.py); types are a guess.
FALLBACK = {
    "market_factor": [["date", "DATE"]]
    + [[c, "DOUBLE"] for c in ("mktrf", "smb", "hml", "rmw", "cma", "umd", "rf")],
}


def capture(db: str, source: str) -> dict:
    con = duckdb.connect(db, read_only=True)
    snap: dict = {"source": source, "captured": dt.date.today().isoformat(), "tables": {}}
    for table in TABLES:
        cols = con.execute(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_schema = 'silver' AND table_name = ? ORDER BY ordinal_position",
            [table],
        ).fetchall()
        if cols:
            snap["tables"][table] = {"verified": True, "columns": [list(c) for c in cols]}
        else:
            snap["tables"][table] = {"verified": False, "columns": FALLBACK[table]}
    con.close()
    return snap


if __name__ == "__main__":
    snapshot = capture(sys.argv[1], sys.argv[2])
    OUT.write_text(json.dumps(snapshot, indent=2) + "\n")
    print({t: (v["verified"], len(v["columns"])) for t, v in snapshot["tables"].items()})
