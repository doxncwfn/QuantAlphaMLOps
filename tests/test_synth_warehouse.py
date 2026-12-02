import json
import os
import subprocess
import sys
from pathlib import Path

import duckdb

from tests.fixtures.synth_warehouse import build_synth_warehouse
from tests.oracle.runner import ORACLE_ROOT

SCHEMA = json.loads((Path(__file__).parent / "fixtures" / "warehouse_schema.json").read_text())


def _columns(con, table):
    return [
        list(r)
        for r in con.execute(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_schema = 'silver' AND table_name = ? ORDER BY ordinal_position",
            [table],
        ).fetchall()
    ]


def test_tables_and_columns(synth_warehouse):
    con = duckdb.connect(str(synth_warehouse), read_only=True)
    for table, spec in SCHEMA["tables"].items():
        assert _columns(con, table) == spec["columns"], table


def test_deterministic(tmp_path):
    a = build_synth_warehouse(tmp_path / "a.duckdb", seed=0)
    b = build_synth_warehouse(tmp_path / "b.duckdb", seed=0)
    c = build_synth_warehouse(tmp_path / "c.duckdb", seed=1)
    q = "SELECT * FROM silver.v_prices ORDER BY security_id, date"
    fa, fb, fc = (duckdb.connect(str(p), read_only=True).sql(q).df() for p in (a, b, c))
    assert fa.equals(fb)
    assert not fa.equals(fc)


def test_has_delistings_and_gaps(synth_warehouse):
    con = duckdb.connect(str(synth_warehouse), read_only=True)
    n_delisted = con.sql(
        "SELECT count(*) FROM (SELECT security_id, max(date) AS last FROM silver.v_prices GROUP BY 1) "
        "WHERE last < (SELECT max(date) FROM silver.v_prices)"
    ).fetchone()[0]
    assert n_delisted >= 3
    # A gap: a market date inside a stock's life on which that stock has no row.
    n_gaps = con.sql(
        """
        WITH cal AS (SELECT DISTINCT date FROM silver.v_prices),
             life AS (SELECT security_id, min(date) AS a, max(date) AS b FROM silver.v_prices GROUP BY 1),
             expected AS (SELECT l.security_id, c.date FROM life l JOIN cal c ON c.date BETWEEN l.a AND l.b)
        SELECT count(*) FROM expected e
        ANTI JOIN silver.v_prices p ON p.security_id = e.security_id AND p.date = e.date
        """
    ).fetchone()[0]
    assert n_gaps > 0


def test_long_enough_for_v27_warmup(synth_warehouse):
    con = duckdb.connect(str(synth_warehouse), read_only=True)
    n_dates = con.sql("SELECT count(DISTINCT date) FROM silver.v_prices").fetchone()[0]
    assert n_dates >= 252 + 60 + 2 * 120


# Pairs of rows of one id whose sector differs: a mid-life change (contiguous validity) or a tie
# on valid_to, which v27's ROW_NUMBER() OVER (ORDER BY valid_to DESC) breaks arbitrarily.
SIC_CHANGES = """
    SELECT a.security_id, a.siccd AS before, b.siccd AS after
    FROM silver.security_history a JOIN silver.security_history b
      ON a.security_id = b.security_id AND b.valid_from = a.valid_to + 1 AND a.siccd <> b.siccd
"""
SIC_TIES = """
    SELECT a.security_id, a.siccd AS before, b.siccd AS after
    FROM silver.security_history a JOIN silver.security_history b
      ON a.security_id = b.security_id AND a.valid_to = b.valid_to AND a.siccd < b.siccd
"""


def _n_ids(con):
    return con.sql("SELECT count(DISTINCT security_id) FROM silver.v_prices").fetchone()[0]


def test_creates_the_parent_folder(tmp_path):
    path = build_synth_warehouse(tmp_path / "a" / "b" / "synth.duckdb", n_stocks=12, n_days=400)
    assert path.is_file()


def test_about_a_quarter_of_ids_change_sic_mid_life(synth_warehouse):
    con = duckdb.connect(str(synth_warehouse), read_only=True)
    changed = {row[0] for row in con.sql(SIC_CHANGES).fetchall()}
    assert len(changed) >= _n_ids(con) // 4


def test_some_id_has_two_sics_tied_on_valid_to(synth_warehouse):
    con = duckdb.connect(str(synth_warehouse), read_only=True)
    assert con.sql(SIC_TIES).fetchall()


def test_sic_changes_and_ties_cross_v27_sectors(synth_warehouse, tmp_path):
    con = duckdb.connect(str(synth_warehouse), read_only=True)
    pairs = sorted({(b, a) for q in (SIC_CHANGES, SIC_TIES) for _, b, a in con.sql(q).fetchall()})
    assert pairs
    # v27's own mapping, in a subprocess: v27 reads its config at import time (see ORACLE.md).
    code = (
        "import json, sys; from v27.data.bundle import sic_to_sector12 as f; "
        "print(json.dumps([[f(b), f(a)] for b, a in json.loads(sys.argv[1])]))"
    )
    env = dict(os.environ, PYTHONPATH=str(ORACLE_ROOT), V27_CONFIG=str(ORACLE_ROOT / "config" / "v27.yaml"))
    proc = subprocess.run(
        [sys.executable, "-c", code, json.dumps(pairs)], env=env, cwd=tmp_path, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stderr
    sectors = json.loads(proc.stdout.strip().splitlines()[-1])
    assert all(before != after for before, after in sectors), sectors


def test_a_third_of_stocks_trade_every_day(synth_warehouse):
    con = duckdb.connect(str(synth_warehouse), read_only=True)
    n_full = con.sql(
        """
        WITH cal AS (SELECT count(DISTINCT date) AS n FROM silver.v_prices)
        SELECT count(*) FROM (SELECT security_id, count(*) AS c FROM silver.v_prices GROUP BY 1), cal
        WHERE c = cal.n
        """
    ).fetchone()[0]
    assert n_full >= _n_ids(con) // 3
