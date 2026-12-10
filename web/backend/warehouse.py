"""Read-only DuckDB warehouse access for stock candles, security metadata, and market factors."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import threading
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from qam.common.settings import settings
from qam.portfolio.inputs import sic_to_sector12


def _clean_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return None if (np.isnan(f) or np.isinf(f)) else f


class WarehouseReader:
    """Thread-safe read-only query helper over russell1000.duckdb."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = (path or settings().warehouse).resolve()
        self._lock = threading.Lock()
        self._dir_cache: pd.DataFrame | None = None
        self._dir_map: dict[int, dict[str, Any]] | None = None
        self._ff6_cache: pd.DataFrame | None = None

    def _connect(self) -> duckdb.DuckDBPyConnection:
        if not self.path.exists():
            raise FileNotFoundError(f"Warehouse not found: {self.path}")
        return duckdb.connect(str(self.path), read_only=True)

    def get_security_directory(self) -> pd.DataFrame:
        """Cached directory of all securities keyed by security_id (CRSP PERMNO)."""
        if self._dir_cache is not None:
            return self._dir_cache
        with self._lock:
            if self._dir_cache is not None:
                return self._dir_cache
            with self._connect() as con:
                meta = con.sql(
                    """
                    WITH ranked AS (
                        SELECT
                            security_id::BIGINT AS security_id,
                            ticker,
                            comnam,
                            siccd,
                            valid_from,
                            valid_to,
                            ROW_NUMBER() OVER (
                                PARTITION BY security_id
                                ORDER BY (ticker IS NULL) ASC, valid_from DESC, valid_to DESC NULLS LAST
                            ) AS rn
                        FROM silver.security_history
                    ),
                    all_tickers AS (
                        SELECT
                            security_id::BIGINT AS security_id,
                            STRING_AGG(DISTINCT ticker, ', ' ORDER BY ticker) AS tickers_all
                        FROM silver.security_history
                        WHERE ticker IS NOT NULL AND ticker <> ''
                        GROUP BY security_id
                    ),
                    cov AS (
                        SELECT
                            security_id::BIGINT AS security_id,
                            MIN(date)::DATE AS min_date,
                            MAX(date)::DATE AS max_date,
                            COUNT(*)::BIGINT AS n_days,
                            AVG(CASE WHEN date >= DATE '2020-01-01' THEN ABS(close) * volume END) AS adv_recent
                        FROM silver.v_prices
                        GROUP BY security_id
                    )
                    SELECT
                        c.security_id,
                        COALESCE(r.ticker, CAST(c.security_id AS VARCHAR)) AS ticker,
                        COALESCE(r.comnam, '') AS comnam,
                        r.siccd,
                        COALESCE(t.tickers_all, COALESCE(r.ticker, '')) AS tickers_all,
                        c.min_date,
                        c.max_date,
                        c.n_days,
                        c.adv_recent
                    FROM cov c
                    LEFT JOIN ranked r ON c.security_id = r.security_id AND r.rn = 1
                    LEFT JOIN all_tickers t ON c.security_id = t.security_id
                    ORDER BY c.adv_recent DESC NULLS LAST, c.security_id ASC
                    """
                ).df()
            meta["sector"] = meta["siccd"].map(sic_to_sector12)
            meta["min_date"] = pd.to_datetime(meta["min_date"]).dt.strftime("%Y-%m-%d")
            meta["max_date"] = pd.to_datetime(meta["max_date"]).dt.strftime("%Y-%m-%d")
            self._dir_cache = meta
            self._dir_map = {
                int(row.security_id): {
                    "security_id": int(row.security_id),
                    "ticker": str(row.ticker),
                    "comnam": str(row.comnam),
                    "sector": str(row.sector),
                    "tickers_all": str(row.tickers_all),
                    "min_date": str(row.min_date),
                    "max_date": str(row.max_date),
                    "n_days": int(row.n_days),
                    "adv_recent": _clean_float(row.adv_recent),
                }
                for row in meta.itertuples(index=False)
            }
            return self._dir_cache

    def get_security_map(self) -> dict[int, dict[str, Any]]:
        if self._dir_map is None:
            self.get_security_directory()
        assert self._dir_map is not None
        return self._dir_map

    def search_securities(self, q: str = "", limit: int = 30) -> list[dict[str, Any]]:
        df = self.get_security_directory()
        q_clean = q.strip().upper()
        if not q_clean:
            sub = df.head(limit)
        else:
            t_up = df["ticker"].astype(str).str.upper()
            all_up = df["tickers_all"].astype(str).str.upper()
            name_up = df["comnam"].astype(str).str.upper()
            sid_str = df["security_id"].astype(str)

            exact = (t_up == q_clean) | (sid_str == q_clean)
            prefix = t_up.str.startswith(q_clean) | all_up.str.contains(rf"\b{q_clean}", regex=True)
            contains = name_up.str.contains(q_clean, regex=False) | sid_str.str.contains(q_clean, regex=False)
            mask = exact | prefix | contains
            sub = df.loc[mask].copy()
            sub["_rank"] = np.where(exact[mask], 0, np.where(prefix[mask], 1, 2))
            sub = sub.sort_values(["_rank", "adv_recent"], ascending=[True, False], na_position="last").head(limit)

        out: list[dict[str, Any]] = []
        for r in sub.itertuples(index=False):
            out.append(
                {
                    "security_id": int(r.security_id),
                    "ticker": str(r.ticker),
                    "comnam": str(r.comnam),
                    "sector": str(r.sector),
                    "tickers_all": str(r.tickers_all),
                    "min_date": str(r.min_date),
                    "max_date": str(r.max_date),
                    "n_days": int(r.n_days),
                }
            )
        return out

    def get_ticker_history(self, security_id: int) -> list[dict[str, Any]]:
        with self._connect() as con:
            df = con.execute(
                """
                SELECT valid_from::DATE AS valid_from, valid_to::DATE AS valid_to,
                       ticker, comnam, siccd
                FROM silver.security_history
                WHERE security_id = ?
                ORDER BY valid_from ASC
                """,
                [int(security_id)],
            ).df()
        rows: list[dict[str, Any]] = []
        for r in df.itertuples(index=False):
            rows.append(
                {
                    "valid_from": pd.Timestamp(r.valid_from).strftime("%Y-%m-%d") if pd.notna(r.valid_from) else None,
                    "valid_to": pd.Timestamp(r.valid_to).strftime("%Y-%m-%d") if pd.notna(r.valid_to) else None,
                    "ticker": str(r.ticker) if pd.notna(r.ticker) else None,
                    "comnam": str(r.comnam) if pd.notna(r.comnam) else None,
                    "sector": sic_to_sector12(r.siccd),
                }
            )
        return rows

    def get_stock_ohlcv(
        self,
        security_id: int,
        start: str | None = None,
        end: str | None = None,
        adjusted: bool = True,
    ) -> pd.DataFrame:
        """Query OHLCV for one security_id with continuous split-adjustment applied cleanly."""
        clauses = ["security_id = ?"]
        params: list[Any] = [int(security_id)]
        if start:
            clauses.append("date >= CAST(? AS DATE)")
            params.append(start)
        if end:
            clauses.append("date <= CAST(? AS DATE)")
            params.append(end)
        where_sql = " AND ".join(clauses)
        with self._connect() as con:
            df = con.execute(
                f"""
                SELECT date::DATE AS date,
                       open::DOUBLE AS open,
                       high::DOUBLE AS high,
                       low::DOUBLE AS low,
                       close::DOUBLE AS close,
                       adj_close::DOUBLE AS adj_close,
                       volume::DOUBLE AS volume,
                       ret_total::DOUBLE AS ret_total
                FROM silver.v_prices
                WHERE {where_sql}
                ORDER BY date ASC
                """,
                params,
            ).df()
        if df.empty:
            return df

        df["date"] = pd.to_datetime(df["date"])
        # CRSP negative prices indicate bid/ask midpoints; take abs for OHLC geometry.
        raw_c = df["close"].abs()
        raw_o = df["open"].abs().fillna(raw_c)
        raw_h = df["high"].abs().fillna(raw_c)
        raw_l = df["low"].abs().fillna(raw_c)
        adj_c = df["adj_close"].abs().fillna(raw_c)

        if adjusted:
            ratio = np.where((raw_c > 0) & np.isfinite(adj_c / raw_c), adj_c / raw_c, 1.0)
            o = raw_o * ratio
            h = raw_h * ratio
            l = raw_l * ratio
            c = adj_c
        else:
            o, h, l, c = raw_o, raw_h, raw_l, raw_c

        # Guard OHLC invariants against bid/ask quirks so candlesticks never invert.
        hi = np.fmax(h, np.fmax(o, c))
        lo = np.fmin(l, np.fmin(o, c))
        df["open"] = o
        df["high"] = hi
        df["low"] = lo
        df["close"] = c
        df["dollar_vol"] = raw_c * df["volume"].fillna(0.0)
        df["sma_5"] = df["close"].rolling(5, min_periods=5).mean()
        df["sma_20"] = df["close"].rolling(20, min_periods=20).mean()
        df["sma_60"] = df["close"].rolling(60, min_periods=60).mean()
        df["adv_20"] = df["dollar_vol"].rolling(20, min_periods=5).mean()
        return df

    def get_panel_ohlcv_window(
        self,
        security_ids: list[int],
        start: str,
        end: str,
    ) -> pd.DataFrame:
        """Vectorized batch OHLC fetch for the 3D Day Box (split-adjusted)."""
        if not security_ids:
            return pd.DataFrame()
        id_list = ",".join(str(int(x)) for x in sorted(set(security_ids)))
        with self._connect() as con:
            df = con.execute(
                f"""
                SELECT security_id::BIGINT AS security_id,
                       date::DATE AS date,
                       open::DOUBLE AS open,
                       high::DOUBLE AS high,
                       low::DOUBLE AS low,
                       close::DOUBLE AS close,
                       adj_close::DOUBLE AS adj_close,
                       volume::DOUBLE AS volume,
                       ret_total::DOUBLE AS ret_total
                FROM silver.v_prices
                WHERE security_id IN ({id_list})
                  AND date BETWEEN CAST(? AS DATE) AND CAST(? AS DATE)
                ORDER BY security_id ASC, date ASC
                """,
                [start, end],
            ).df()
        if df.empty:
            return df
        df["date"] = pd.to_datetime(df["date"])
        raw_c = df["close"].abs()
        raw_o = df["open"].abs().fillna(raw_c)
        raw_h = df["high"].abs().fillna(raw_c)
        raw_l = df["low"].abs().fillna(raw_c)
        adj_c = df["adj_close"].abs().fillna(raw_c)
        ratio = np.where((raw_c > 0) & np.isfinite(adj_c / raw_c), adj_c / raw_c, 1.0)
        o = raw_o * ratio
        h = raw_h * ratio
        l = raw_l * ratio
        c = adj_c
        df["open"] = o
        df["high"] = np.fmax(h, np.fmax(o, c))
        df["low"] = np.fmin(l, np.fmin(o, c))
        df["close"] = c
        return df

    def get_market_factors(self) -> pd.DataFrame:
        """Cached Fama-French 6 factors + risk-free rate from silver.market_factor."""
        if self._ff6_cache is not None:
            return self._ff6_cache
        with self._connect() as con:
            df = con.sql(
                """
                SELECT date::DATE AS date,
                       mktrf::DOUBLE AS mktrf,
                       smb::DOUBLE AS smb,
                       hml::DOUBLE AS hml,
                       rmw::DOUBLE AS rmw,
                       cma::DOUBLE AS cma,
                       umd::DOUBLE AS umd,
                       rf::DOUBLE AS rf
                FROM silver.market_factor
                ORDER BY date ASC
                """
            ).df()
        df["date"] = pd.to_datetime(df["date"])
        self._ff6_cache = df
        return df


@lru_cache(maxsize=1)
def get_warehouse() -> WarehouseReader:
    return WarehouseReader()
