"""Synthetic warehouse with the schema of the real one and none of its data.

Tables are created from warehouse_schema.json, so column names and types always match the
snapshot of the real warehouse. The data is built to exercise what v27 is fragile about:
late listings, delistings before the end, short gaps inside a stock's life, dollar volume
that drifts so universe membership changes over time, and SIC codes that change mid-life or
tie on ``valid_to`` (v27 takes the latest row: a look-ahead, and an arbitrary pick on a tie).
About a third of the stocks trade every day of the calendar, so the non-NaN path of the
60-day rolling features is broadly covered. About 0.5% of those stocks' rows have volume 0
(no trade, but a price), which feeds v27's dollar-volume ranking and its volume features.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

SCHEMA = json.loads((Path(__file__).with_name("warehouse_schema.json")).read_text())
ZERO_VOLUME_SHARE = 0.005  # of each gap-free stock's rows
SIC_CODES = ("1311", "2000", "2834", "3571", "3674", "4813", "4911", "5311", "6022", "6311", "7372", "8011")


def _prices(rng: np.random.Generator, dates: pd.DatetimeIndex, n_stocks: int) -> pd.DataFrame:
    n_days = len(dates)
    first = np.zeros(n_stocks, dtype=int)
    last = np.full(n_stocks, n_days - 1)
    full = set(rng.choice(n_stocks, size=n_stocks // 3, replace=False).tolist())
    others = np.array(sorted(set(range(n_stocks)) - full))
    late = rng.choice(others, size=max(1, n_stocks // 6), replace=False)
    first[late] = rng.integers(1, n_days // 3, size=late.size)
    delisted = rng.choice(np.setdiff1d(others, late), size=3, replace=False)
    last[delisted] = rng.integers(n_days // 2, n_days - 20, size=3)

    frames = []
    for i in range(n_stocks):
        life = np.arange(first[i], last[i] + 1)
        keep = np.ones(life.size, dtype=bool)
        # Outside the full-life third, about 2% of cells sit in 1–3 day gaps, never on the first or last day.
        n_gaps = 0 if i in full else max(1, life.size // 100)
        for start in rng.choice(np.arange(1, life.size - 4), size=n_gaps, replace=False):
            keep[start : start + rng.integers(1, 4)] = False
        days = life[keep]
        log_ret = rng.normal(0.0003, 0.02, size=days.size)
        close = 50.0 * np.exp(np.cumsum(log_ret))
        ret = np.r_[np.nan, close[1:] / close[:-1] - 1.0]
        # Drifting liquidity level per stock so top-k by dollar volume changes.
        level = np.exp(rng.normal(14, 1) + np.cumsum(rng.normal(0, 0.02, size=days.size)))
        frames.append(
            pd.DataFrame(
                {
                    "security_id": 10001 + i,
                    "date": dates[days].date,
                    "open": close * (1 + rng.normal(0, 0.004, days.size)),
                    "high": close * (1 + np.abs(rng.normal(0, 0.01, days.size))),
                    "low": close * (1 - np.abs(rng.normal(0, 0.01, days.size))),
                    "close": close,
                    "volume": np.round(level * rng.lognormal(0, 0.3, days.size)),
                    "shrout": 1.0e5,
                    "is_bidask": False,
                    "cfacpr": 1.0,
                    "cfacshr": 1.0,
                    "ret": ret,
                    "ret_code": "",
                    "price_basis": "close",
                    "source": "synthetic",
                    "adj_close": close,
                    "ret_total": ret,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _market_factor(rng: np.random.Generator, dates: pd.DatetimeIndex) -> pd.DataFrame:
    n = len(dates)
    frame = {"date": dates.date}
    for col in ("mktrf", "smb", "hml", "rmw", "cma", "umd"):
        frame[col] = rng.normal(0.0, 0.01, n)
    frame["rf"] = 0.0001
    return pd.DataFrame(frame)


def _other_sector(sic: str) -> str:
    # 4911 is the only code in SIC_CODES that v27 maps to Utilities, so the switch always
    # crosses v27 sectors (tests/test_synth_warehouse.py checks it with v27's own mapping).
    return "1311" if sic == "4911" else "4911"


def _security_history(rng: np.random.Generator, prices: pd.DataFrame) -> pd.DataFrame:
    life = prices.groupby("security_id")["date"].agg(["min", "max"]).reset_index()
    n = len(life)
    changed = set(rng.choice(n, size=n // 4, replace=False).tolist())
    tied = int(rng.choice(sorted(set(range(n)) - changed)))
    rows = []
    for k, (sid, a, b) in enumerate(life[["security_id", "min", "max"]].itertuples(index=False)):
        sic, mid = SIC_CODES[k % len(SIC_CODES)], a + (b - a) // 2
        if k in changed:
            periods = [(a, mid, sic), (mid + dt.timedelta(days=1), b, _other_sector(sic))]
        elif k == tied:
            periods = [(a, b, sic), (mid, b, _other_sector(sic))]
        else:
            periods = [(a, b, sic)]
        for valid_from, valid_to, siccd in periods:
            rows.append(
                {
                    "security_id": sid,
                    "valid_from": valid_from,
                    "valid_to": valid_to,
                    "ticker": f"S{sid}",
                    "comnam": f"SYNTH {sid}",
                    "ncusip": f"{sid:08d}",
                    "shrcls": "A",
                    "shrcd": 11,
                    "exchcd": 1,
                    "siccd": siccd,
                    "naics": "",
                    "match_method": "synthetic",
                }
            )
    return pd.DataFrame(rows)


def _zero_volume(rng: np.random.Generator, prices: pd.DataFrame, n_days: int) -> None:
    # Only gap-free stocks, so a zero-volume day is never confused with a missing one.
    full = prices.groupby("security_id")["date"].transform("size") == n_days
    per_stock = max(1, round(ZERO_VOLUME_SHARE * n_days))
    for _, rows in prices[full].groupby("security_id").groups.items():
        prices.loc[rng.choice(rows, size=per_stock, replace=False), "volume"] = 0.0


# Opt-in cases for the "v27 fixed" notebook oracle (notes-p5 §8.3), each on one of the most liquid gap-free ids, so
# that the notebook keeps it as an active id: one id whose returns are scaled down to below the notebook's volatility
# floor, and the sector cases of its point-in-time SIC read (searchsorted(valid_from, side="right") - 1, parse
# int(float(siccd)), 11 when unparsable or before any row).
LOW_VOL_SCALE = 0.1  # daily log-return sd 0.002: fmax(vol_20, vol_60) below the notebook's VOL_FLOOR 0.005
SECTOR_CASES = (
    "no_history",  # every security_history row dropped
    "valid_from_tie",  # two rows on one mid-life valid_from with different sectors (DuckDB orders the tie)
    "valid_from_trading_day",  # a sector change on a trading day: the notebook applies it on that day
    "sic_12345",  # five digits: the notebook reads 12345 (Other_Services)
    "sic_2834A",  # not a number: Other_Services
    "sic_empty",
    "sic_null",
)
TIE_ROW, CHANGE_ROW = 600, 500  # calendar rows of the tie and of the trading-day change (inside START..TEST_END)


def _case_ids(prices: pd.DataFrame, n_days: int) -> dict[str, int]:
    """The low-vol id, then the sector-case ids: gap-free ids in decreasing mean dollar volume (ties by id)."""
    size = prices.groupby("security_id")["date"].size()
    full = size[size == n_days].index
    dv = (prices["close"] * prices["volume"]).groupby(prices["security_id"]).mean()
    order = sorted((int(s) for s in full), key=lambda s: (-dv[s], s))
    names = ("low_vol", *SECTOR_CASES)
    if len(order) < len(names):
        raise ValueError(f"{len(order)} gap-free ids: too few for the {len(names)} opt-in cases")
    return dict(zip(names, order))


def _scale_returns(prices: pd.DataFrame, sid: int, scale: float) -> None:
    # The same draws, scaled: no generator is touched, so every other id is unchanged.
    rows = prices["security_id"] == sid
    close = prices.loc[rows, "close"].to_numpy()
    log_ret = np.diff(np.log(close), prepend=np.log(50.0))
    new = 50.0 * np.exp(np.cumsum(scale * log_ret))
    for col in ("open", "high", "low", "close", "adj_close"):
        prices.loc[rows, col] = prices.loc[rows, col].to_numpy() * (new / close)
    ret = np.r_[np.nan, new[1:] / new[:-1] - 1.0]
    prices.loc[rows, "ret"] = ret
    prices.loc[rows, "ret_total"] = ret


def _sector_cases(history: pd.DataFrame, cases: dict[str, int], dates: pd.DatetimeIndex) -> pd.DataFrame:
    keep = ~history["security_id"].isin([cases[n] for n in SECTOR_CASES])
    template = history[keep].iloc[0]
    tie_day, change_day = dates[TIE_ROW].date(), dates[CHANGE_ROW].date()
    rows = []

    def add(name: str, valid_from, valid_to, siccd) -> None:
        sid = cases[name]
        rows.append({**template.to_dict(), "security_id": sid, "valid_from": valid_from, "valid_to": valid_to,
                     "ticker": f"S{sid}", "comnam": f"SYNTH {sid}", "ncusip": f"{sid:08d}", "siccd": siccd})

    a, b = dates[0].date(), dates[-1].date()
    add("valid_from_tie", a, tie_day - dt.timedelta(days=1), "2834")
    add("valid_from_tie", tie_day, b, "4911")
    add("valid_from_tie", tie_day, b, "6022")
    add("valid_from_trading_day", a, change_day - dt.timedelta(days=1), "3571")
    add("valid_from_trading_day", change_day, b, "1311")
    for name, siccd in (("sic_12345", "12345"), ("sic_2834A", "2834A"), ("sic_empty", ""), ("sic_null", None)):
        add(name, a, b, siccd)
    return pd.concat([history[keep], pd.DataFrame(rows)], ignore_index=True)


def _draw(n_stocks: int, start: str, n_days: int, seed: int, zero_volume: bool):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    prices = _prices(rng, dates, n_stocks)
    if zero_volume:
        # A generator of its own: every other value is the same with or without zero-volume days.
        _zero_volume(np.random.default_rng([seed, 1]), prices, n_days)
    return rng, dates, prices


def case_ids(
    *, n_stocks: int = 60, start: str = "2015-01-02", n_days: int = 1100, seed: int = 0, zero_volume: bool = True
) -> dict[str, int]:
    """The ids build_synth_warehouse(low_vol=True / sector_cases=True) uses for its opt-in cases, by case name."""
    _, _, prices = _draw(n_stocks, start, n_days, seed, zero_volume)
    return _case_ids(prices, n_days)


def build_synth_warehouse(
    path: Path,
    *,
    n_stocks: int = 60,
    start: str = "2015-01-02",
    n_days: int = 1100,
    seed: int = 0,
    zero_volume: bool = True,
    low_vol: bool = False,
    sector_cases: bool = False,
) -> Path:
    """`low_vol` and `sector_cases` add the notebook-oracle cases above; off, the warehouse is unchanged."""
    rng, dates, prices = _draw(n_stocks, start, n_days, seed, zero_volume)
    cases = _case_ids(prices, n_days) if (low_vol or sector_cases) else {}
    data = {
        "v_prices": prices,
        "market_factor": _market_factor(rng, dates),
        "security_history": _security_history(rng, prices),
    }
    if low_vol:
        _scale_returns(prices, cases["low_vol"], LOW_VOL_SCALE)
    if sector_cases:
        data["security_history"] = _sector_cases(data["security_history"], cases, dates)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE SCHEMA silver")
        for table, spec in SCHEMA["tables"].items():
            cols = spec["columns"]
            con.execute(f"CREATE TABLE silver.{table} ({', '.join(f'{c} {t}' for c, t in cols)})")
            con.register("src", data[table])
            names = ", ".join(c for c, _ in cols)
            con.execute(f"INSERT INTO silver.{table} SELECT {names} FROM src")
            con.unregister("src")
    return path
