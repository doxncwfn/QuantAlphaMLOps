"""Universe selection: top-k by trailing dollar volume with a hysteresis buffer, refreshed every few rows.

An exact port of v27's selection (warehouse_loader.py:82-129, 150-162 and target_builder.py:101-105).
Every numeric choice below (f32 product, f64 cumsum from panel row 0, lexsort tie order) decides which
names are picked, so a cleaner rewrite is a parity bug.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from qam.common.errors import ConfigError
from qam.common.types import Prices, Universe

log = logging.getLogger(__name__)


def select(
    prices: Prices,
    first_idx: int,
    last_idx: int,
    *,
    top_k: int,
    buffer: float,
    refresh_days: int,
    dv_window: int,
    history_window: int,
    burn_in_rows: int,
    russell_pit: bool = False,
    in_russell_pit: np.ndarray | None = None,
) -> Universe:
    """Pick the universe on panel rows `first_idx..last_idx` (inclusive) of `prices`.

    At each refresh row i (every `refresh_days` rows from `first_idx`), a name is eligible when its
    close at i-1 is finite and it has at least `dv_window` finite closes in rows [i-history_window, i).
    Eligible names are ranked by the sum of close*volume over rows [i-dv_window, i) (missing days
    count 0), ties by security_id. Names already held stay while they rank within top_k + buffer;
    the rest of the top_k slots are filled by rank. Slots are in current rank order, pads last.

    `burn_in_rows` > 0 adds the "v27 fixed" notebook's burn-in (NB:395-396): refreshes every `refresh_days` rows
    from max(history_window + 1, first_idx - burn_in_rows) up to first_idx, whose holdings carry into the first
    main refresh through the buffer (notes-p5 D1). They are returned apart (`burn_refresh_row`, `burn_refresh_sid`);
    ids, slots and membership come from the main refreshes only. 0 is v27: no burn-in refresh.
    """
    if first_idx < history_window:
        # v27 would index row first_idx - history_window < 0 and wrap to the end of the panel (B12).
        raise ConfigError(
            f"price panel has {first_idx} rows before the period start; universe.history_window needs {history_window}"
        )

    close, volume = prices.fields["close"], prices.fields["volume"]
    all_ids = prices.ids
    d_all, n_all = close.shape
    has_mat = ~np.isnan(close)
    # The product is taken in float32 and only then widened (B8); parity.
    dv_mat = np.nan_to_num(close * volume, nan=0.0).astype(np.float64)
    has_cs = np.vstack([np.zeros((1, n_all), dtype=np.int32), has_mat.astype(np.int32).cumsum(axis=0)])
    # Cumsum from panel row 0: the f64 rounding of window sums depends on where the panel starts; parity.
    dv_cs = np.vstack([np.zeros((1, n_all), dtype=np.float64), dv_mat.cumsum(axis=0)])

    # The notebook's `+ 1` (NB:395); for burn_in_rows 0 the range is empty whatever the bound. parity
    burn = list(range(max(history_window + 1, first_idx - burn_in_rows), first_idx, refresh_days))
    if russell_pit:
        if in_russell_pit is None:
            raise ConfigError("universe.russell_pit requires in_russell_pit mask")
        start_yr = int(pd.Timestamp(prices.calendar[first_idx]).year)
        end_yr = int(pd.Timestamp(prices.calendar[last_idx]).year)
        era_starts = []
        for yr in range(start_yr, end_yr + 1):
            idx_jul = int(np.searchsorted(prices.calendar, np.datetime64(f"{yr}-07-01", "D")))
            if first_idx <= idx_jul <= last_idx:
                era_starts.append(idx_jul)
        if not era_starts or era_starts[0] > first_idx:
            era_starts.insert(0, first_idx)
        era_starts = sorted(set(era_starts))
        refreshes: list[int] = []
        for ei, e_lo in enumerate(era_starts):
            e_hi = era_starts[ei + 1] if ei + 1 < len(era_starts) else (last_idx + 1)
            refreshes.extend(range(e_lo, e_hi, refresh_days))
    else:
        refreshes = list(range(first_idx, last_idx + 1, refresh_days))
    buf_size = int(top_k * buffer)  # float truncation, as v27; parity
    all_sid = np.full((len(burn) + len(refreshes), top_k), -1, dtype=np.int64)
    # prev_set carries over every refresh, burn-in included: that is how burn-in names reach the period (D1).
    prev_set: set[int] = set()
    for j, idx in enumerate(burn + refreshes):
        elig = has_mat[idx - 1] & ((has_cs[idx] - has_cs[idx - history_window]) >= dv_window)
        if in_russell_pit is not None:
            elig = elig & in_russell_pit[idx]
        cand = all_ids[elig]
        score = dv_cs[idx, elig] - dv_cs[idx - dv_window, elig]
        order = np.lexsort((cand, -score))
        top = cand[order][: top_k + buf_size]
        kept = [s for s in top if s in prev_set]
        kept_s = set(kept)
        fill = [s for s in top if s not in kept_s][: top_k - len(kept)]
        chosen = kept_s | set(fill)
        # Rank order at this refresh, not the previous slot positions (B10).
        selected = [int(s) for s in top if s in chosen]
        all_sid[j, : len(selected)] = selected
        prev_set = set(selected)
    burn_refresh_sid, refresh_sid = all_sid[: len(burn)], all_sid[len(burn) :]

    refresh_row = np.asarray(refreshes, dtype=np.int64)
    # v27 stores the next refresh's date, or calendar[last_idx] + 1 day for the last one; as rows that is this.
    until_row = np.asarray(refreshes[1:] + [last_idx + 1], dtype=np.int64)[: len(refreshes)]
    ids = np.unique(refresh_sid[refresh_sid >= 0]).astype(np.int64)

    slots = np.full((d_all, top_k), -1, dtype=np.int32)
    for lo, hi, sids in zip(refresh_row, until_row, refresh_sid):
        real = sids >= 0
        slots[lo:hi, : int(real.sum())] = np.searchsorted(ids, sids[real])

    membership = np.zeros((d_all, len(ids)), dtype=bool)
    rr = np.repeat(np.arange(d_all), top_k)
    cc = slots.reshape(-1)
    ok = cc >= 0
    membership[rr[ok], cc[ok]] = True
    if in_russell_pit is not None:
        active_cols = np.searchsorted(all_ids, ids)
        membership &= in_russell_pit[:, active_cols]

    n_pad = int((refresh_sid < 0).sum(axis=1).max()) if len(refreshes) else 0
    log.info(
        "universe: %d refreshes (+%d burn-in), %d active ids, at most %d pads per refresh",
        len(refreshes), len(burn), len(ids), n_pad,
    )  # fmt: skip
    return Universe(
        ids=ids,
        slots=slots,
        refresh_row=refresh_row,
        until_row=until_row,
        refresh_sid=refresh_sid,
        membership=membership,
        burn_refresh_row=np.asarray(burn, dtype=np.int64),
        burn_refresh_sid=burn_refresh_sid,
    )


def panel_membership(
    universe: Universe,
    prices: Prices,
    in_russell_pit: np.ndarray | None = None,
) -> np.ndarray:
    """[D_all, N_all] bool over every panel id of `prices` (the panel `universe` was selected on): True where the
    id holds a slot of any refresh, burn-in included, on that row. The notebook's `mem_all` (NB:425-431).

    Each burn-in refresh lasts until the next refresh; the last one until the first main refresh.
    """
    burn = universe.burn_refresh_row
    if len(burn) and not len(universe.refresh_row):
        raise ValueError("universe has burn-in refreshes but no main refresh: the last burn-in period has no end")
    rows = np.concatenate([burn, universe.refresh_row])
    until = np.concatenate([rows[1 : len(burn) + 1], universe.until_row]) if len(burn) else universe.until_row
    sids = np.concatenate([universe.burn_refresh_sid, universe.refresh_sid])
    mem = np.zeros((len(prices.calendar), len(prices.ids)), dtype=bool)
    for lo, hi, sid in zip(rows, until, sids):
        real = sid[sid >= 0]
        cols = np.searchsorted(prices.ids, real)
        if not (cols < len(prices.ids)).all() or not (prices.ids[cols] == real).all():
            raise ValueError("panel_membership: a universe id is not a column of this price panel")
        mem[lo:hi, cols] = True
    if in_russell_pit is not None:
        mem &= in_russell_pit
    return mem
