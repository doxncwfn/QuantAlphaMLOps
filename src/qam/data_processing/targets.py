"""Targets and lagged risk: a port of v27's Y (features/stock_features.py:247-248) and
`build_targets_and_lagged_risk` (targets/target_builder.py:42-82), notes-p1-v27-data-stage.md §6.

Bit-exact with v27 on CPU, so dtypes and op order are copied as they are. Everything runs on the full price
panel of the universe ids; v27 builds the same arrays on its cut panel, which only changes the first cut
row of `sigma_prev` and `risk_*` (never a decision row).

Parity rules that look odd but are load-bearing:
- Y[t] is the return realized on day t, kept only if the close on calendar row t-1 is not NaN; so a 1-day
  hole at row g blanks Y[g] and Y[g+1], and `raw_5d` on t in [g-4, g+1] (B7). Y is not inf-cleaned (B18).
- sigma uses `np.fmax` (NaN-ignoring: vol_20 alone before vol_60 exists), unlike P3's np.maximum (B13).
- vol_20/vol_60 are recomputed here from `log1p(clamp(ret_total, -0.9999))` with the same rolling primitive
  as the feature set, so they equal v27's X columns (which can hold no inf, so its inf→NaN is a no-op here).
- `raw_5d` is an f64 product taken left to right, and is all NaN when the panel has 5 rows or fewer (B16).

v27's `beta_prev` and `mom60_prev` are not produced: nothing downstream reads them.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from qam.common.types import Prices
from qam.data_processing.transforms import log_return, rolling_stats

VOL_FLOOR = 0.005  # parity: v27's vol_floor
TARGET_NAMES = ("raw_1d", "risk_1d", "raw_5d", "risk_5d")
_HORIZON_5D = 5  # parity: v27's 5-day compounding window
# Rows of future returns each target spans; the walk-forward purge is the longest horizon in use + 1 (notes-p2 M8).
TARGET_HORIZONS = {"raw_1d": 1, "risk_1d": 1, "raw_5d": _HORIZON_5D, "risk_5d": _HORIZON_5D}
_SIGMA_WINDOWS = (20, 60)  # parity: sigma = fmax(vol_20, vol_60)


@torch.no_grad()
def next_day_return(prices: Prices) -> np.ndarray:
    """Y [D, N] f32: ret_total[t] where close[t-1] (calendar row) is not NaN, else NaN (SF:151, 247-248)."""
    cl = torch.from_numpy(prices.fields["close"])
    rt = torch.from_numpy(prices.fields["ret_total"])
    nan_row = torch.full((1, cl.shape[1]), float("nan"), dtype=torch.float32)
    prev_cl = torch.cat([nan_row, cl[:-1]], dim=0)
    # v27 tests ~isnan, not isfinite: an inf previous close keeps Y.
    return torch.where(~torch.isnan(prev_cl), rt, float("nan")).numpy()


@torch.no_grad()
def _sigma_raw(prices: Prices) -> np.ndarray:
    _, vol, _ = rolling_stats(log_return(torch.from_numpy(prices.fields["ret_total"])), _SIGMA_WINDOWS)
    return np.fmax(vol[20].numpy(), vol[60].numpy())


def _raw_5d(y: np.ndarray) -> np.ndarray:
    """prod(1 + Y[t..t+4]) - 1 in f64, left to right, as f32; the last 4 rows NaN, all NaN if D <= 5 (TB:61-66)."""
    d, n = y.shape
    one_p = 1.0 + y.astype(np.float64)
    out = np.full((d, n), np.nan, dtype=np.float32)
    if d > _HORIZON_5D:
        out[:-4] = (one_p[:-4] * one_p[1:-3] * one_p[2:-2] * one_p[3:-1] * one_p[4:] - 1.0).astype(np.float32)
    return out


def build_targets(prices: Prices) -> dict[str, np.ndarray]:
    """raw_1d, risk_1d, raw_5d, risk_5d and sigma_prev, each [D, N] f32 on the panel of `prices`.

    `prices` holds the universe ids only. sigma_prev[t] uses volatility up to row t-1, floored at VOL_FLOOR.
    """
    y = next_day_return(prices)
    nan_row = np.full((1, y.shape[1]), np.nan, dtype=np.float32)

    sigma_prev = np.vstack([nan_row, _sigma_raw(prices)[:-1]])
    sigma_prev = np.where(np.isnan(sigma_prev), np.nan, np.maximum(sigma_prev, VOL_FLOOR)).astype(np.float32)

    raw_5d = _raw_5d(y)
    risk_1d = np.where(np.isfinite(y) & np.isfinite(sigma_prev), y / sigma_prev, np.nan).astype(np.float32)
    risk_5d = np.where(
        np.isfinite(raw_5d) & np.isfinite(sigma_prev),
        raw_5d / (sigma_prev * math.sqrt(_HORIZON_5D)),
        np.nan,
    ).astype(np.float32)
    return {"raw_1d": y, "risk_1d": risk_1d, "raw_5d": raw_5d, "risk_5d": risk_5d, "sigma_prev": sigma_prev}
