"""v27's market state: a port of `build_market_features` (v27 features/market_context.py:11-44).

Seven cross-sectional series over members only (numpy, f32), each smoothed by a lagged rolling mean per
window (pandas, f64), then z-scored against its own lagged expanding mean and std. Copied op for op:
numpy nanmean/nanstd and pandas rolling/expanding round differently from other implementations.

v27 builds it from the cut arrays; this runs on the full panel. Rows without members give all-NaN series,
which rolling/expanding skip, so the rows from v27's cut on are the same (notes-p1-v27-data-stage.md §9 M4).
"""
from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import ClassVar

import numpy as np
import pandas as pd

from qam.common.types import RawFeatures
from qam.data_processing.market_states.base import MarketState

_SERIES = ("mkt_ret", "disp", "breadth", "vol20", "vratio", "mom20", "hl")

# parity: v27's z-score constants (market_context.py:41-44).
_MIN_HISTORY = 60
_SD_EPS = 1e-8
_Z_CLIP = 5


class V27Mkt7(MarketState):
    name = "v27_mkt7"
    REQUIRES: ClassVar[tuple[str, ...]] = ("log_ret", "vol_20", "vol_ratio_20", "mom_20", "hl_range")

    def __init__(self, windows: Sequence[int]):
        self.windows = tuple(int(w) for w in windows)

    def dims(self) -> int:
        return len(_SERIES) * len(self.windows)

    @staticmethod
    def base_series(raw: RawFeatures, membership: np.ndarray) -> pd.DataFrame:
        """The 7 per-date series over members, [D_panel] f32 each (market_context.py:18-35)."""
        fi = {n: i for i, n in enumerate(raw.names)}

        def col(name: str) -> np.ndarray:
            return np.where(membership, raw.values[:, :, fi[name]], np.nan)

        lr = col("log_ret")
        # Dates without members are all-NaN rows: numpy warns "Mean of empty slice" and returns NaN, as wanted.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            series = {
                "mkt_ret": np.nanmean(lr, axis=1),
                "disp": np.nanstd(lr, axis=1),
                "breadth": np.nanmean(np.where(np.isnan(lr), np.nan, (lr > 0).astype(np.float32)), axis=1),
                "vol20": np.nanmean(col("vol_20"), axis=1),
                "vratio": np.nanmean(col("vol_ratio_20"), axis=1),
                "mom20": np.nanmean(col("mom_20"), axis=1),
                "hl": np.nanmean(col("hl_range"), axis=1),
            }
        return pd.DataFrame(series)

    def windowed(self, base: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """(merged, mu, sd): lagged rolling means, window-major, and their lagged expanding mean and std."""
        feats = [base.rolling(w, min_periods=w).mean().shift(1).add_suffix(f"_{w}") for w in self.windows]
        merged = pd.concat(feats, axis=1)
        mu = merged.expanding(min_periods=_MIN_HISTORY).mean().shift(1)
        sd = merged.expanding(min_periods=_MIN_HISTORY).std().shift(1)
        return merged, mu, sd

    def build(self, raw: RawFeatures, membership: np.ndarray) -> np.ndarray:
        merged, mu, sd = self.windowed(self.base_series(raw, membership))
        z = ((merged - mu) / (sd + _SD_EPS)).clip(-_Z_CLIP, _Z_CLIP).fillna(0.0)
        return z.values.astype(np.float32)
