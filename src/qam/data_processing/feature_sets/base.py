"""Stock feature sets. One file per set; a different window or formula is a new set."""
from __future__ import annotations

from abc import abstractmethod
from typing import ClassVar

from qam.common.types import PanelContext, Prices, RawFeatures
from qam.common.variant import Variant


class FeatureSet(Variant):
    WARMUP_CALENDAR_DAYS: ClassVar[int]  # calendar days of prices loaded before the period start
    NAMES: ClassVar[tuple[str, ...]]  # feature order of RawFeatures.values
    # Fewest panel rows (warmup included) `build` accepts: its longest look-back. Required on every variant;
    # the processor rejects a shorter panel with a ConfigError before any feature work.
    MIN_PANEL_ROWS: ClassVar[int]

    @abstractmethod
    def build(self, prices: Prices) -> RawFeatures:
        """Raw features [D, N, F] on the full panel; values at row t use data up to t only.

        `prices` is already restricted to the universe ids; cross-sectional terms average over exactly
        those columns, so the result depends on the column set.
        """

    def build_with_panel(self, prices: Prices, panel: PanelContext) -> RawFeatures:
        """`build` for a set that also reads the whole panel (every id and its point-in-time membership).

        The processor calls this one; a set that needs nothing beyond `prices` keeps this default.
        """
        return self.build(prices)
