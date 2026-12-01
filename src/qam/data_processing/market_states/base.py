"""Market-state series for the gate. One file per set of series."""
from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from typing import ClassVar

import numpy as np

from qam.common.errors import ConfigError
from qam.common.types import RawFeatures
from qam.common.variant import Variant


class MarketState(Variant):
    REQUIRES: ClassVar[tuple[str, ...]]  # raw feature names `build` reads

    @abstractmethod
    def build(self, raw: RawFeatures, membership: np.ndarray) -> np.ndarray:
        """Market state [D_panel, M] float32 from raw features and membership [D_panel, N] bool.

        Row t uses data up to t - 1 only.
        """

    @abstractmethod
    def dims(self) -> int:
        """M, the number of market-state columns."""


def check_required_features(state: type[MarketState] | MarketState, feature_names: Sequence[str]) -> None:
    """Raise ConfigError if the feature set does not make every feature the market state reads.

    The processor calls it before any work, so a mismatched pair fails at load, not mid-build.
    """
    if missing := [n for n in state.REQUIRES if n not in feature_names]:
        raise ConfigError(f"market state {state.name!r} needs features {missing}, which the feature set does not make")
