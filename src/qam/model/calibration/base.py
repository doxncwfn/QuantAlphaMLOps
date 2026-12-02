"""Score calibration after prediction, applied per seed before averaging seeds."""
from __future__ import annotations

from abc import abstractmethod

from torch import Tensor

from qam.common.variant import Variant


class Calibrator(Variant):
    def fit(self, val_scores: Tensor, val_y: Tensor, mask: Tensor) -> None:
        """Optional: learn from the validation block. Default: nothing to learn."""

    @abstractmethod
    def __call__(self, scores: Tensor, mask: Tensor) -> Tensor:
        """Calibrated scores [B, K] from raw scores and mask [B, K]."""
