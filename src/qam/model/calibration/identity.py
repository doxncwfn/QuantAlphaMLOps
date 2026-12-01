"""No calibration: the raw scores are averaged across seeds as they are."""
from __future__ import annotations

from torch import Tensor

from qam.model.calibration.base import Calibrator


class Identity(Calibrator):
    name = "identity"

    def __call__(self, scores: Tensor, mask: Tensor) -> Tensor:
        return scores
