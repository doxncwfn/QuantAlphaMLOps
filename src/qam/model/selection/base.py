"""Epoch selection criteria on the validation block. One file per criterion."""
from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping

from torch import Tensor

from qam.common.variant import Variant


class Selector(Variant):
    @abstractmethod
    def __call__(self, scores: Tensor, y: Tensor, valid: Tensor) -> Mapping[str, float]:
        """Validation metrics of one epoch from scores, eval targets and their valid mask [days, K].

        The trainer passes the whole validation block, pooled over its batches. The mapping always holds `"score"`:
        higher is better, and the trainer keeps the epoch with the strictly best score. The other entries go to the
        training history.
        """
