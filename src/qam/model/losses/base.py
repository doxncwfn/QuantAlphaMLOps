"""Training losses. One file per loss; computed per date, then averaged."""
from __future__ import annotations

from abc import abstractmethod

from torch import Tensor

from qam.common.variant import Variant


class Loss(Variant):
    @abstractmethod
    def __call__(self, scores: Tensor, y: Tensor, valid: Tensor, weight: Tensor) -> Tensor:
        """Scalar loss from scores, targets and the valid mask [B, K], and per-date weights [B].

        Called on every training batch, so it must return a finite tensor attached to `scores` even when no date
        counts: the trainer still steps on it (notes-p2 T1).
        """
