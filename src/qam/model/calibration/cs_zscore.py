"""Per-date z-score of the scores over the feature mask, so seeds are averaged on one scale.

Verbatim port of v27 `training/trainer.py::cross_sectional_zscore`: population sd, n = max(names, 1), eps 1e-8,
and masked slots set to 0. The mask is the feature mask (every scored slot), not the label mask (notes-p2 T15).
"""
from __future__ import annotations

import torch
from torch import Tensor

from qam.model.calibration.base import Calibrator


class CsZscore(Calibrator):
    name = "cs_zscore"

    def __call__(self, scores: Tensor, mask: Tensor) -> Tensor:
        mf = mask.float()
        n = mf.sum(1, keepdim=True).clamp(min=1.0)
        mu = (scores * mf).sum(1, keepdim=True) / n
        sd = torch.sqrt((((scores - mu) * mf) ** 2).sum(1, keepdim=True) / n + 1e-8)  # parity: eps
        return (scores - mu) / sd * mf
