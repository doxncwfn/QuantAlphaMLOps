"""Weighted per-date 1 - Spearman rank IC, with the score ranks made differentiable by a sigmoid soft rank.

Verbatim port of v27 `models/losses.py` (soft_rank, compute_spearman_loss): the same ops in the same order, so the
loss and its gradient are bit-exact on CPU. The target ranks are hard (argsort) ranks from `metrics.masked_rank`.
"""
from __future__ import annotations

import torch
from torch import Tensor

from qam.model.losses.base import Loss
from qam.model.metrics import MIN_CROSS_SECTION, masked_corr, masked_rank


def soft_rank(p: Tensor, m: Tensor, tau: float) -> Tensor:
    """Smooth ranks per row [B, K]: sum over valid j of sigmoid((z_i - z_j) / tau), minus 0.5.

    z is p standardized over the valid entries, so tau is a temperature in standard deviations. Builds a
    [B, K, K] tensor.
    """
    mf = m.float()
    n = mf.sum(1, keepdim=True).clamp(min=2.0)
    mu = (p * mf).sum(1, keepdim=True) / n
    sd = torch.sqrt((((p - mu) * mf) ** 2).sum(1, keepdim=True) / (n - 1) + 1e-8)  # parity: eps
    z = (p - mu) / sd
    diff = (z.unsqueeze(2) - z.unsqueeze(1)) / tau
    return (torch.sigmoid(diff) * mf.unsqueeze(1)).sum(2) - 0.5


class SoftRankSpearman(Loss):
    name = "soft_rank_spearman"

    def __init__(self, tau: float):
        self.tau = tau

    def __call__(self, scores: Tensor, y: Tensor, valid: Tensor, weight: Tensor) -> Tensor:
        """sum_t w_t (1 - corr(soft_rank(scores_t), rank(y_t))) / sum_t w_t over dates with MIN_CROSS_SECTION names."""
        wt = weight * (valid.sum(1) >= MIN_CROSS_SECTION).float()
        if float(wt.sum()) <= 0:
            # v27 returns a finite 0 tied to the graph, so backward, clipping and AdamW's step (weight decay, step
            # count) still run on a batch with no qualifying date (notes-p2 T1).
            return scores.sum() * 0.0
        target_r = torch.where(valid, masked_rank(y, valid), torch.zeros_like(y))
        per_day = 1.0 - masked_corr(soft_rank(scores, valid, self.tau), target_r, valid)
        return (per_day * wt).sum() / wt.sum()
