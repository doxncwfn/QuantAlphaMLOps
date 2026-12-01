"""Mean daily Rank IC plus lam times mean daily tail IC: v27's early-stopping score.

Port of v27 `training/trainer.py::evaluate_fold_metrics` on the pooled validation block. The daily metrics are
per row, so pooling gives the same per-day vectors as v27's per-batch loop (notes-p2 §6).
"""
from __future__ import annotations

import torch
from torch import Tensor

from qam.model.metrics import daily_rank_ic, daily_tail_ic, mean_or_sentinel
from qam.model.selection.base import Selector


class IcPlusTail(Selector):
    name = "ic_plus_tail"

    def __init__(self, tail_q: float, lam: float):
        self.tail_q = tail_q
        self.lam = lam

    @torch.no_grad()
    def __call__(self, scores: Tensor, y: Tensor, valid: Tensor) -> dict[str, float]:
        scores = scores.float()
        ic = mean_or_sentinel(daily_rank_ic(scores, y, valid))
        tail_ic = mean_or_sentinel(daily_tail_ic(scores, y, valid, q=self.tail_q))
        # With no qualifying day both terms are -1.0, so the score is -1 - lam (-1.5 at v27's lam 0.5).
        return {"score": ic + self.lam * tail_ic, "val_ic": ic, "val_tail_ic": tail_ic}
