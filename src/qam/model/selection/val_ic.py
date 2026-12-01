"""Mean daily Rank IC on the validation block, without the tail term."""
from __future__ import annotations

import torch
from torch import Tensor

from qam.model.metrics import daily_rank_ic, mean_or_sentinel
from qam.model.selection.base import Selector


class ValIc(Selector):
    name = "val_ic"

    @torch.no_grad()
    def __call__(self, scores: Tensor, y: Tensor, valid: Tensor) -> dict[str, float]:
        ic = mean_or_sentinel(daily_rank_ic(scores.float(), y, valid))
        return {"score": ic, "val_ic": ic}
