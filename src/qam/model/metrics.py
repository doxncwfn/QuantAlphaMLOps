"""Cross-sectional rank helpers and per-date ranking metrics (Rank IC, tail IC, top/bottom hit).

Verbatim ports of v27 (`models/losses.py` masked_rank/masked_corr, `training/metrics.py`): the same ops in the same
order, so results are bit-exact on CPU. Everything is computed within a date (row) over the masked slots; days with
too few names are dropped, not pooled.
"""
from __future__ import annotations

import torch
from torch import Tensor

MIN_CROSS_SECTION = 20  # parity: v27's min_stocks default for the loss, the metrics and selection
TAIL_MIN_NAMES = 6  # parity: v27 hard-codes 6 tail names for a tail-IC day (about 50 valid names at q = 0.05)
NO_DAY = -1.0  # parity: v27's value for a metric with no qualifying day (notes-p2 T4)


def masked_rank(x: Tensor, m: Tensor) -> Tensor:
    """Integer ranks 0..n-1 of the valid entries per row (f32); masked entries get negative values.

    Ties are ordered by torch's unstable CPU argsort, as in v27, so the input layout must match for parity.
    """
    xf = x.float().masked_fill(~m, float("-inf"))
    rank = xf.argsort(dim=1).argsort(dim=1).float()
    return rank - (~m).sum(1, keepdim=True).float()


def masked_corr(a: Tensor, b: Tensor, m: Tensor) -> Tensor:
    """Per-row Pearson correlation over the boolean mask m."""
    mf = m.float()
    n = mf.sum(1, keepdim=True).clamp(min=1.0)
    a_c = (a - (a * mf).sum(1, keepdim=True) / n) * mf
    b_c = (b - (b * mf).sum(1, keepdim=True) / n) * mf
    return (a_c * b_c).sum(1) / (
        torch.sqrt((a_c * a_c).sum(1) + 1e-12) * torch.sqrt((b_c * b_c).sum(1) + 1e-12)  # parity: eps
    )


@torch.no_grad()
def daily_rank_ic(scores: Tensor, labels: Tensor, valid: Tensor, min_stocks: int = MIN_CROSS_SECTION) -> Tensor:
    """Spearman rank IC per date [days], for the dates with at least `min_stocks` valid names."""
    ic = masked_corr(masked_rank(scores, valid), masked_rank(labels, valid), valid)
    return ic[valid.sum(1) >= min_stocks]


@torch.no_grad()
def daily_tail_ic(
    scores: Tensor, labels: Tensor, valid: Tensor, q: float = 0.05, min_stocks: int = MIN_CROSS_SECTION
) -> Tensor:
    """Rank IC per date inside the top and bottom q of predicted scores [days].

    Keeps the dates with at least `min_stocks` valid names and `TAIL_MIN_NAMES` names in the tails
    (`tail_qualifying_days`).
    """
    tail_mask, ok = _tails(scores, valid, q, min_stocks)
    tic = masked_corr(masked_rank(scores, tail_mask), masked_rank(labels, tail_mask), tail_mask)
    return tic[ok]


@torch.no_grad()
def tail_qualifying_days(
    scores: Tensor, valid: Tensor, q: float = 0.05, min_stocks: int = MIN_CROSS_SECTION
) -> Tensor:
    """Bool [days]: the dates `daily_tail_ic` keeps, so its values can be put back on their dates."""
    return _tails(scores, valid, q, min_stocks)[1]


def _tails(scores: Tensor, valid: Tensor, q: float, min_stocks: int) -> tuple[Tensor, Tensor]:
    """(tail mask [days, K], qualifying days [days]) of daily_tail_ic, v27's ops in v27's order."""
    n = valid.sum(1, keepdim=True).float().clamp(min=1.0)
    pct = (masked_rank(scores, valid) + 0.5) / n
    tail_mask = valid & ((pct >= 1.0 - q) | (pct <= q))
    ok = (valid.sum(1) >= min_stocks) & (tail_mask.sum(1) >= TAIL_MIN_NAMES)
    return tail_mask, ok


@torch.no_grad()
def daily_top_bot_hit(
    scores: Tensor, labels: Tensor, valid: Tensor, q: float = 0.10, min_stocks: int = MIN_CROSS_SECTION
) -> tuple[Tensor, Tensor]:
    """Per-date share of the predicted top q that is in the true top q, and the same for the bottom: ([days], [days]).

    Keeps the dates with at least `min_stocks` valid names and non-empty predicted top and bottom tails.
    """
    n = valid.sum(1, keepdim=True).float().clamp(min=1.0)
    s_pct = (masked_rank(scores, valid) + 0.5) / n
    y_pct = (masked_rank(labels, valid) + 0.5) / n
    p_top, t_top = valid & (s_pct >= 1.0 - q), valid & (y_pct >= 1.0 - q)
    p_bot, t_bot = valid & (s_pct <= q), valid & (y_pct <= q)
    ok = (valid.sum(1) >= min_stocks) & (p_top.sum(1) > 0) & (p_bot.sum(1) > 0)
    top_hit = (p_top & t_top).sum(1).float() / p_top.sum(1).float().clamp(min=1.0)
    bot_hit = (p_bot & t_bot).sum(1).float() / p_bot.sum(1).float().clamp(min=1.0)
    return top_hit[ok], bot_hit[ok]


def mean_or_sentinel(days: Tensor) -> float:
    """f32 mean of the per-day values as a python float, or NO_DAY when no day qualifies (the selectors' rule)."""
    return float(days.mean()) if len(days) else NO_DAY
