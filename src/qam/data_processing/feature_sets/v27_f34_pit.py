"""v27's 34 features with the point-in-time market return of the "v27 fixed" notebook (oracles/nb_v27_fixed_298035e,
NB:425-440, its "FIX 1"; notes-p5 §3.1, §3.3 items 3-4).

v27_f34 averages `r_mkt` over every universe id, future members included (B2), so its beta_60 and idio_vol_20 read
the future and change when the period end moves. Here `r_mkt` on row t averages the ids that hold a slot on row t
(burn-in refreshes included) among all panel ids; every other feature is v27_f34's, op for op.

Parity rules that look odd but are load-bearing:
- The reduction is `torch.nanmean` over the notebook's exact [D_all, N_all] layout: every panel id, NaN where not a
  member. Gathering the members, or one more all-NaN column, changes the low bits (notes-p5 §2).
- Rows before the first burn-in refresh have no member and give NaN, as in the notebook.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from qam.common.errors import ConfigError
from qam.common.types import PanelContext, Prices, RawFeatures
from qam.data_processing.feature_sets.v27_f34 import V27F34
from qam.data_processing.transforms import log_return


@torch.no_grad()
def pit_market_return(panel: PanelContext) -> Tensor:
    """Equal-weight log return of the point-in-time members of each panel row, [D] f32 (NB:433-440)."""
    lr = log_return(torch.from_numpy(panel.prices.fields["ret_total"]))
    members = torch.from_numpy(panel.membership)
    return torch.nanmean(torch.where(members, lr, float("nan")), dim=1)


class V27F34Pit(V27F34):
    name = "v27_f34_pit"
    WARMUP_CALENDAR_DAYS = 550  # parity: the notebook's INTERVAL 550 DAY, as v27's
    MIN_PANEL_ROWS = 252  # parity: mom_252_20, as v27_f34
    NAMES = V27F34.NAMES

    def build(self, prices: Prices) -> RawFeatures:
        raise ConfigError(
            f"feature set {self.name!r} needs the whole price panel and its membership: call build_with_panel"
        )

    def build_with_panel(self, prices: Prices, panel: PanelContext) -> RawFeatures:
        if not np.array_equal(panel.prices.calendar, prices.calendar):
            raise ValueError("the panel and the universe prices must share the calendar")
        r_mkt = pit_market_return(panel)
        raw = self._build(prices, r_mkt)
        return RawFeatures(names=raw.names, values=raw.values, r_mkt=r_mkt.numpy())
