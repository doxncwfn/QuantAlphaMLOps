"""qam's data chain up to raw features, built for a trace config so its arrays line up with the oracle's."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from qam.common.types import Prices, RawFeatures, Universe
from qam.data_processing.feature_sets.v27_f34 import V27F34
from qam.data_processing.prices import load_prices, period_rows, select_columns
from qam.data_processing.universe import select
from tests.oracle.parity import qam_data_section, trace_overrides


@dataclass(frozen=True)
class Chain:
    prices: Prices  # every id in the warehouse, full panel
    first_idx: int
    last_idx: int
    universe: Universe
    active: Prices  # select_columns(prices, universe.ids)
    raw: RawFeatures  # V27F34 on the active ids, full panel


def build_chain(warehouse, config_id: str) -> Chain:
    """load_prices → period_rows → universe.select → select_columns → V27F34().build, on the config's params."""
    section = qam_data_section(trace_overrides(config_id))
    start, end = (date.fromisoformat(section["period"][k]) for k in ("start", "end"))
    prices = load_prices(warehouse, start, end, V27F34.WARMUP_CALENDAR_DAYS)
    first, last = period_rows(prices.calendar, start, end)
    universe = select(prices, first, last, **section["universe"])
    active = select_columns(prices, universe.ids)
    return Chain(prices, first, last, universe, active, V27F34().build(active))
