from datetime import date

import numpy as np
import pytest

from qam.common.errors import ConfigError
from qam.common.types import Prices
from qam.data_processing.prices import load_prices, period_rows
from qam.data_processing.universe import select
from tests.oracle.parity import TRACE_CONFIGS, assert_bitexact, qam_data_section, trace_overrides

WARMUP_DAYS = 550  # v27 hard-codes INTERVAL 550 DAY
CONFIGS = ("default", "padding", "wide")


@pytest.fixture(scope="module")
def built(request, oracle_trace):
    """built(config_id) -> (qam Universe, first_idx, oracle trace dir), one build per config."""
    cache = {}

    def get(config_id):
        if config_id not in cache:
            warehouse = request.getfixturevalue(TRACE_CONFIGS[config_id].warehouse)
            section = qam_data_section(trace_overrides(config_id))
            start, end = (date.fromisoformat(section["period"][k]) for k in ("start", "end"))
            prices = load_prices(warehouse, start, end, WARMUP_DAYS)
            first, last = period_rows(prices.calendar, start, end)
            cache[config_id] = (select(prices, first, last, **section["universe"]), first, oracle_trace(config_id))
        return cache[config_id]

    return get


def _oracle(trace, name):
    return np.load(trace / f"{name}.npy")


@pytest.mark.parametrize("config_id", CONFIGS)
def test_refresh_table_vs_oracle(built, config_id):
    u, _, trace = built(config_id)
    assert_bitexact(u.refresh_row, _oracle(trace, "u_refresh_row"), "refresh_row")
    assert_bitexact(u.until_row, _oracle(trace, "u_until_row"), "until_row")
    assert_bitexact(u.refresh_sid, _oracle(trace, "u_sid"), "refresh_sid")
    if config_id == "padding":
        assert (u.refresh_sid == -1).any()


@pytest.mark.parametrize("config_id", CONFIGS)
def test_active_ids_vs_oracle(built, config_id):
    u, _, trace = built(config_id)
    assert_bitexact(u.ids, _oracle(trace, "active_ids"), "ids")


@pytest.mark.parametrize("config_id", CONFIGS)
def test_slots_vs_oracle(built, config_id):
    u, first, trace = built(config_id)
    cut = int(_oracle(trace, "cut"))
    assert u.slots.shape[0] == len(_oracle(trace, "full_calendar"))
    assert (u.slots[:first] == -1).all()
    assert_bitexact(u.slots[cut:], _oracle(trace, "slots"), "slots")


@pytest.mark.parametrize("config_id", CONFIGS)
def test_membership_vs_oracle(built, config_id):
    u, first, trace = built(config_id)
    cut = int(_oracle(trace, "cut"))
    assert u.membership.shape == (u.slots.shape[0], len(u.ids))
    assert not u.membership[:first].any()
    assert_bitexact(u.membership[cut:], _oracle(trace, "mem"), "membership")


def test_short_warmup_rejected():
    d, n = 40, 3
    calendar = np.arange("2020-01-01", d, dtype="datetime64[D]")
    fields = {f: np.ones((d, n), dtype=np.float32) for f in ("open", "high", "low", "close", "volume", "adj_close", "ret_total")}
    prices = Prices(calendar, np.arange(n, dtype=np.int64), fields)
    kw = dict(top_k=2, buffer=0.0, refresh_days=5, dv_window=20, history_window=30, burn_in_rows=0)
    # v27 would read row first_idx - 30 < 0, wrapping to the end of the panel.
    with pytest.raises(ConfigError, match="history_window"):
        select(prices, 29, d - 1, **kw)
    select(prices, 30, d - 1, **kw)  # exactly enough rows
