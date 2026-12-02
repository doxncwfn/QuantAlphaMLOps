"""v27_mkt7: the 7 x len(windows) market state, bit-exact against v27's build_market_features.

v27 builds it from the cut arrays (rows [cut:]); qam builds it on the full panel. Rows before the period
start have no members, so their 7 series are all NaN, which pandas rolling/expanding skip: the full-panel
result equals the oracle on rows [cut:] (notes §9 M4).
"""
import json

import numpy as np
import pytest

from qam.common.errors import ConfigError
from qam.common.types import RawFeatures
from qam.data_processing.feature_sets.v27_f34 import V27F34
from qam.data_processing.market_states.base import MarketState, check_required_features
from qam.data_processing.market_states.v27_mkt7 import V27Mkt7
from tests.oracle.parity import TRACE_CONFIGS, assert_bitexact, qam_data_section, trace_overrides
from tests.qam_chain import build_chain


@pytest.fixture(scope="module")
def chain(request):
    cache = {}

    def get(config_id):
        if config_id not in cache:
            cache[config_id] = build_chain(request.getfixturevalue(TRACE_CONFIGS[config_id].warehouse), config_id)
        return cache[config_id]

    return get


def _oracle(trace, name):
    return np.load(trace / f"{name}.npy")


def _lists(trace):
    return json.loads((trace / "meta.json").read_text())["lists"]


def _windows(config_id):
    return qam_data_section(trace_overrides(config_id))["market_state"]["params"]["windows"]


def _cut_rows(full, oracle, cut):
    """qam's full-panel rows that line up with the oracle's cut arrays."""
    assert len(full) - cut == len(oracle), f"panel {len(full)} - cut {cut} != oracle rows {len(oracle)}"
    return full[cut:]


def test_base_series_vs_oracle(chain, oracle_trace):
    c, trace = chain("default"), oracle_trace("default")
    base = V27Mkt7.base_series(c.raw, c.universe.membership)
    assert list(base.columns) == _lists(trace)["mkt_base_columns"]
    oracle = _oracle(trace, "mkt_base")
    assert_bitexact(_cut_rows(base.to_numpy(), oracle, int(_oracle(trace, "cut"))), oracle, "mkt_base")


@pytest.mark.parametrize("config_id", ["default", "mkt15"])
def test_market_state_vs_oracle(chain, oracle_trace, config_id):
    c, trace = chain(config_id), oracle_trace(config_id)
    cut = int(_oracle(trace, "cut"))
    state = V27Mkt7(tuple(_windows(config_id)))

    merged, mu, sd = state.windowed(V27Mkt7.base_series(c.raw, c.universe.membership))
    assert list(merged.columns) == _lists(trace)["mkt_merged_columns"]
    for name, qam in (("mkt_merged", merged), ("mkt_mu", mu), ("mkt_sd", sd)):
        oracle = _oracle(trace, name)
        assert_bitexact(_cut_rows(qam.to_numpy(), oracle, cut), oracle, f"{name}[{config_id}]")

    m = state.build(c.raw, c.universe.membership)
    assert m.dtype == np.float32 and m.shape == (len(c.prices.calendar), state.dims())
    oracle = _oracle(trace, "M")
    assert_bitexact(_cut_rows(m, oracle, cut), oracle, f"M[{config_id}]")
    # Rows before the cut are z = 0 (fillna), as are v27's first rows.
    assert not m[:cut].any()


def test_columns_are_window_major():
    state = V27Mkt7((1, 5))
    rng = np.random.default_rng(0)
    raw = RawFeatures(V27F34.NAMES, rng.normal(size=(80, 4, len(V27F34.NAMES))).astype(np.float32))
    merged, _, _ = state.windowed(V27Mkt7.base_series(raw, np.ones((80, 4), dtype=bool)))
    series = ("mkt_ret", "disp", "breadth", "vol20", "vratio", "mom20", "hl")
    assert list(merged.columns) == [f"{s}_{w}" for w in (1, 5) for s in series]


def test_dims():
    assert V27Mkt7((1, 5, 20, 60)).dims() == 28
    assert V27Mkt7((1, 5)).dims() == 14
    assert V27Mkt7.REQUIRES == ("log_ret", "vol_20", "vol_ratio_20", "mom_20", "hl_range")


def test_loads_from_yaml_params():
    state = MarketState.load("v27_mkt7", {"windows": (1, 5, 20, 60)})
    assert isinstance(state, V27Mkt7) and state.dims() == 28


def test_missing_required_feature_rejected():
    names = tuple(n for n in V27F34.NAMES if n != "vol_ratio_20")
    with pytest.raises(ConfigError, match="vol_ratio_20"):
        check_required_features(V27Mkt7, names)
    check_required_features(V27Mkt7, V27F34.NAMES)
    check_required_features(V27Mkt7((1,)), V27F34.NAMES)
