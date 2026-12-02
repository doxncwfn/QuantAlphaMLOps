"""v27_f34: the 34 stock features, bit-exact against v27's compute_34_stock_features (full calendar, active ids)."""
import json
from datetime import date

import numpy as np
import pytest
import torch

from qam.common.types import RawFeatures
from qam.data_processing.feature_sets.base import FeatureSet
from qam.data_processing.feature_sets.v27_f34 import V27F34, market_return
from qam.data_processing.transforms import log_return
from qam.data_processing.prices import load_prices, period_rows, select_columns
from qam.data_processing.universe import select
from tests.oracle.parity import TRACE_CONFIGS, assert_bitexact, qam_data_section, trace_overrides

NAMES = (
    "log_ret", "mom_5", "mom_10", "mom_20", "mom_60", "vol_5", "vol_20", "vol_60",
    "dist_sma_5", "dist_sma_10", "dist_sma_20", "dist_sma_60", "dist_high_20", "dist_low_20",
    "hl_range", "close_open", "gap", "rsi_14", "vol_ratio_20", "log_dollar_volume_20", "amihud_20",
    "corr_pv_20", "clv", "cmf_20", "mom_120_20", "mom_252_20", "sharpe_60", "vol_ratio_5_60",
    "beta_60", "idio_vol_20", "max_ret_20", "skew_20", "parkinson_vol_20", "overnight_vs_intraday_20",
)  # notes §4.1 order


@pytest.fixture(scope="module")
def built(request, oracle_trace):
    """built(config_id) -> (full Prices, active Prices, RawFeatures, oracle trace dir), one build per config."""
    cache = {}

    def get(config_id):
        if config_id not in cache:
            warehouse = request.getfixturevalue(TRACE_CONFIGS[config_id].warehouse)
            section = qam_data_section(trace_overrides(config_id))
            start, end = (date.fromisoformat(section["period"][k]) for k in ("start", "end"))
            prices = load_prices(warehouse, start, end, V27F34.WARMUP_CALENDAR_DAYS)
            first, last = period_rows(prices.calendar, start, end)
            universe = select(prices, first, last, **section["universe"])
            active = select_columns(prices, universe.ids)
            cache[config_id] = (prices, active, V27F34().build(active), oracle_trace(config_id))
        return cache[config_id]

    return get


def _oracle(trace, name):
    return np.load(trace / f"{name}.npy")


def test_names_and_warmup(built):
    _, active, raw, trace = built("default")
    assert V27F34.NAMES == NAMES
    assert list(NAMES) == json.loads((trace / "meta.json").read_text())["lists"]["FEATURES"]
    assert V27F34.WARMUP_CALENDAR_DAYS == 550  # v27 hard-codes INTERVAL 550 DAY
    assert isinstance(raw, RawFeatures) and raw.names == NAMES
    assert raw.values.dtype == np.float32
    assert raw.values.shape == (len(active.calendar), len(active.ids), len(NAMES))
    assert FeatureSet.load("v27_f34").NAMES == NAMES
    FeatureSet.check("v27_f34", {})


@pytest.mark.parametrize("i,name", list(enumerate(NAMES)), ids=NAMES)
def test_each_feature_vs_oracle(built, i, name):
    _, _, raw, trace = built("default")
    assert_bitexact(raw.values[:, :, i], _oracle(trace, f"feat_{name}"), name)


def test_r_mkt_vs_oracle(built):
    _, active, _, trace = built("default")
    lr = log_return(torch.from_numpy(active.fields["ret_total"]))
    assert_bitexact(lr.numpy(), _oracle(trace, "log_ret_raw"), "log_ret_raw")
    assert_bitexact(market_return(lr).numpy(), _oracle(trace, "r_mkt"), "r_mkt")


def test_wide_vs_oracle(built):
    _, _, raw, trace = built("wide")
    assert_bitexact(raw.values, _oracle(trace, "X_full"), "X_full")


def test_column_set_matters(built):
    """B2: r_mkt averages the columns passed in, so over all ids instead of the active ids exactly
    beta_60 and idio_vol_20 change; every other feature is computed column by column."""
    prices, active, raw, _ = built("default")
    assert len(prices.ids) > len(active.ids)
    cols = np.searchsorted(prices.ids, active.ids)
    over_all = V27F34().build(prices).values[:, cols]
    changed = {
        name
        for i, name in enumerate(NAMES)
        if not np.array_equal(over_all[:, :, i], raw.values[:, :, i], equal_nan=True)
    }
    assert changed == {"beta_60", "idio_vol_20"}


def test_later_end_changes_past_raw_r_mkt_features(built):
    """B3, raw half: a later end adds universe ids, and r_mkt averages every active column (B2), so on the
    shared past rows exactly beta_60 and idio_vol_20 change; qam matches the oracle at the earlier end too."""
    _, early, raw_e, trace_e = built("earlier_end")
    _, late, raw_l, _ = built("default")
    assert_bitexact(raw_e.values, _oracle(trace_e, "X_full"), "X_full[earlier_end]")

    rows = len(early.calendar)
    assert np.array_equal(late.calendar[:rows], early.calendar)  # same start: row r is the same date
    assert set(early.ids) < set(late.ids)
    past_l = raw_l.values[:rows, np.searchsorted(late.ids, early.ids)]
    changed = {
        name
        for i, name in enumerate(NAMES)
        if not np.array_equal(raw_e.values[:, :, i], past_l[:, :, i], equal_nan=True)
    }
    assert changed == {"beta_60", "idio_vol_20"}
