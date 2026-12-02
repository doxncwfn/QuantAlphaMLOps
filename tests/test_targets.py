"""targets: Y (raw_1d), sigma_prev, raw_5d, risk_1d, risk_5d, bit-exact against v27 (notes §6, SF:247-248, TB:42-82).

v27 builds the targets on the cut arrays (rows [cut:]); qam builds them on the full panel. `raw_1d` and
`raw_5d` only look at their own row and later rows, so they match on rows [cut:]. `sigma_prev` is a shift-1,
so the oracle's row `cut` is NaN where qam has a value; `sigma_prev` and `risk_*` match on rows [cut+1:]
(row `cut` is never a decision row).
"""
import numpy as np
import pytest

from qam.common.types import Prices
from qam.data_processing.targets import TARGET_NAMES, VOL_FLOOR, _raw_5d, build_targets
from tests.oracle.parity import TRACE_CONFIGS, assert_bitexact
from tests.qam_chain import build_chain

FIELDS = ("open", "high", "low", "close", "volume", "adj_close", "ret_total")


@pytest.fixture(scope="module")
def built(request, oracle_trace):
    """built(config_id) -> (targets on the active ids, oracle trace dir, cut), one build per config."""
    cache = {}

    def get(config_id):
        if config_id not in cache:
            chain = build_chain(request.getfixturevalue(TRACE_CONFIGS[config_id].warehouse), config_id)
            trace = oracle_trace(config_id)
            cache[config_id] = (build_targets(chain.active), trace, int(np.load(trace / "cut.npy")))
        return cache[config_id]

    return get


def _oracle(trace, name):
    return np.load(trace / f"{name}.npy")


def test_constants():
    assert VOL_FLOOR == 0.005
    assert TARGET_NAMES == ("raw_1d", "risk_1d", "raw_5d", "risk_5d")


@pytest.mark.parametrize("config_id", ["default", "wide"])
def test_targets_vs_oracle(built, config_id):
    t, trace, cut = built(config_id)
    assert set(t) == {*TARGET_NAMES, "sigma_prev"}
    assert len(t["raw_1d"]) - cut == len(_oracle(trace, "Y_raw_1d"))
    for name in ("raw_1d", "raw_5d"):
        assert_bitexact(t[name][cut:], _oracle(trace, f"Y_{name}"), name)
    for name in ("risk_1d", "risk_5d"):
        assert_bitexact(t[name][cut + 1 :], _oracle(trace, f"Y_{name}")[1:], name)
    assert_bitexact(t["sigma_prev"][cut + 1 :], _oracle(trace, "sigma_prev")[1:], "sigma_prev")
    # The oracle's row `cut` has no previous row in its cut arrays; qam's does.
    assert np.isnan(_oracle(trace, "sigma_prev")[0]).all()


def test_y_vs_oracle(built):
    t, trace, _ = built("default")
    assert_bitexact(t["raw_1d"], _oracle(trace, "Y_full"), "Y_full")


def _prices(ret: np.ndarray, close: np.ndarray | None = None) -> Prices:
    """A hand-built panel: [D, N] f32 returns, prices compounded from them unless `close` is given."""
    ret = ret.astype(np.float32)
    d, n = ret.shape
    level = np.cumprod(1.0 + np.nan_to_num(ret), axis=0).astype(np.float32) * 100
    level[~np.isfinite(ret)] = np.nan
    close = level if close is None else close.astype(np.float32)
    fields = {f: close.copy() for f in FIELDS}
    fields["volume"] = np.where(np.isfinite(close), 1e6, np.nan).astype(np.float32)
    fields["ret_total"] = ret
    calendar = np.datetime64("2020-01-01") + np.arange(d)
    return Prices(calendar, np.arange(n, dtype=np.int64), fields)


def test_gap_rules():
    rng = np.random.default_rng(0)
    d, g = 70, 40  # rolling_stats (like v27) needs at least 60 panel rows
    ret = rng.normal(0.0, 0.01, size=(d, 2))
    ret[g, 0] = np.nan  # a 1-day hole in id 0: no row on g
    p = _prices(ret)
    t = build_targets(p)
    for name in (*TARGET_NAMES, "sigma_prev"):
        assert t[name].dtype == np.float32 and t[name].shape == (d, 2), name

    y, r5 = t["raw_1d"][:, 0], t["raw_5d"][:, 0]
    assert np.isnan(y[0])  # no previous close on the first panel row
    assert np.isnan(y[g]) and np.isnan(y[g + 1])  # no row, then no previous close
    assert np.isfinite(np.delete(y, [0, g, g + 1])).all()
    assert np.array_equal(y[1:g], p.fields["ret_total"][1:g, 0])

    nan_5d = {0, *range(g - 4, g + 2), *range(d - 4, d)}
    assert {int(i) for i in np.flatnonzero(np.isnan(r5))} == nan_5d
    # The column without a hole: only row 0 (no previous close) and the last 4 rows.
    assert {int(i) for i in np.flatnonzero(np.isnan(t["raw_5d"][:, 1]))} == {0, *range(d - 4, d)}
    # raw_5d is the f64 product of five days, left to right.
    one_p = 1.0 + t["raw_1d"][:, 1].astype(np.float64)
    expect = (one_p[5] * one_p[6] * one_p[7] * one_p[8] * one_p[9] - 1.0).astype(np.float32)
    assert t["raw_5d"][5, 1] == expect


def test_y_uses_previous_close_not_previous_return():
    """Y[t] needs a close on row t-1; a missing return on t-1 alone does not blank Y[t]."""
    ret = np.full((70, 1), 0.01)
    close = np.full((70, 1), 100.0)
    ret[3, 0] = np.nan
    close[5, 0] = np.nan
    t = build_targets(_prices(ret, close))
    assert np.isnan(t["raw_1d"][[0, 3, 6], 0]).all()
    assert np.isfinite(np.delete(t["raw_1d"][:, 0], [0, 3, 6])).all()


def test_raw_5d_short_panel_all_nan():
    """v27 fills raw_5d only when the panel has more than 5 rows (TB:63)."""
    for d in (5, 6):
        r5 = _raw_5d(np.full((d, 1), 0.01, dtype=np.float32))
        assert r5.dtype == np.float32 and r5.shape == (d, 1)
        assert np.isnan(r5).all() == (d == 5)


def test_sigma_floor():
    d = 80
    rng = np.random.default_rng(1)
    ret = np.empty((d, 2))
    ret[:, 0] = 0.001  # constant return: rolling std 0, floored
    ret[:, 1] = rng.normal(0.0, 0.03, size=d)  # well above the floor
    t = build_targets(_prices(ret))
    s = t["sigma_prev"]
    # vol_20 is first defined on row 19, so sigma_prev on row 20; before vol_60 exists, fmax takes vol_20.
    assert np.isnan(s[:20]).all()
    assert (s[20:, 0] == np.float32(VOL_FLOOR)).all()
    assert (s[20:, 1] > VOL_FLOOR).all()
    y = t["raw_1d"]
    assert t["risk_1d"][30, 1] == y[30, 1] / s[30, 1]
    assert np.isnan(t["risk_1d"][:20]).all() and np.isnan(t["risk_5d"][:20]).all()
