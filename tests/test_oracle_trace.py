import json

import duckdb
import numpy as np
import pytest

from tests.fixtures.synth_warehouse import build_synth_warehouse
from tests.oracle.parity import TRACE_CONFIGS, assert_bitexact, qam_data_section, run_units, trace_overrides, v27_config
from tests.oracle.runner import run_oracle

PRICE_FIELDS = ("open", "high", "low", "close", "volume", "adj_close", "ret_total")
TRACE_ARRAYS = (
    "full_calendar", "all_ids", "first_idx", "last_idx", "cut",
    *(f"prices_{f}" for f in PRICE_FIELDS),
    "u_refresh_row", "u_until_row", "u_sid",
    "active_ids", "slots", "mem",
    "X_full", "r_mkt", "log_ret_raw", "Y_full", "prev_cl",
    "mkt_base", "mkt_merged", "mkt_mu", "mkt_sd",
    "Xn", "M", "Y_raw_1d", "Y_risk_1d", "Y_raw_5d", "Y_risk_5d", "sigma_prev", "bad_cs",
)  # fmt: skip
LOOKBACK = 60  # v27.yaml data.lookback; not overridden by v27_synth.yaml


@pytest.fixture(scope="module")
def dataset_stage(request, tmp_path_factory):
    """dataset_stage(config_id) -> out/dataset dir of the unchanged v27 `dataset` stage, one run per config."""
    cache = {}

    def get(config_id):
        if config_id not in cache:
            cache[config_id] = run_oracle(
                "dataset",
                warehouse=request.getfixturevalue(TRACE_CONFIGS[config_id].warehouse),
                workdir=tmp_path_factory.mktemp(f"oracle_ds_{config_id}"),
                overrides=trace_overrides(config_id),
            )
        return cache[config_id]

    return get


def _load(out, name):
    return np.load(out / f"{name}.npy", allow_pickle=False)


# The P1 parity tests read the trace; this proves its arrays are the `dataset` stage's for every config they use.
@pytest.mark.parametrize("config_id", ["default", "padding", "robust", "mkt15"])
def test_trace_has_every_array(oracle_trace, dataset_stage, config_id):
    trace = oracle_trace(config_id)
    dataset_dir = dataset_stage(config_id)
    top_k = int(json.loads((trace / "meta.json").read_text())["scalars"]["top_k"])
    ds_meta = json.loads((dataset_dir / "meta.json").read_text())
    features = ds_meta["lists"]["FEATURES"]
    assert len(features) == 34
    names = [*TRACE_ARRAYS, *(f"feat_{f}" for f in features)]
    missing = [n for n in names if not (trace / f"{n}.npy").is_file()]
    assert not missing, missing

    a = {n: _load(trace, n) for n in names}
    d_all, n_all = len(a["full_calendar"]), len(a["all_ids"])
    first, last, cut = int(a["first_idx"]), int(a["last_idx"]), int(a["cut"])
    assert cut == max(0, first - LOOKBACK)
    for f in PRICE_FIELDS:
        assert a[f"prices_{f}"].shape == (d_all, n_all) and a[f"prices_{f}"].dtype == np.float32
    n_act = len(a["active_ids"])
    assert a["X_full"].shape == (d_all, n_act, 34)
    for name in ("log_ret_raw", "Y_full", "prev_cl"):
        assert a[name].shape == (d_all, n_act), name
    assert a["r_mkt"].shape == (d_all,)

    # Universe in id space: one refresh every ttl rows from first_idx; the last one runs past last_idx.
    assert a["u_refresh_row"][0] == first
    assert np.array_equal(a["u_until_row"][:-1], a["u_refresh_row"][1:])
    assert a["u_until_row"][-1] == last + 1
    assert a["u_sid"].shape == (len(a["u_refresh_row"]), top_k)
    assert np.array_equal(np.unique(a["u_sid"][a["u_sid"] >= 0]), a["active_ids"])

    # Everything the dataset stage dumps from row `cut` on is the trace's full-calendar array cut.
    ds = {n: _load(dataset_dir, n) for n in ds_meta["arrays"]}
    assert_bitexact(a["full_calendar"][cut:], ds["calendar"], "calendar")
    assert_bitexact(a["X_full"][cut:], ds["X_dense"], "X_dense")
    assert_bitexact(a["Y_full"][cut:], ds["Y_dense"], "Y_dense")
    for name in ("active_ids", "slots", "bad_cs", "sigma_prev", "Y_raw_1d", "Y_risk_1d", "Y_raw_5d", "Y_risk_5d"):
        assert_bitexact(a[name], ds[name], name)
    assert_bitexact(a["Xn"], ds["Xn_g"], "Xn")
    assert_bitexact(a["M"], ds["M_g"], "M")
    D = len(ds["calendar"])
    assert a["mem"].shape == (D, n_act) and a["mem"].dtype == bool
    assert np.array_equal(a["mem"].sum(1), (a["slots"] >= 0).sum(1))
    assert a["mkt_base"].shape == (D, 7)
    m_dims = 7 * len(v27_config(trace_overrides(config_id))["data"]["mkt_windows"])
    assert a["M"].shape == (D, m_dims)
    for name in ("mkt_merged", "mkt_mu", "mkt_sd"):
        assert a[name].shape == (D, m_dims), name

    # feat_<name> are the columns of X_full (after inf→NaN), in FEATURES order.
    assert_bitexact(np.stack([a[f"feat_{f}"] for f in features], axis=-1), a["X_full"], "feat_* stack")


def test_trace_padding_has_pads(oracle_trace):
    trace = oracle_trace("padding")
    u_sid = _load(trace, "u_sid")
    assert u_sid.shape[1] == 60
    assert (u_sid == -1).any()


def test_trace_earlier_end_drops_active_ids(oracle_trace):
    # B3 needs a refresh that only the later end reaches: it adds ids, so active_ids (and with them
    # r_mkt and RankGauss rows) differ in the past.
    default = _load(oracle_trace("default"), "active_ids")
    earlier = _load(oracle_trace("earlier_end"), "active_ids")
    assert len(earlier) < len(default)
    assert set(earlier.tolist()) <= set(default.tolist())


def test_units_stage_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    D, N = 80, 6
    x = rng.normal(0, 0.02, (D, N)).astype(np.float32)
    y = rng.normal(0, 0.02, (D, N)).astype(np.float32)
    x[10:13, 1] = np.nan
    x[40, 2] = np.inf
    y[50, 3] = -np.inf
    X = rng.normal(size=(7, 12, 3)).astype(np.float32)
    X[0, :5, 0] = 0.0  # ties
    X[2, 3, 1] = np.nan
    mem = rng.random((7, 12)) < 0.7
    feats = np.array(["vol_20", "vol_60", "beta_60", "mom_60"])
    tX = np.abs(rng.normal(0.02, 0.01, (9, N, 4))).astype(np.float32)
    tY = rng.normal(0, 0.02, (9, N)).astype(np.float32)
    tY[4, 0] = np.nan

    out = run_units(
        {
            "holes": {"x": x, "y": y, "windows": np.array([5, 20, D])},
            "ties": {"X": X, "mem": mem},
            "gap": {"tX": tX, "tY": tY, "features": feats},
        },
        workdir=tmp_path,
    )
    h = out["holes"]
    assert h["cnt"].shape == (D + 1, N)
    for n in (5, 20, D):
        for k in ("mean", "std", "max", "min", "skew", "corr", "beta"):
            assert h[f"{k}_{n}"].shape == (D, N) and h[f"{k}_{n}"].dtype == np.float32, (k, n)
    assert np.isnan(h["mean_5"][10:17, 1]).all()  # every window touching the hole
    for mode in ("rankgauss", "robust"):
        assert out["ties"][mode].shape == X.shape and out["ties"][mode].dtype == np.float16
    for k in ("raw_1d", "risk_1d", "raw_5d", "risk_5d", "sigma_prev", "beta_prev", "mom60_prev"):
        assert out["gap"][k].shape == (9, N) and out["gap"][k].dtype == np.float32, k


def test_zero_volume_rows_exist(synth_warehouse, tmp_path):
    con = duckdb.connect(str(synth_warehouse), read_only=True)
    zero_ids, n_zero = con.sql(
        "SELECT list(DISTINCT security_id), count(*) FROM silver.v_prices WHERE volume = 0"
    ).fetchone()
    assert n_zero > 0
    n_dates = con.sql("SELECT count(DISTINCT date) FROM silver.v_prices").fetchone()[0]
    full = {
        sid for sid, c in con.sql("SELECT security_id, count(*) FROM silver.v_prices GROUP BY 1").fetchall() if c == n_dates
    }
    assert set(zero_ids) <= full
    assert 0.003 <= n_zero / (len(full) * n_dates) <= 0.008

    off = build_synth_warehouse(tmp_path / "off.duckdb", n_stocks=12, n_days=400, zero_volume=False)
    on = build_synth_warehouse(tmp_path / "on.duckdb", n_stocks=12, n_days=400)
    q = "SELECT * EXCLUDE (volume) FROM silver.v_prices ORDER BY security_id, date"
    with duckdb.connect(str(off), read_only=True) as a, duckdb.connect(str(on), read_only=True) as b:
        assert a.sql("SELECT count(*) FROM silver.v_prices WHERE volume = 0").fetchone()[0] == 0
        # Zeroing volume draws from its own generator: every other column is unchanged.
        assert a.sql(q).df().equals(b.sql(q).df())


def test_assert_bitexact_reports_first_difference():
    a = np.array([[1.0, np.nan], [3.0, 4.0]], dtype=np.float32)
    assert_bitexact(a, a.copy(), "same")
    b = a.copy()
    b[1, 0], b[1, 1] = 5.0, 6.0
    with pytest.raises(AssertionError, match=r"x: 2 cells differ; first at \(1, 0\)"):
        assert_bitexact(b, a, "x")
    with pytest.raises(AssertionError, match="dtype"):
        assert_bitexact(a.astype(np.float64), a, "x")
    with pytest.raises(AssertionError, match="shape"):
        assert_bitexact(a[:1], a, "x")


def test_qam_data_section_maps_v27_keys():
    base = qam_data_section({})
    assert base == {
        "period": {"start": "2016-07-01", "end": "2019-03-01"},
        "universe": {
            "top_k": 40, "buffer": 0.1, "refresh_days": 60, "dv_window": 20, "history_window": 30, "burn_in_rows": 0,
        },
        "features": {"name": "v27_f34", "params": {}},
        "market_state": {"name": "v27_mkt7", "params": {"windows": [1, 5, 20, 60]}},
        "normalizer": {"name": "rankgauss"},
    }
    over = qam_data_section(
        {"data": {"top_k": 60, "buffer_ratio": 0.25, "ttl_days": 20, "mkt_windows": [1, 5], "feature_norm": "robust",
                  "test_end": "2018-12-03"}}
    )  # fmt: skip
    assert over["universe"] == {
        "top_k": 60, "buffer": 0.25, "refresh_days": 20, "dv_window": 20, "history_window": 30, "burn_in_rows": 0,
    }
    assert over["market_state"]["params"]["windows"] == [1, 5]
    assert over["normalizer"] == {"name": "robust"}
    assert over["period"] == {"start": "2016-07-01", "end": "2018-12-03"}
