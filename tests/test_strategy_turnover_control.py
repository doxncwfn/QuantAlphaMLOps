"""TurnoverControl (Hiếu's turnover-control schemes; notes-p3 §8) against the test-side notebook reference that
Task 1 copied into the oracle driver (`_pf_hieu`, cell 0 of legacy/notebooks/noshuffle.ipynb). The notebook is not
an oracle of v27: its weight construction (the three schemes, the linear score decay and the turnover control) is
ported bit for bit, its PnL is replaced by the shared v27 simulator (plan Q13), so `run_portfolio` and the brain
stats are compared to the simulator's series within a stated tolerance. Plus the strategy's params, its role
handling and the look-ahead check (§9.4)."""
import dataclasses

import numpy as np
import pandas as pd
import pytest

from qam.common.errors import ConfigError
from qam.common.types import Costs, PortfolioInputs, Sleeve
from qam.model.metrics import MIN_CROSS_SECTION
from qam.portfolio import performance as pf
from qam.portfolio.inputs import load_inputs
from qam.portfolio.simulator import DRIFT_FLOOR, bind_costs, simulate
from qam.portfolio.strategies import turnover_control as tc
from qam.portfolio.strategies.base import KNOWN_ROLE_TARGETS, Strategy, check_roles
from qam.portfolio.strategies.turnover_control import TurnoverControl
from tests.oracle.parity import PORTFOLIO_ROLES, assert_bitexact, portfolio_unit_cases, run_units
from tests.test_portfolio_construction import _index, _kw
from tests.test_strategy_v27_suite import changed_names, past_changes, perturbed_inputs

# Hiếu's notebook values (NB lines 51, 64-70), the params a YAML would give.
HIEU = {
    "q": 0.10,
    "score_decay_window": 5,
    "position_ema": 0.45,
    "hump_bps": 1.5,
    "target_turnover": 0.30,
}
SCHEMES = ("rank", "norm11", "top10")
NB_SCHEME = {"rank": "rank", "norm11": "norm[-1,1]", "top10": "top10_LS"}  # qam name -> the notebook's SCHEMES key
WARMUP, PURGE = 252, 6  # v27.yaml's walk_forward values (accepted, unused by this strategy)
V27_COSTS = {"cost_bps": 2.0, "book_size": 2e7, "borrow_ann": 0.005, "impact_eta": 0.10}
# Hiếu's run_portfolio sums with pandas (w * r).sum(axis=1), the simulator with np.einsum: the same terms in another
# order, so the two agree to a few ulps, not bit for bit (measured: 3.5e-18 on gross ~1e-2). Exactness is impossible
# between two summation orders; this bound is 4 orders above the measured gap and far below any economic value.
SUM_ORDER_ATOL = 1e-14
STATS_RTOL = 1e-10  # the same few-ulp gap carried through the brain-stat ratios (Sharpe, Fitness, Margin)


def _strategy(roles=("raw_t1",), schemes=SCHEMES, **over) -> TurnoverControl:
    params = {"roles": list(roles), "schemes": list(schemes), **HIEU, **over}
    return Strategy.load("turnover_control", params, warmup=WARMUP, purge=PURGE)


def _params(case: dict) -> dict:
    return {k[len("pf_"):]: v for k, v in case.items() if k.startswith("pf_")}


def _synthetic_inputs(scores: dict[str, np.ndarray], r: np.ndarray, dates, ids=None) -> PortfolioInputs:
    """A PortfolioInputs on crafted panels (the simulator reads dates, sec_ids and ret1d only without impact/rf)."""
    T, N = r.shape
    dates = pd.DatetimeIndex(dates)
    ids = np.arange(10001, 10001 + N, dtype=np.int64) if ids is None else np.asarray(ids, dtype=np.int64)

    def frame(a: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(a, index=dates, columns=ids)

    empty = frame(np.full((T, N), np.nan))
    ff6 = pd.DataFrame(0.0, index=dates, columns=["mktrf", "smb", "hml", "rmw", "cma", "umd", "rf"])
    inp = PortfolioInputs(
        dates=dates,
        sec_ids=ids,
        folds=pd.Series("fold_01", index=dates),
        ret1d=frame(r),
        scores={role: frame(s) for role, s in scores.items()},
        sigma_prev=empty,
        beta_prev=empty,
        mom252=empty,
        adv20=empty,
        ret5d_fwd=empty,
        ew_mkt_1d=frame(r).mean(axis=1).fillna(0.0),
        factors_3f=pd.DataFrame(0.0, index=dates, columns=["MKT", "VOL", "MOM"]),
        ff6=ff6,
        sectors=np.array(["Other_Services"] * N, dtype=object),
        role_runs={},
    )
    return bind_costs(inp, Costs(**V27_COSTS))


# --- the notebook's schemes, decay and turnover control (`hieu_schemes`) ---


def scheme_edge_cases() -> dict[str, dict[str, np.ndarray]]:
    """On top of Task 1's `hieu_schemes` (rank, notebook defaults): each scheme, non-default controls, a window of 1,
    the controls disabled, and the rows that reach `_norm_day`'s one-leg and empty branches."""
    rng = np.random.default_rng(1010)
    T, N = 120, 30
    dates = np.arange("2019-01-01", "2019-12-31", dtype="datetime64[D]")
    dates = dates[np.is_busday(dates)][:T].astype("datetime64[ns]")
    sc = rng.normal(size=(T, N))
    sc[rng.random((T, N)) < 0.15] = np.nan
    sc[30] = np.nan  # no active name: an empty book, the next day starts from 0
    sc[31, 3:] = np.nan  # three names: thin legs
    sc[45, :] = np.abs(sc[45, :])  # one-signed scores: rank/norm11 still demean, the target has two legs
    sc[60, 10:] = np.nan  # ten names
    r = rng.normal(0.0, 0.02, (T, N))
    r = np.where(np.isnan(sc), 0.0, r)
    cases: dict[str, dict[str, np.ndarray]] = {}

    def add(name: str, **args) -> None:
        cases[name] = {
            "pf_fn": np.array("hieu_schemes"),
            "pf_sc": sc,
            "pf_r": r,
            "pf_dates": dates,
            **{f"pf_{k}": np.asarray(v) for k, v in args.items()},
        }

    add("hieu_norm11", scheme="norm[-1,1]")
    add("hieu_top10", scheme="top10_LS")
    add("hieu_rank_kw", scheme="rank", window=3, ema_alpha=0.2, hump_bps=4.0, target_tvr=0.15)
    add("hieu_top10_kw", scheme="top10_LS", window=8, ema_alpha=0.7, hump_bps=0.5, target_tvr=0.5)
    add("hieu_norm11_off", scheme="norm[-1,1]", window=1, ema_alpha=0.0, hump_bps=0.0, target_tvr=0.0)
    return cases


SCHEME_CASES = {
    "hieu_schemes": portfolio_unit_cases()["hieu_schemes"],
    **scheme_edge_cases(),
}


@pytest.fixture(scope="module")
def scheme_units(tmp_path_factory):
    return run_units(SCHEME_CASES, workdir=tmp_path_factory.mktemp("turnover_control_schemes"))


def _pivot_frame(p: dict, key: str) -> pd.DataFrame:
    """The driver's `hieu_schemes` frames: C-ordered, as the notebook's DataFrame.pivot gives them (the layout of r
    decides the last bits of the turnover control's np.dot)."""
    arr = np.ascontiguousarray(p[key])
    return pd.DataFrame(arr, index=_index(p, arr.shape[0]), columns=p.get("ids"), copy=False)


def _qam_schemes(p: dict) -> dict[str, pd.DataFrame]:
    """The driver's `hieu_schemes` steps, with qam's functions on the same frames."""
    sc, r = _pivot_frame(p, "sc"), _pivot_frame(p, "r")
    kw = _kw(p, "ema_alpha", "hump_bps", "target_tvr")
    window = int(p["window"]) if "window" in p else HIEU["score_decay_window"]
    nb_to_qam = {v: k for k, v in NB_SCHEME.items()}
    scheme = nb_to_qam[str(p["scheme"])] if "scheme" in p else "rank"
    decayed = tc.decay_linear(sc, window)
    out = {"decayed": decayed}
    for key, name in (("w_rank", "rank"), ("w_norm11", "norm11"), ("w_top10", "top10")):
        out[key] = tc.scheme_weights(name, sc, q=HIEU["q"])
    out["w_decay"] = tc.turnover_control(
        tc.scheme_weights(scheme, decayed, q=HIEU["q"]),
        r,
        sc.notna(),
        position_ema=kw.get("ema_alpha", HIEU["position_ema"]),
        hump_bps=kw.get("hump_bps", HIEU["hump_bps"]),
        target_turnover=kw.get("target_tvr", HIEU["target_turnover"]),
    )
    return out


def test_schemes_match_notebook_units(scheme_units):
    """rank / norm11 / top10 on raw scores, the linear decay and the turnover control on the decayed scheme, bit for
    bit against the notebook's own code, on Task 1's case and the edge cases above."""
    for name, case in SCHEME_CASES.items():
        ours = _qam_schemes(_params(case))
        assert set(ours) == set(scheme_units[name]), name
        for key, frame in ours.items():
            assert_bitexact(frame.to_numpy(dtype=np.float64), scheme_units[name][key], f"{name}.{key}")
    # Not vacuous: the controls bind (turnover capped near the target, the hump keeps cells), and the empty row.
    p = _params(SCHEME_CASES["hieu_rank_kw"])
    w = scheme_units["hieu_rank_kw"]["w_decay"]
    raw = scheme_units["hieu_rank_kw"]["w_rank"]
    one_way = 0.5 * np.abs(np.diff(w, axis=0)).sum(axis=1)
    assert np.median(one_way) < 0.5 * np.median(0.5 * np.abs(np.diff(raw, axis=0)).sum(axis=1))
    assert float(p["target_tvr"]) == 0.15
    off = scheme_units["hieu_norm11_off"]
    assert_bitexact(off["decayed"], SCHEME_CASES["hieu_norm11_off"]["pf_sc"], "window 1 returns the scores")
    for case in ("hieu_norm11", "hieu_top10", "hieu_rank_kw"):
        assert not np.any(scheme_units[case]["w_decay"][30]), case  # no active name: an empty book


@pytest.fixture(scope="module")
def wide(qam_role_runs):
    """portfolio_wide's PortfolioInputs (all three roles) with v27's costs bound, and TurnoverControl on them."""
    rr = qam_role_runs("portfolio_wide")
    strategy = _strategy(roles=PORTFOLIO_ROLES)
    with pytest.MonkeyPatch.context() as mp:
        rr.env(mp)
        inp = load_inputs(
            {role: rr.experiments[role] for role in strategy.ROLES},
            strategy.BASE_ROLE,
            strategy.ROLES,
            role_targets=strategy.ROLE_TARGETS,
        )
    inp = bind_costs(inp, Costs(**V27_COSTS))
    return inp, strategy, strategy.build(inp)


@pytest.fixture(scope="module")
def wide_units(wide, tmp_path_factory):
    """The notebook's main loop (`hieu_schemes`, notebook defaults) on each role's real panel, one case per scheme;
    the returns are the notebook's `label.where(score).fillna(0)` from the panel."""
    inp, _, _ = wide
    cases = {}
    for role in PORTFOLIO_ROLES:
        sc = inp.scores[role]
        r = inp.ret1d.where(sc.notna()).fillna(0.0)
        for scheme in SCHEMES:
            cases[f"wide_{role}_{scheme}"] = {
                "pf_fn": np.array("hieu_schemes"),
                "pf_sc": sc.to_numpy(dtype=np.float64),
                "pf_r": r.to_numpy(dtype=np.float64),
                "pf_dates": inp.dates.to_numpy(dtype="datetime64[ns]"),
                "pf_ids": inp.sec_ids,
                "pf_scheme": np.array(NB_SCHEME[scheme]),
            }
    return run_units(cases, workdir=tmp_path_factory.mktemp("turnover_control_wide"))


def test_sleeves_match_notebook_on_the_wide_panel(wide, wide_units):
    """Every sleeve of the strategy on portfolio_wide equals the notebook's RAW / DECAY weights for that role and
    scheme bit for bit (portfolio_wide's roles all score >= 20 names on every base date, so no row is masked)."""
    inp, _, res = wide
    assert list(res.sleeves) == [
        f"{role}__{scheme}_{kind}" for role in PORTFOLIO_ROLES for scheme in SCHEMES for kind in ("RAW", "DECAY")
    ]
    for role in PORTFOLIO_ROLES:
        assert (inp.scores[role].notna().sum(axis=1) >= MIN_CROSS_SECTION).all(), role
        for scheme in SCHEMES:
            out = wide_units[f"wide_{role}_{scheme}"]
            raw, dec = res.sleeves[f"{role}__{scheme}_RAW"], res.sleeves[f"{role}__{scheme}_DECAY"]
            assert_bitexact(raw.W.to_numpy(dtype=np.float64), out[f"w_{scheme}"], f"{role} {scheme} RAW")
            assert_bitexact(dec.W.to_numpy(dtype=np.float64), out["w_decay"], f"{role} {scheme} DECAY")
            for sleeve in (raw, dec):
                assert sleeve.W.index.equals(inp.dates) and sleeve.W.columns.equals(pd.Index(inp.sec_ids))
                assert sleeve.W.dtypes.eq(np.float64).all() and sleeve.schedule is None
            assert (raw.group, dec.group) == (tc.RAW_GROUP, tc.DECAY_GROUP)
    # The controls cut turnover: each DECAY sleeve trades less than its RAW sleeve.
    for role in PORTFOLIO_ROLES:
        for scheme in SCHEMES:
            stats = res.extras["brain_stats"]
            assert (
                stats.loc[f"{role}__{scheme}_DECAY", "Turnover(%)"]
                < stats.loc[f"{role}__{scheme}_RAW", "Turnover(%)"]
            )


# --- Hiếu's run_portfolio vs the shared simulator, and brain_stats on the simulator's series ---


CRASH = 25  # the row of the crash case whose long leg loses 100%


def portfolio_edge_cases() -> dict[str, dict[str, np.ndarray]]:
    """A book whose long leg loses 100% on row CRASH (1 + gross = 0 <= 1e-6): the notebook's unfloored drift
    divides by zero on the next row, where the simulator floors at 1e-6."""
    rng = np.random.default_rng(2020)
    T, N = 60, 20
    dates = np.arange("2018-11-01", "2019-03-01", dtype="datetime64[D]")
    dates = dates[np.is_busday(dates)][:T].astype("datetime64[ns]")
    raw = rng.normal(size=(T, N))
    pos, neg = np.maximum(raw, 0.0), np.maximum(-raw, 0.0)
    w = pos / pos.sum(1, keepdims=True) - neg / neg.sum(1, keepdims=True)
    r = rng.normal(0.0, 0.015, (T, N))
    r[CRASH] = np.where(w[CRASH] > 0, -1.0, 0.0)
    return {"hieu_crash": {"pf_fn": np.array("hieu_portfolio"), "pf_w": w, "pf_r": r, "pf_cost_bps": np.asarray(2.0),
                           "pf_dates": dates}}  # fmt: skip


PORTFOLIO_CASES = {
    "hieu_portfolio": portfolio_unit_cases()["hieu_portfolio"],
    **portfolio_edge_cases(),
}


@pytest.fixture(scope="module")
def portfolio_units(tmp_path_factory):
    return run_units(PORTFOLIO_CASES, workdir=tmp_path_factory.mktemp("turnover_control_portfolio"))


def _simulated(p: dict) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """The case's book through the shared simulator (no impact, no rf: Hiếu's costs are linear only)."""
    dates = _index(p, len(p["w"]))
    inp = _synthetic_inputs({}, p["r"], dates)
    W = pd.DataFrame(p["w"], index=inp.dates, columns=inp.sec_ids)
    return W, simulate(W, inp, **{**V27_COSTS, "cost_bps": float(p["cost_bps"])}, impact=False, use_rf=False)


def test_run_portfolio_equals_simulator_where_defined(portfolio_units):
    """Hiếu's run_portfolio(w, r, cost) and the simulator give the same gross, traded and linear net on every row
    whose drift is defined (row 0, or 1 + gross[t-1] > 1e-6; finite returns), up to the summation order. After a
    1 + gross <= 1e-6 day the notebook divides by ~0, the simulator's 1e-6 floor keeps the next row finite."""
    for name, case in PORTFOLIO_CASES.items():
        p = _params(case)
        _, bt = _simulated(p)
        out = portfolio_units[name]
        gross = bt["gross"].to_numpy()
        np.testing.assert_allclose(gross, out["gross"], rtol=0, atol=SUM_ORDER_ATOL, err_msg=f"{name} gross")
        defined = np.r_[True, 1.0 + gross[:-1] > DRIFT_FLOOR]
        for key in ("traded", "net"):
            ours, nb = bt[key].to_numpy()[defined], out[key][defined]
            np.testing.assert_allclose(ours, nb, rtol=0, atol=SUM_ORDER_ATOL, err_msg=f"{name} {key}")
        if name == "hieu_crash":
            assert defined.sum() == len(defined) - 1 and not defined[CRASH + 1]
            # 1 + gross is 0 up to rounding: the notebook's drift is inf/NaN or ~1e16-scaled, the simulator's ~1e6.
            ours, nb = bt["traded"].iloc[CRASH + 1], out["traded"][CRASH + 1]
            assert np.isfinite(ours) and (not np.isfinite(nb) or abs(nb - ours) > 1.0), (ours, nb)
        else:
            assert defined.all()


def test_brain_stats_hieu_units(portfolio_units):
    """brain_stats_hieu on the simulator's gross PnL and traded series (how TurnoverControl calls it) agrees with
    the notebook's brain_stats on the same book within the summation-order gap: whole-period stats incl.
    NetSharpe@2bps, and the per-year table (index, columns)."""
    p = _params(PORTFOLIO_CASES["hieu_portfolio"])
    out = portfolio_units["hieu_portfolio"]
    W, bt = _simulated(p)
    agg, yearly = pf.brain_stats_hieu(W, bt["gross"], bt["traded"])
    assert {f"agg.{k}" for k in agg} == {k for k in out if k.startswith("agg.")}
    for key, value in agg.items():
        np.testing.assert_allclose(value, out[f"agg.{key}"], rtol=STATS_RTOL, atol=0, err_msg=key)
    np.testing.assert_allclose(yearly.to_numpy(dtype=np.float64), out["yearly"], rtol=STATS_RTOL, atol=0)
    assert_bitexact(yearly.index.to_numpy(dtype=np.int64), out["yearly_index"], "yearly_index")
    assert list(yearly.columns) == out["yearly_columns"].tolist() and yearly.index.name == "Year"
    # The counts read W only: exact.
    for key in ("LongCount", "ShortCount"):
        assert_bitexact(np.asarray(agg[key]), out[f"agg.{key}"], key)


def test_extras_are_brain_stats_of_the_simulated_sleeves(wide):
    """extras: brain_stats_hieu per sleeve on inp.simulate's gross and traded (day-0 trade charged, as Hiếu), one
    row per sleeve, and the per-year tables keyed by (sleeve, Year)."""
    inp, _, res = wide
    stats, yearly = res.extras["brain_stats"], res.extras["brain_stats_yearly"]
    assert list(stats.index) == list(res.sleeves) and stats.index.name == "sleeve"
    assert list(yearly.index.names) == ["sleeve", "Year"]
    for name in ("raw_t1__rank_RAW", "risk_t5__top10_DECAY"):
        W = res.sleeves[name].W
        bt = inp.simulate(W, inp, inception_zero_trade=False)
        agg, by_year = pf.brain_stats_hieu(W, bt["gross"], bt["traded"])
        assert_bitexact(stats.loc[name, list(agg)].to_numpy(dtype=np.float64), np.array(list(agg.values())), name)
        pd.testing.assert_frame_equal(yearly.loc[name], by_year, check_exact=True, check_names=False)


# --- the strategy on crafted panels: masking, params, roles ---


def test_thin_role_dates_hold_no_book(qam_role_runs, oracle_portfolio):
    """portfolio_crafted: on the dates where risk_t5 scores fewer than 20 names (the notebook's prep_mats drops such
    dates), every risk_t5 sleeve holds no book; raw_t1's sleeves are unaffected."""
    rr = qam_role_runs("portfolio_crafted")
    strategy = _strategy(roles=("raw_t1", "risk_t5"))
    with pytest.MonkeyPatch.context() as mp:
        rr.env(mp)
        inp = load_inputs(
            {role: rr.experiments[role] for role in strategy.ROLES},
            strategy.BASE_ROLE,
            strategy.ROLES,
            role_targets=strategy.ROLE_TARGETS,
        )
    inp = bind_costs(inp, Costs(**V27_COSTS))
    res = strategy.build(inp)
    starved = pd.DatetimeIndex(oracle_portfolio("portfolio_crafted").crafted["starved"]["dates"])
    counts = inp.scores["risk_t5"].notna().sum(axis=1)
    thin = counts.index[counts < MIN_CROSS_SECTION]
    assert starved.isin(thin).all() and len(thin) >= len(starved)
    for scheme in SCHEMES:
        for kind in ("RAW", "DECAY"):
            W = res.sleeves[f"risk_t5__{scheme}_{kind}"].W
            assert (W.loc[thin] == 0.0).all().all(), (scheme, kind)
            assert (W.drop(thin).abs().sum(axis=1) > 1.9).all(), (scheme, kind)  # gross 2 elsewhere
            assert (res.sleeves[f"raw_t1__{scheme}_{kind}"].W.loc[thin].abs().sum(axis=1) > 1.9).all()


def test_roles_come_from_params():
    s = _strategy(roles=("risk_t5", "raw_t1"), schemes=("top10",))
    check_roles(s)
    assert s.ROLES == ("risk_t5", "raw_t1") and s.BASE_ROLE == "risk_t5"
    assert dict(s.ROLE_TARGETS) == {"risk_t5": KNOWN_ROLE_TARGETS["risk_t5"], "raw_t1": KNOWN_ROLE_TARGETS["raw_t1"]}
    assert (s.warmup, s.purge) == (WARMUP, PURGE)


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"roles": ["raw_t1", "mystery"]}, "unknown role"),
        ({"roles": []}, "roles"),
        ({"roles": ["raw_t1", "raw_t1"]}, "roles"),
        ({"roles": "raw_t1"}, "roles"),
        ({"schemes": ["rank", "zscore"]}, "unknown scheme"),
        ({"schemes": []}, "schemes"),
        ({"schemes": ["rank", "rank"]}, "schemes"),
        ({"q": 0.0}, "q"),
        ({"q": 0.6}, "q"),
        ({"score_decay_window": 0}, "score_decay_window"),
        ({"score_decay_window": 2.5}, "score_decay_window"),
        ({"position_ema": 1.0}, "position_ema"),
        ({"position_ema": -0.1}, "position_ema"),
        ({"hump_bps": -1.0}, "hump_bps"),
        ({"target_turnover": -0.1}, "target_turnover"),
        ({"target_turnover": float("nan")}, "target_turnover"),
    ],
)
def test_params_are_validated(over, match):
    params = {"roles": ["raw_t1"], "schemes": list(SCHEMES), **HIEU, **over}
    with pytest.raises(ConfigError, match=match):
        Strategy.load("turnover_control", params, warmup=WARMUP, purge=PURGE)


def test_params_are_required():
    with pytest.raises(ConfigError, match=r"missing params \['hump_bps'\]"):
        Strategy.check("turnover_control", {"roles": ["raw_t1"], "schemes": ["rank"],
                                            **{k: v for k, v in HIEU.items() if k != "hump_bps"}})  # fmt: skip


def _crafted_panel(seed: int = 3):
    rng = np.random.default_rng(seed)
    T, N = 70, 40
    dates = pd.bdate_range("2020-01-01", periods=T)
    sc = rng.normal(size=(T, N))
    sc[rng.random((T, N)) < 0.1] = np.nan
    r = rng.normal(0.0, 0.02, (T, N))
    r[rng.random((T, N)) < 0.05] = np.nan  # a NaN return is a 0 return (the simulator's convention)
    return sc, r, dates


def test_q_sets_the_top10_legs():
    sc, r, dates = _crafted_panel()
    inp = _synthetic_inputs({"raw_t1": sc}, r, dates)
    narrow = _strategy(schemes=("top10",)).build(inp).sleeves["raw_t1__top10_RAW"].W
    wide_q = _strategy(schemes=("top10",), q=0.25).build(inp).sleeves["raw_t1__top10_RAW"].W
    assert ((wide_q > 0).sum(axis=1) > (narrow > 0).sum(axis=1)).all()
    assert ((wide_q < 0).sum(axis=1) > (narrow < 0).sum(axis=1)).all()


def test_returns_masked_as_the_notebook():
    """The decay sleeve drifts on `ret1d.where(score).fillna(0)` (prep_mats): a return where the role has no score,
    and a NaN return, change nothing."""
    sc, r, dates = _crafted_panel()
    inp = _synthetic_inputs({"raw_t1": sc}, r, dates)
    r_off = r.copy()
    r_off[np.isnan(sc)] = 0.37
    other = dataclasses.replace(inp, ret1d=pd.DataFrame(r_off, index=inp.dates, columns=inp.sec_ids))
    s = _strategy(schemes=("rank",))
    a, b = s.build(inp).sleeves["raw_t1__rank_DECAY"].W, s.build(other).sleeves["raw_t1__rank_DECAY"].W
    assert a.equals(b)


def test_build_needs_simulate():
    sc, r, dates = _crafted_panel()
    inp = _synthetic_inputs({"raw_t1": sc}, r, dates)
    with pytest.raises(ValueError, match="simulate"):
        _strategy().build(dataclasses.replace(inp, simulate=None))


# --- look-ahead (notes-p3 §9.4) ---

# t0 = warmup is the first OOS row; warmup + 1 and + 63 are later rows.
LOOK_AHEAD_OFFSETS = (63, 1, 0)


@pytest.mark.parametrize("offset", LOOK_AHEAD_OFFSETS)
def test_look_ahead(wide, offset):
    """Returns changed from row t0 on leave every sleeve's W unchanged on rows <= t0 (W[t] reads scores up to t and
    returns up to t - 1). RAW sleeves read scores only, so they do not change at all; every DECAY sleeve drifts on
    the new returns after t0 (not vacuous). No sleeve is picked on the OOS period."""
    inp, strategy, res = wide
    t0 = WARMUP + offset
    assert t0 < len(inp.dates) - 40
    other = strategy.build(perturbed_inputs(inp, t0))
    assert list(other.sleeves) == list(res.sleeves)
    assert past_changes(res, other, t0) == []
    changed = changed_names(res, other)
    assert sorted(changed) == sorted(n for n in res.sleeves if n.endswith("_DECAY"))
    for name in changed:
        rows = (res.sleeves[name].W.to_numpy() != other.sleeves[name].W.to_numpy()).any(axis=1)
        assert np.flatnonzero(rows)[0] == t0 + 1, name
    assert all(isinstance(s, Sleeve) for s in other.sleeves.values())
