"""The pure simulator `simulate` vs v27's `backtest_weights_daily` (notes-p3 §5): the crafted `units` cases and the
24 candidates of `portfolio_wide`, every one of the 13 series bit for bit."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from qam.common.types import PortfolioInputs
from qam.portfolio.inputs import load_inputs
from qam.portfolio.simulator import BT_SERIES, simulate
from tests.oracle.parity import PORTFOLIO_ROLES, ROLE_TARGETS, assert_bitexact, portfolio_unit_cases, run_units

ORACLE_CONFIG = Path(__file__).resolve().parents[1] / "oracles" / "v27_a5ad0d9" / "config" / "v27.yaml"
# backtest_weights_daily's own defaults, which the units driver leaves in place (SI:9-21)
V27_DEFAULTS = {"book_size": 20_000_000.0, "borrow_ann": 0.0050, "impact_eta": 0.10}


def _frame(arr: np.ndarray, dates, ids) -> pd.DataFrame:
    # copy=False keeps the array's memory layout, which decides the bits of the row reductions (notes-p3 §9.2).
    return pd.DataFrame(arr, index=dates, columns=ids, copy=False)


def _unit_inputs(case: dict) -> tuple[pd.DataFrame, PortfolioInputs]:
    """A PortfolioInputs carrying only what the simulator reads (ret1d, adv20, sigma_prev, ff6.rf), from the case's
    arrays as the driver hands them to v27; the other fields are empty stand-ins."""
    W = case["pf_W"]
    T, N = W.shape
    if "pf_dates" in case:
        dates = pd.DatetimeIndex(case["pf_dates"].astype("datetime64[ns]"))
    else:  # the driver's _pf_index
        dates = pd.date_range("2017-01-02", periods=T, freq="B")
    ids = case["pf_ids"] if "pf_ids" in case else np.arange(1, N + 1, dtype=np.int64)
    nan = np.full((T, N), np.nan)
    rf = case.get("pf_rf", np.zeros(T))
    ff6 = pd.DataFrame({c: np.zeros(T) for c in ("mktrf", "smb", "hml", "rmw", "cma", "umd")}, index=dates)
    ff6["rf"] = rf
    empty = _frame(nan, dates, ids)
    inp = PortfolioInputs(
        dates=dates,
        sec_ids=np.asarray(ids, dtype=np.int64),
        folds=pd.Series("fold_01", index=dates),
        ret1d=_frame(case["pf_r"], dates, ids),
        scores={},
        sigma_prev=_frame(case["pf_sigma"], dates, ids) if "pf_sigma" in case else empty,
        beta_prev=empty,
        mom252=empty,
        adv20=_frame(case["pf_adv"], dates, ids) if "pf_adv" in case else empty,
        ret5d_fwd=empty,
        ew_mkt_1d=pd.Series(0.0, index=dates),
        factors_3f=pd.DataFrame(0.0, index=dates, columns=["MKT", "VOL", "MOM"]),
        ff6=ff6,
        sectors=np.array(["Other_Services"] * N, dtype=object),
        role_runs={},
    )
    return _frame(W, dates, ids), inp


def _unit_kwargs(case: dict) -> dict:
    return {
        "cost_bps": float(case["pf_cost_bps"]),
        **V27_DEFAULTS,
        "use_rf": "pf_rf" in case,
        "impact": "pf_adv" in case and "pf_sigma" in case,
        "inception_zero_trade": bool(case.get("pf_inception_zero_trade", False)),
    }


def _assert_bt(qam: dict[str, pd.Series], oracle: dict[str, np.ndarray], dates: pd.DatetimeIndex, name: str):
    assert list(qam) == list(BT_SERIES), name
    for s in BT_SERIES:
        want = pd.Series(oracle[s], index=dates)
        pd.testing.assert_series_equal(qam[s], want, check_exact=True, check_freq=True, obj=f"{name}.{s}")
        assert_bitexact(qam[s].to_numpy(), oracle[s], f"{name}.{s}")


def test_simulate_units_vs_oracle(tmp_path):
    cases = {k: v for k, v in portfolio_unit_cases().items() if str(v["pf_fn"]) == "backtest_weights_daily"}
    # Every branch the brief pins: NaN W/R/ADV/sigma/rf, the 1e-6 drift floor, part > 1, inception on and off,
    # and the no-impact/no-rf call (v27's MB grid and audits).
    assert set(cases) == {"sim_full", "sim_inception", "sim_cost_only", "sim_floor"}
    full = cases["sim_full"]
    assert np.isnan(full["pf_W"]).any() and np.isnan(full["pf_r"]).any() and np.isnan(full["pf_rf"]).any()
    assert np.isnan(full["pf_adv"]).any() and np.isnan(full["pf_sigma"]).any() and (full["pf_adv"][:, 0] < 1e6).all()
    out = run_units(cases, workdir=tmp_path)
    for name, case in cases.items():
        W, inp = _unit_inputs(case)
        bt = simulate(W, inp, **_unit_kwargs(case))
        _assert_bt(bt, {s: out[name][f"bt.{s}"] for s in BT_SERIES}, inp.dates, name)
        if not _unit_kwargs(case)["impact"]:  # the impact=False path is not vacuous: no impact at all
            assert (bt["impact"] == 0.0).all() and (out["sim_full"]["bt.impact"] > 0).any(), name
    floor = out["sim_floor"]
    assert floor["bt.gross"][1] == -1.5 and floor["bt.traded"][2] > 1e5  # 1 + g <= 1e-6 on day 1: /1e-6


def test_inception_impact_bug_reproduced():
    """inception_zero_trade zeroes the day-0 trade (so TC), not the day-0 |dW|: impact still charged (SI:33-34, 57)."""
    case = portfolio_unit_cases()["sim_full"]
    W, inp = _unit_inputs(case)
    kw = _unit_kwargs(case)
    on = simulate(W, inp, **{**kw, "inception_zero_trade": True})
    off = simulate(W, inp, **{**kw, "inception_zero_trade": False})
    assert on["traded"].iloc[0] == on["tc"].iloc[0] == 0.0 and off["tc"].iloc[0] > 0.0
    assert on["impact"].iloc[0] == off["impact"].iloc[0] > 0.0
    day0 = {s: on[s].iloc[0] for s in ("gross", "borrow", "fin", "impact")}
    assert on["net_allin"].iloc[0] == day0["gross"] - 0.0 - day0["borrow"] - day0["fin"] - day0["impact"]
    for s in BT_SERIES:
        pd.testing.assert_series_equal(on[s].iloc[1:], off[s].iloc[1:], check_exact=True)


def test_simulate_rejects_misaligned_weights():
    case = portfolio_unit_cases()["sim_full"]
    W, inp = _unit_inputs(case)
    with pytest.raises(ValueError, match="sec_ids"):
        simulate(W.iloc[:, ::-1], inp, **_unit_kwargs(case))
    with pytest.raises(ValueError, match="dates"):
        simulate(W.iloc[1:], inp, **_unit_kwargs(case))


def test_simulate_candidates_vs_oracle(qam_role_runs, oracle_portfolio, monkeypatch):
    """The oracle's own 24 candidate W through qam's simulate on qam's PortfolioInputs: v27's bt, bit for bit."""
    rr = qam_role_runs("portfolio_wide")
    rr.env(monkeypatch)
    models = {role: rr.experiments[role] for role in PORTFOLIO_ROLES}
    inp = load_inputs(models, "raw_t1", PORTFOLIO_ROLES, role_targets=ROLE_TARGETS)
    suite = oracle_portfolio("portfolio_wide").suite
    names = json.loads((suite / "meta.json").read_text())["candidates"]
    assert len(names) == 24
    pf = yaml.safe_load(ORACLE_CONFIG.read_text())["portfolio"]  # the synth overrides leave this section alone
    costs = {
        "cost_bps": pf["baseline_cost_bps"],
        "book_size": pf["book_size"],
        "borrow_ann": pf["short_borrow_ann"],
        "impact_eta": pf["impact_coeff"],
    }
    impact_seen = False
    with np.load(suite / "candidates.npz") as npz:
        for cid in names:
            bt = simulate(_frame(npz[f"W.{cid}"], inp.dates, inp.sec_ids), inp, **costs)
            _assert_bt(bt, {s: npz[f"bt.{cid}.{s}"] for s in BT_SERIES}, inp.dates, cid)
            impact_seen |= bool((bt["impact"] > 0).any())
    assert impact_seen


# --- the costs a run binds (plan Task 11): PortfolioInputs.costs and the simulate partial built from it ---


def _small_inputs() -> PortfolioInputs:
    rng = np.random.default_rng(0)
    case = {"pf_W": rng.normal(size=(6, 4)) / 4, "pf_r": rng.normal(scale=0.01, size=(6, 4))}
    return _unit_inputs(case)[1]


def test_bind_costs_binds_the_typed_costs():
    from qam.common.types import Costs
    from qam.portfolio.simulator import bind_costs

    inp = _small_inputs()
    W = pd.DataFrame(np.full((6, 4), 0.25), index=inp.dates, columns=inp.sec_ids)
    costs = Costs(cost_bps=3.0, book_size=1e7, borrow_ann=0.01, impact_eta=0.2)
    bound = bind_costs(inp, costs)
    assert bound.costs == costs and inp.costs is None and inp.simulate is None
    got, want = bound.simulate(W, bound), simulate(W, inp, cost_bps=3.0, book_size=1e7, borrow_ann=0.01, impact_eta=0.2)
    for name in BT_SERIES:
        assert_bitexact(got[name].to_numpy(), want[name].to_numpy(), name)
    # A keyword given at the call wins over the bound one (how a frozen recipe charges v27's own costs).
    assert_bitexact(
        bound.simulate(W, bound, cost_bps=0.0)["tc"].to_numpy(), np.zeros(6), "tc at 0 bps"
    )


def test_plain_simulate_without_costs_is_rejected():
    """A strategy reads its costs from `inp.costs` (recipes.bound_cost): a bare simulate with no costs is refused."""
    import dataclasses

    with pytest.raises(ValueError, match="bind_costs"):
        dataclasses.replace(_small_inputs(), simulate=simulate)


def test_bound_cost_reads_inp_costs():
    from qam.common.types import Costs
    from qam.portfolio.simulator import bind_costs
    from qam.portfolio.strategies.recipes import bound_cost

    inp = _small_inputs()
    with pytest.raises(ValueError, match="book_size.*bind_costs"):
        bound_cost(inp, "book_size")
    bound = bind_costs(inp, Costs(cost_bps=2.0, book_size=2e7, borrow_ann=0.005, impact_eta=0.1))
    assert bound_cost(bound, "book_size") == 2e7
    with pytest.raises(ValueError, match="no cost 'bookSize'"):
        bound_cost(bound, "bookSize")
