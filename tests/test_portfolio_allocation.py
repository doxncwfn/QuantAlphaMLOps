"""allocation.py vs v27's estimators (ES), walk-forward schedule (SC) and solvers (SO) (notes-p3 §1.3, §4.1, §4.3):
Task 1's crafted `units` cases plus the edge cases below, bit for bit, including which SLSQP/HiGHS calls succeeded
(the driver's `slsqp_success` / `lp_success` spies), so the fallback branches are shown to run on both sides."""
import numpy as np
import pandas as pd
import pytest

from qam.portfolio import allocation as al
from tests.oracle.parity import assert_bitexact, portfolio_unit_cases, run_units

ES_FNS = {"ledoit_wolf_cov", "cov_corr_shrink", "bayes_stein_mu"}
SO_FNS = {
    "project_simplex_bounded", "solve_inv_vol", "solve_erc", "solve_min_var", "solve_max_sharpe",
    "solve_mean_cvar_lp", "solve_regularized_return_risk",
}  # fmt: skip
SC_FNS = {"static_schedule", "causal_wf_schedule"}
TASK1_CASES = {
    "lw", "lw_one", "lw_short", "lw_flat", "corr_shrink", "bayes_stein", "bayes_stein_small",
    "simplex", "simplex_zero", "inv_vol", "erc", "erc_one", "erc_infeasible", "min_var", "max_sharpe", "cvar",
    "cvar_infeasible", "reg_ret_risk",
    "static", "wf_D1", "wf_D2", "wf_D3", "wf_D4", "wf_D5", "wf_D6", "wf_D7", "wf_roll_ema_hyst", "wf_short",
    "wf_small_hist",
}  # fmt: skip


# --- the driver's input conventions (tests/oracle/driver.py, `_pf_*`), so both sides build the same objects ---


def _scalar(v):
    v = np.asarray(v)
    return v.item() if v.ndim == 0 else v


def _kw(p: dict, *names: str) -> dict:
    kw = {n: _scalar(p[n]) for n in names if n in p}
    for n in (str(x) for x in np.atleast_1d(p.get("none", np.array([], dtype=str)))):
        if n in names:
            kw[n] = None
    return kw


def _index(p: dict, T: int):
    if "dates" in p:
        return pd.DatetimeIndex(np.asarray(p["dates"]).astype("datetime64[ns]"))
    return pd.date_range("2017-01-02", periods=T, freq="B")


def _frame(p: dict, key: str) -> pd.DataFrame:
    arr = p[key]
    cols = [str(n) for n in p["names"]] if "names" in p else None
    return pd.DataFrame(arr, index=_index(p, arr.shape[0]), columns=cols)


def _solve_fn(p: dict):
    """The method D recipes (MD:47-170), as the driver's `_pf_solve_fn`, on qam's ports."""
    m = float(p["w_max"])
    recipes = {
        "D1_inv_vol": lambda X, wp, t: al.solve_inv_vol(X, w_max=m),
        "D2_erc_lw": lambda X, wp, t: al.solve_erc(al.ledoit_wolf_cov(X), w_max=m),
        "D3_min_var_lw": lambda X, wp, t: al.solve_min_var(al.ledoit_wolf_cov(X), w_max=m, l2_reg=0.10),
        "D4_min_var_corr": lambda X, wp, t: al.solve_min_var(al.cov_corr_shrink(X, 0.30), w_max=m, l2_reg=0.10),
        "D5_max_sharpe": lambda X, wp, t: al.solve_max_sharpe(
            al.bayes_stein_mu(X, al.ledoit_wolf_cov(X)), al.ledoit_wolf_cov(X), w_max=m
        ),
        "D6_mean_cvar": lambda X, wp, t: al.solve_mean_cvar_lp(
            X[-504:], al.bayes_stein_mu(X, al.ledoit_wolf_cov(X)), w_max=m
        ),
        "D7_reg_ret_risk": lambda X, wp, t: al.solve_regularized_return_risk(
            al.bayes_stein_mu(X, al.ledoit_wolf_cov(X)), al.ledoit_wolf_cov(X), wp, w_max=m
        ),
    }
    return recipes[str(p["solver"])]


def _call(p: dict):
    fn = str(p["fn"])
    if fn == "ledoit_wolf_cov":
        return al.ledoit_wolf_cov(p["X"])
    if fn == "cov_corr_shrink":
        return al.cov_corr_shrink(p["X"], **_kw(p, "corr_shrink"))
    if fn == "bayes_stein_mu":
        return al.bayes_stein_mu(p["X"], p["cov"])
    if fn == "project_simplex_bounded":
        return al.project_simplex_bounded(p["w"].copy(), **_kw(p, "w_max", "w_min"))
    if fn == "solve_inv_vol":
        return al.solve_inv_vol(p["X"], **_kw(p, "w_max"))
    if fn == "solve_erc":
        return al.solve_erc(p["cov"], **_kw(p, "w_max"))
    if fn == "solve_min_var":
        return al.solve_min_var(p["cov"], **_kw(p, "w_max", "l2_reg"))
    if fn == "solve_max_sharpe":
        return al.solve_max_sharpe(p["mu"], p["cov"], **_kw(p, "w_max", "rf_daily", "ann_days"))
    if fn == "solve_mean_cvar_lp":
        return al.solve_mean_cvar_lp(p["X"], p["mu"], **_kw(p, "alpha", "w_max", "min_ret_frac"))
    if fn == "solve_regularized_return_risk":
        kw = _kw(p, "w_max", "risk_aversion", "l2_div", "l1_turn", "est_err_pen", "ann_days")
        return al.solve_regularized_return_risk(p["mu"], p["cov"], p["w_prev"], **kw)
    if fn == "static_schedule":
        weights = {str(n): float(w) for n, w in zip(p["names"], p["weights"])}
        return al.static_schedule(_index(p, int(p["T"])), weights)
    if fn == "causal_wf_schedule":
        ret = _frame(p, "ret")
        kw = _kw(p, "rebal_freq", "warmup", "purge", "roll_window", "ema_alpha", "hyst_tau")
        return al.causal_wf_schedule(ret, ret.index, _solve_fn(p), **kw)
    raise KeyError(fn)


def _qam_unit(case: dict, monkeypatch) -> dict:
    """qam's port on one units case, with SLSQP/HiGHS spied as the driver spies v27's (`_unit_portfolio`)."""
    p = {k[len("pf_"):]: v for k, v in case.items() if k.startswith("pf_")}
    log: dict[str, list[bool]] = {"minimize": [], "linprog": []}

    def spy(name, orig):
        def call(*args, **kw):
            res = orig(*args, **kw)
            log[name].append(bool(res.success))
            return res

        return call

    with monkeypatch.context() as m:
        m.setattr(al, "minimize", spy("minimize", al.minimize))
        m.setattr(al, "linprog", spy("linprog", al.linprog))
        res = _call(p)
    out = {"out": res.to_numpy() if isinstance(res, pd.DataFrame) else res}
    if log["minimize"]:
        out["slsqp_success"] = np.array(log["minimize"], dtype=bool)
    if log["linprog"]:
        out["lp_success"] = np.array(log["linprog"], dtype=bool)
    return out


def _assert_out(qam, oracle: np.ndarray, name: str) -> None:
    arr = np.asarray(qam)
    assert_bitexact(arr, oracle, name)
    # np.save keeps the order, so the oracle's array carries v27's layout, which decides downstream bits (§9.2).
    if arr.ndim == 2:
        assert (arr.flags.c_contiguous, arr.flags.f_contiguous) == (
            oracle.flags.c_contiguous,
            oracle.flags.f_contiguous,
        ), f"{name}: memory layout differs"


# --- edge cases on top of Task 1's (each pins a branch Task 1's inputs leave inert) ---


def edge_cases() -> dict[str, dict[str, np.ndarray]]:
    rng = np.random.default_rng(5150)
    cases: dict[str, dict[str, np.ndarray]] = {}

    def add(name: str, fn: str, **args) -> None:
        cases[name] = {"pf_fn": np.array(fn), **{f"pf_{k}": np.asarray(v) for k, v in args.items()}}

    X = rng.normal(2e-4, 0.01, (60, 4))
    X[3, 1] = np.nan  # ledoit_wolf_cov reads NaN as 0; bayes_stein_mu's nanmean skips it
    add("lw_nan", "ledoit_wolf_cov", X=X)
    cov = np.cov(np.nan_to_num(X), rowvar=False)
    add("bayes_stein_nan", "bayes_stein_mu", X=X, cov=cov)
    add("bayes_stein_short", "bayes_stein_mu", X=X[:19], cov=cov)  # T < 20: the raw mean
    X_flat = X.copy()
    X_flat[:, 2] = 0.003  # zero std: the 1e-5 floor
    add("inv_vol_flat", "solve_inv_vol", X=X_flat, w_max=0.4)
    # Both redistribution directions and an elementwise floor.
    add("simplex_up", "project_simplex_bounded", w=np.array([0.9, 0.01, 0.02, 0.05, 0.02]), w_max=0.3, w_min=0.05)
    add("simplex_down", "project_simplex_bounded", w=np.array([1.0, 1.0, 1.0, 0.0, 0.0]), w_max=0.5, w_min=0.1)
    return cases


def _cases(fns: set[str]) -> dict:
    return {k: v for k, v in CASES.items() if str(v["pf_fn"]) in fns}


CASES = {**{k: v for k, v in portfolio_unit_cases().items() if str(v["pf_fn"]) in ES_FNS | SO_FNS | SC_FNS},
         **edge_cases()}  # fmt: skip


@pytest.fixture(scope="module")
def units(tmp_path_factory):
    assert TASK1_CASES <= set(CASES)
    return run_units(CASES, workdir=tmp_path_factory.mktemp("allocation_units"))


def _check(fns: set[str], units, monkeypatch) -> None:
    cases = _cases(fns)
    assert cases
    for name, case in cases.items():
        ours = _qam_unit(case, monkeypatch)
        assert set(ours) == set(units[name]), name
        for key, value in ours.items():
            _assert_out(value, units[name][key], f"{name}.{key}")


def test_estimators_units_vs_oracle(units, monkeypatch):
    _check(ES_FNS, units, monkeypatch)
    p = {k: {a[len("pf_"):]: v for a, v in c.items() if a.startswith("pf_")} for k, c in _cases(ES_FNS).items()}
    # Each special branch is reached (the parity is not vacuous).
    X1 = p["lw_one"]["X"].astype(np.float64)
    assert units["lw_one"]["out"].shape == (1, 1) and units["lw_one"]["out"][0, 0] == np.var(X1, ddof=1)
    np.testing.assert_array_equal(units["lw_short"]["out"], np.eye(3) * 1e-4)  # T < 5
    flat = units["lw_flat"]["out"]  # delta^2 < 1e-16: S + 1e-8 I, no eigen floor
    assert np.allclose(flat, 1e-8 * np.eye(4), rtol=0.0, atol=1e-20) and flat[0, 0] != 1e-10
    for case in ("bayes_stein_small", "bayes_stein_short"):  # N <= 2, T < 20: the raw mean
        np.testing.assert_array_equal(units[case]["out"], np.nanmean(p[case]["X"], axis=0))
    assert not np.array_equal(units["bayes_stein"]["out"], np.nanmean(p["bayes_stein"]["X"], axis=0))


def test_solvers_units_vs_oracle(units, monkeypatch):
    _check(SO_FNS, units, monkeypatch)
    # Fallbacks: SLSQP fails on an infeasible cap (3 x 0.2 < 1) and w0 is kept; HiGHS fails and MinVar runs.
    assert units["erc_infeasible"]["slsqp_success"].tolist() == [False]
    assert "lp_success" not in units["erc"] and units["erc"]["slsqp_success"].tolist() == [True]
    assert units["cvar_infeasible"]["lp_success"].tolist() == [False]
    assert len(units["cvar_infeasible"]["slsqp_success"]) == 1  # the MinVar fallback's SLSQP
    assert units["cvar"]["lp_success"].tolist() == [True] and "slsqp_success" not in units["cvar"]
    assert "slsqp_success" not in units["erc_one"]  # N == 1: no solve
    # MaxSharpe starts from ERC: two SLSQP calls.
    assert len(units["max_sharpe"]["slsqp_success"]) == 2
    np.testing.assert_array_equal(units["simplex_zero"]["out"], np.full(4, 0.25))  # zero sum: EW
    # The first redistribution pass adds (simplex_up) or removes (simplex_down) mass.
    for case, sign in (("simplex_up", 1.0), ("simplex_down", -1.0)):
        c = {a[len("pf_"):]: v for a, v in CASES[case].items() if a.startswith("pf_")}
        w = np.clip(c["w"], c["w_min"], c["w_max"])
        w = np.clip(w / w.sum(), c["w_min"], c["w_max"])
        assert sign * (1.0 - w.sum()) > 1e-9, case


def test_schedule_units_vs_oracle(units, monkeypatch):
    _check(SC_FNS, units, monkeypatch)
    p = {k: {a[len("pf_"):]: v for a, v in c.items() if a.startswith("pf_")} for k, c in _cases(SC_FNS).items()}
    # T <= warmup and every history < 20 rows: the schedule stays EW.
    for case in ("wf_short", "wf_small_hist"):
        sched = units[case]["out"]
        assert (sched == 1.0 / sched.shape[1]).all(), case
    # Re-optimizations at warmup + k * rebal_freq only.
    wf = units["wf_D2"]["out"]
    moved = [t for t in range(1, len(wf)) if not np.array_equal(wf[t], wf[t - 1])]
    assert moved and all(t >= 252 and (t - 252) % 21 == 0 for t in moved)
    # EMA and hysteresis (wf_roll_ema_hyst, rebal 10): the band holds the book at the re-optimizations 262-302,
    # which all move without it, and the EMA changes the result (qam runs both variants, after the parity above).
    c = p["wf_roll_ema_hyst"]
    out = units["wf_roll_ema_hyst"]["out"]
    assert [t for t in range(1, len(out)) if not np.array_equal(out[t], out[t - 1])] == [252, 312]
    ret = _frame(c, "ret")
    kw = _kw(c, "rebal_freq", "warmup", "purge", "roll_window", "ema_alpha", "hyst_tau")
    no_hyst = al.causal_wf_schedule(ret, ret.index, _solve_fn(c), **{**kw, "hyst_tau": 0.0}).to_numpy()
    assert [t for t in range(1, len(no_hyst)) if not np.array_equal(no_hyst[t], no_hyst[t - 1])] == list(
        range(252, 320, 10)
    )
    no_ema = al.causal_wf_schedule(ret, ret.index, _solve_fn(c), **{**kw, "ema_alpha": 1.0}).to_numpy()
    assert not np.array_equal(no_ema, out)
