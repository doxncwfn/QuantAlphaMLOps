"""construction.py vs v27's rules, neutralization, hold/rebal, consolidation, constraints and CR bands (notes-p3 §3,
§4.1, §7.2): the crafted `units` cases (Task 1's plus the edge cases below), the 24 candidate W of `portfolio_wide`
and `portfolio_crafted` built by qam from `load_inputs`, and the orthogonal core on the oracle's `net_df`."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from qam.portfolio import construction as co
from qam.portfolio.inputs import load_inputs
from tests.oracle.parity import PORTFOLIO_ROLES, ROLE_TARGETS, assert_bitexact, portfolio_unit_cases, run_units

ORACLE_CONFIG = Path(__file__).resolve().parents[1] / "oracles" / "v27_a5ad0d9" / "config" / "v27.yaml"

FRAME_FNS = {
    "renorm_legs", "neutralize_beta", "strat_rank_raw", "strat_top10_raw", "strat_top10_invvol", "strat_top10_buf",
    "apply_overlapping_hold", "build_8_strategies_for_score", "non_overlapping_rebal_weights",
    "select_orthogonal_subset",
}  # fmt: skip
ARRAY_FNS = {
    "consolidate_positions", "apply_portfolio_constraints", "apply_l1_no_trade_band", "apply_partial_rebalance",
    "apply_turnover_throttle",
}  # fmt: skip
TASK1_CASES = {
    "renorm", "neutralize_few", "neutralize", "rank_raw", "top10_raw", "top10_invvol", "top10_buf", "top10_buf_ew",
    "hold", "build8", "rebal", "ortho_ties", "consolidate", "constraints_full", "constraints_none",
    "constraints_default", "ntb", "partial", "partial_nocap", "throttle", "throttle_flat",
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
    if "ids" in p:
        cols = p["ids"]
    elif "names" in p:
        cols = [str(n) for n in p["names"]]
    else:
        cols = None
    return pd.DataFrame(arr, index=_index(p, arr.shape[0]), columns=cols)


def _sectors(p: dict) -> np.ndarray:
    return np.asarray([str(s) for s in p["sectors"]], dtype=object)


def _qam_unit(case: dict) -> dict:
    """qam's construction function for one units case, called as the driver calls v27's."""
    p = {k[len("pf_"):]: v for k, v in case.items() if k.startswith("pf_")}
    fn = str(p["fn"])
    if fn == "renorm_legs":
        return {"out": co.renorm_legs(_frame(p, "w"))}
    if fn == "neutralize_beta":
        return {"out": co.neutralize_beta(_frame(p, "sc"), _frame(p, "beta"), **_kw(p, "min_stocks"))}
    if fn == "strat_rank_raw":
        return {"out": co.strat_rank_raw(_frame(p, "sc"))}
    if fn == "strat_top10_raw":
        return {"out": co.strat_top10_raw(_frame(p, "sc"), **_kw(p, "q"))}
    if fn == "strat_top10_invvol":
        return {"out": co.strat_top10_invvol(_frame(p, "sc"), _frame(p, "inv_vol"), **_kw(p, "q"))}
    if fn == "strat_top10_buf":
        inv = _frame(p, "inv_vol") if "inv_vol" in p else None
        return {"out": co.strat_top10_buf(_frame(p, "sc"), inv, **_kw(p, "q_in", "q_out"))}
    if fn == "apply_overlapping_hold":
        return {"out": co.apply_overlapping_hold(_frame(p, "w"), _frame(p, "r"), **_kw(p, "hold_days"))}
    if fn == "build_8_strategies_for_score":
        frames = [_frame(p, k) for k in ("sc", "r", "sigma", "beta")]
        return {f"s.{k}": v for k, v in co.build_8_strategies_for_score(*frames, **_kw(p, "hold_days")).items()}
    if fn == "non_overlapping_rebal_weights":
        return {"out": co.non_overlapping_rebal_weights(_frame(p, "w"), _frame(p, "r"), **_kw(p, "stride"))}
    if fn == "select_orthogonal_subset":
        chosen = co.select_orthogonal_subset(
            _frame(p, "ret"), PORTFOLIO_ROLES, **_kw(p, "warmup", "corr_thresh", "ann_days")
        )
        return {"out": np.array(chosen, dtype=str)}
    if fn == "consolidate_positions":
        names = [str(n) for n in p["names"]]
        return {"out": co.consolidate_positions(_frame(p, "schedule"), {n: p["cw"][i] for i, n in enumerate(names)})}
    if fn == "apply_portfolio_constraints":
        kw = _kw(p, "max_single_w", "max_gross", "max_abs_beta", "max_sector_net", "max_adv_frac", "book_size")
        for src, dst in (("beta", "beta60_np"), ("adv", "adv20_np"), ("r", "r1d_np")):
            if src in p:
                kw[dst] = p[src]
        if "sectors" in p:
            kw["sectors"] = _sectors(p)
        return {"out": co.apply_portfolio_constraints(p["W"], **kw)}
    if fn == "apply_l1_no_trade_band":
        return {"out": co.apply_l1_no_trade_band(p["W_tar"], p["r"], **_kw(p, "band", "max_gross"))}
    if fn == "apply_partial_rebalance":
        return {"out": co.apply_partial_rebalance(p["W_tar"], p["r"], **_kw(p, "gamma", "max_gross"))}
    if fn == "apply_turnover_throttle":
        return {"out": co.apply_turnover_throttle(p["W_tar"], p["r"], **_kw(p, "max_daily_1way", "prioritize_largest"))}
    raise KeyError(fn)


def _assert_out(qam, oracle: np.ndarray, name: str) -> None:
    arr = qam.to_numpy() if isinstance(qam, pd.DataFrame) else np.asarray(qam)
    assert_bitexact(arr, oracle, name)
    # np.save keeps the order, so the oracle's array carries v27's layout, which decides downstream bits (§9.2).
    if arr.ndim == 2:
        assert (arr.flags.c_contiguous, arr.flags.f_contiguous) == (
            oracle.flags.c_contiguous,
            oracle.flags.f_contiguous,
        ), f"{name}: memory layout differs"


# --- edge cases on top of Task 1's (each pins a branch Task 1's inputs leave inert) ---


def _book(rng: np.random.Generator, T: int, N: int) -> np.ndarray:
    raw = rng.normal(size=(T, N))
    pos, neg = np.maximum(raw, 0.0), np.maximum(-raw, 0.0)
    return pos / pos.sum(1, keepdims=True) - neg / neg.sum(1, keepdims=True)


CRASH_ROW = 8  # every name returns -0.95 that day: 1 + gross of a net-long book falls under the 0.25 floor


def edge_cases() -> dict[str, dict[str, np.ndarray]]:
    rng = np.random.default_rng(4242)
    cases: dict[str, dict[str, np.ndarray]] = {}

    def add(name: str, fn: str, **args) -> None:
        cases[name] = {"pf_fn": np.array(fn), **{f"pf_{k}": np.asarray(v) for k, v in args.items()}}

    # Score rows the rules treat specially: one finite name (a one-leg day: the buffer keeps it, renorm_legs drops
    # it), all names tied, no finite name, two finite names; the other rows have ties (rounded) and NaN.
    T, N = 14, 30
    sc = np.round(rng.normal(size=(T, N)), 1)
    sc[rng.random((T, N)) < 0.1] = np.nan
    sc[3] = np.nan
    sc[3, 7] = 0.4
    sc[4] = 0.2
    sc[5] = np.nan
    sc[6] = np.nan
    sc[6, [2, 9]] = [-1.0, 1.0]
    inv_vol = np.abs(rng.normal(50.0, 10.0, (T, N)))
    inv_vol[0, :4] = np.nan  # the buffer reads NaN inv_vol as 0
    add("rank_edge", "strat_rank_raw", sc=sc)
    add("top10_raw_edge", "strat_top10_raw", sc=sc)
    add("top10_invvol_edge", "strat_top10_invvol", sc=sc, inv_vol=np.nan_to_num(inv_vol))
    add("buf_edge", "strat_top10_buf", sc=sc, inv_vol=inv_vol)
    add("buf_ew_edge", "strat_top10_buf", sc=sc)

    # neutralize_beta at the 20-name boundary, zero beta variance, and a non-finite beta.
    sc_n = rng.normal(size=(4, N))
    beta_n = rng.normal(1.0, 0.3, (4, N))
    sc_n[0, 19:] = np.nan  # 19 valid: unchanged
    sc_n[1, 20:] = np.nan  # 20 valid: residualized
    beta_n[2] = 0.8  # zero variance: unchanged
    beta_n[3, :3] = [np.inf, -np.inf, np.nan]
    add("neutralize_edge", "neutralize_beta", sc=sc_n, beta=beta_n)

    # The 0.25 drift floor: a net-long book (long leg 1, short leg -0.1) and a -95% day.
    TF = 20
    book = _book(rng, TF, N)
    W_nl = np.where(book > 0.0, book, 0.1 * book)
    r = rng.normal(0.0, 0.01, (TF, N))
    r[CRASH_ROW] = -0.95
    r_nan = r.copy()
    r_nan[2, 5] = np.nan  # the hold and rebal read NaN returns as 0
    add("hold_floor", "apply_overlapping_hold", w=W_nl, r=r_nan, hold_days=3)
    add("rebal_floor", "non_overlapping_rebal_weights", w=W_nl, r=r_nan, stride=4)
    add("ntb_floor", "apply_l1_no_trade_band", W_tar=W_nl, r=r, band=0.001)
    add("partial_floor", "apply_partial_rebalance", W_tar=W_nl, r=r, gamma=0.4)
    add("throttle_floor", "apply_turnover_throttle", W_tar=W_nl, r=r, max_daily_1way=0.2)
    adv = np.exp(rng.normal(17.0, 1.0, (TF, N)))
    # Long only: the ADV clips keep the book near its target's net, so the floor binds on the crash day too.
    add("constraints_adv_floor", "apply_portfolio_constraints", W=np.maximum(book, 0.0), adv=adv, r=r,
        max_adv_frac=0.05, none=np.array(["max_single_w"]))  # fmt: skip

    # The orthogonal core with experiment-prefixed names: the risk_t5 pair is > 0.88 correlated with the best
    # raw_t1 candidate, so the greedy pass drops both and the per-experiment pass adds the better one back.
    TL = 300
    f = rng.normal(0.0, 0.01, TL)
    ret = np.column_stack(
        [
            f + rng.normal(8e-4, 0.002, TL),  # raw_t1__a: best Sharpe
            rng.normal(2e-4, 0.01, TL),  # raw_t1__b
            rng.normal(3e-4, 0.01, TL),  # risk_t1__a
            rng.normal(1e-4, 0.01, TL),  # risk_t1__b
            f + rng.normal(3e-4, 0.002, TL),  # risk_t5__a
            f + rng.normal(1e-4, 0.002, TL),  # risk_t5__b
        ]
    )
    names = np.array(["raw_t1__a", "raw_t1__b", "risk_t1__a", "risk_t1__b", "risk_t5__a", "risk_t5__b"])
    add("ortho_exp", "select_orthogonal_subset", ret=ret, names=names, warmup=252)
    return cases


@pytest.fixture(scope="module")
def units(tmp_path_factory):
    task1 = {k: v for k, v in portfolio_unit_cases().items() if str(v["pf_fn"]) in FRAME_FNS | ARRAY_FNS}
    assert set(task1) == TASK1_CASES
    cases = {**task1, **edge_cases()}
    return cases, run_units(cases, workdir=tmp_path_factory.mktemp("construction_units"))


def test_construction_units_vs_oracle(units):
    cases, out = units
    for name, case in cases.items():
        ours = _qam_unit(case)
        assert set(ours) == set(out[name]), name
        for key, value in ours.items():
            _assert_out(value, out[name][key], f"{name}.{key}")


def test_units_reach_their_branches(units):
    """The edge branches the brief pins are reached (the parity above is not vacuous)."""
    cases, out = units
    p = {k: {a[len("pf_"):]: v for a, v in c.items() if a.startswith("pf_")} for k, c in cases.items()}

    # One-leg day: the buffer keeps one long name; renorm_legs (top10_RAW) zeroes the row.
    buf, t10 = out["buf_edge"]["out"], out["top10_raw_edge"]["out"]
    assert (buf[3] > 0).sum() == 1 and (buf[3] < 0).sum() == 0 and buf[3].sum() == 1.0
    assert (t10[3] == 0).all() and (t10[5] == 0).all() and (out["rank_edge"]["out"][4] == 0).all()
    # Ties in Task 1's top10 cases (rounded scores) and in the edge rows.
    sc = p["top10_buf"]["sc"]
    assert any(len(np.unique(row[np.isfinite(row)])) < np.isfinite(row).sum() for row in sc)

    # neutralize_beta: < 20 valid and zero variance keep the row; exactly 20 is residualized.
    ne = out["neutralize_edge"]["out"]
    sc_n = p["neutralize_edge"]["sc"]
    np.testing.assert_array_equal(ne[0], sc_n[0])
    assert not np.array_equal(ne[1, :20], sc_n[1, :20]) and np.isnan(ne[1, 20:]).all()
    np.testing.assert_array_equal(ne[2], sc_n[2])
    assert np.isnan(ne[3, :3]).all()  # non-finite beta: not valid, NaN out
    np.testing.assert_array_equal(out["neutralize_few"]["out"][0], p["neutralize_few"]["sc"][0])

    # Drift floor: 1 + gross of the book held into the crash day is below 0.25.
    r = p["ntb_floor"]["r"]
    W_nl = p["hold_floor"]["w"]
    assert 1.0 + W_nl[CRASH_ROW] @ r[CRASH_ROW] < 0.25  # the hold's tranche set that day, and the rebal
    for case in ("ntb_floor", "partial_floor", "throttle_floor", "constraints_adv_floor"):
        w = out[case]["out"]
        assert 1.0 + w[CRASH_ROW] @ r[CRASH_ROW] < 0.25, case
    c = p["constraints_adv_floor"]
    unclipped = co.apply_portfolio_constraints(c["W"], max_single_w=None)
    assert not np.array_equal(out["constraints_adv_floor"]["out"], unclipped)  # the ADV clip binds
    assert (CRASH_ROW + 1) % p["rebal_floor"]["stride"] != 0  # the day after the crash drifts (no rebalance)

    # Throttle: the L1 budget binds on some day (the Duchi branch runs).
    thr = out["throttle"]["out"]
    W_tar = p["throttle"]["W_tar"]
    assert any(np.abs(np.nan_to_num(W_tar[t]) - co.drift(thr[t - 1], p["throttle"]["r"][t - 1])).sum() > 0.4
               for t in range(1, len(thr)))  # fmt: skip

    # Constraints: sector over + and -, the beta step (and its < 10 actives skip), ADV, each changes the result.
    c = p["constraints_full"]
    clipped = np.clip(np.nan_to_num(c["W"]), -c["max_single_w"], c["max_single_w"])
    nets = np.stack([clipped[:, _sectors(c) == s].sum(1) for s in np.unique(_sectors(c))])
    assert (nets > c["max_sector_net"]).any() and (nets < -c["max_sector_net"]).any()
    assert (np.abs(c["W"][7]) > 1e-10).sum() < 10
    full = out["constraints_full"]["out"]
    kw = {k: _scalar(c[k]) for k in ("max_single_w", "max_gross", "max_abs_beta", "max_sector_net", "max_adv_frac")}
    arrays = {"beta60_np": c["beta"], "sectors": _sectors(c), "adv20_np": c["adv"], "r1d_np": c["r"]}
    for off in ("max_sector_net", "max_abs_beta", "max_adv_frac"):
        alt = co.apply_portfolio_constraints(c["W"], **arrays, **{**kw, off: None})
        assert not np.array_equal(alt, full), off
    # 30 names x 0.05 cannot exceed gross 1.8, so the gross cap is pinned by constraints_none (no single-name clip).
    assert (np.abs(np.nan_to_num(p["constraints_none"]["W"])).sum(1) > p["constraints_none"]["max_gross"]).any()
    assert np.allclose(np.abs(out["constraints_none"]["out"]).sum(1).max(), p["constraints_none"]["max_gross"])

    # Ortho: ties order by pandas' sort; the per-experiment pass re-adds a dropped risk_t5 candidate.
    assert list(out["ortho_exp"]["out"]).count("risk_t5__a") == 1
    ret = pd.DataFrame(p["ortho_exp"]["ret"][:252], columns=[str(n) for n in p["ortho_exp"]["names"]])
    assert ret.corr().loc["risk_t5__a", "raw_t1__a"] >= co.ORTHO_CORR


def _hold_days() -> int:
    return int(yaml.safe_load(ORACLE_CONFIG.read_text())["portfolio"]["hold_days"])


@pytest.mark.parametrize("config_id", ["portfolio_wide", "portfolio_crafted"])
def test_24_candidate_weights_vs_oracle(qam_role_runs, oracle_portfolio, monkeypatch, config_id):
    """qam's 8 rules × 3 roles on qam's own PortfolioInputs: v27's cand_weights, bit for bit and in v27's layout."""
    rr = qam_role_runs(config_id)
    rr.env(monkeypatch)
    models = {role: rr.experiments[role] for role in PORTFOLIO_ROLES}
    inp = load_inputs(models, "raw_t1", PORTFOLIO_ROLES, role_targets=ROLE_TARGETS)
    suite = oracle_portfolio(config_id).suite
    names = json.loads((suite / "meta.json").read_text())["candidates"]
    assert names == [f"{role}__{rule}" for role in PORTFOLIO_ROLES for rule in co.RULES]
    with np.load(suite / "candidates.npz") as npz:
        for role in PORTFOLIO_ROLES:
            w8 = co.build_8_strategies_for_score(
                inp.scores[role], inp.ret1d, inp.sigma_prev, inp.beta_prev, hold_days=_hold_days()
            )
            assert tuple(w8) == co.RULES
            for rule, W in w8.items():
                cid = f"{role}__{rule}"
                oracle = npz[f"W.{cid}"]
                want = pd.DataFrame(oracle, index=inp.dates, columns=inp.sec_ids, copy=False)
                pd.testing.assert_frame_equal(W, want, check_exact=True, obj=cid)
                _assert_out(W.to_numpy(dtype=np.float64), oracle, cid)


@pytest.mark.parametrize("config_id", ["portfolio_wide", "portfolio_crafted"])
def test_ortho_subset_vs_oracle(oracle_portfolio, config_id):
    """select_orthogonal_subset on v27's net_df (built as RPS:139-141 builds it): v27's ortho_cols."""
    suite = oracle_portfolio(config_id).suite
    meta = json.loads((suite / "meta.json").read_text())
    dates = pd.read_pickle(suite / "bundle.pkl")["dates"]
    with np.load(suite / "candidates.npz") as npz:
        net = {c: pd.Series(npz[f"bt.{c}.net"], index=dates) for c in meta["candidates"]}
    net_df = pd.DataFrame({c: net[c] for c in meta["candidates"]}, index=dates)
    chosen = co.select_orthogonal_subset(net_df, PORTFOLIO_ROLES, warmup=252)
    assert chosen == meta["ortho_cols"]
    if config_id == "portfolio_wide":
        assert len(chosen) == 13  # Task 1: risk_t5 reuses train_wide, so 13 (not the research run's 12)
    assert all(any(c.startswith(f"{role}__") for c in chosen) for role in PORTFOLIO_ROLES)
