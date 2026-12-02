"""performance.py vs v27's backtest/metrics.py (BM), backtest/statistics.py (BS), `newey_west_ols` (FE) and Hiếu's
notebook `brain_stats` (notes-p3 §6, §8): Task 1's crafted `units` cases plus the edge cases below, every
leaderboard row of `portfolio_wide` (unrounded and rounded) and the evaluate tables, bit for bit."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
import yaml
from polars.testing import assert_frame_equal as pl_assert_frame_equal

from qam.portfolio import performance as pf
from qam.portfolio.inputs import load_inputs
from qam.portfolio.simulator import simulate
from tests.oracle.parity import PORTFOLIO_ROLES, ROLE_TARGETS, assert_bitexact, portfolio_unit_cases, run_units

STATS_FNS = {
    "lo_hac_sharpe", "compounded_dd_episodes", "compute_legacy_brain_stats", "ledoit_wolf_sharpe_test",
    "circular_block_bootstrap", "newey_west_ols",
}  # fmt: skip
ORACLE_CONFIG = Path(__file__).resolve().parents[1] / "oracles" / "v27_a5ad0d9" / "config" / "v27.yaml"
TASK1_CASES = {"hac", "hac_short", "dd", "brain", "lw_test", "bootstrap", "nw_ols", "hieu_portfolio"}


# --- the driver's input conventions (tests/oracle/driver.py, `_pf_*`), so both sides build the same objects ---


def _params(case: dict) -> dict:
    return {k[len("pf_"):]: v for k, v in case.items() if k.startswith("pf_")}


def _kw(p: dict, *names: str) -> dict:
    return {n: np.asarray(p[n]).item() for n in names if n in p}


def _index(p: dict, T: int) -> pd.DatetimeIndex:
    if "dates" in p:
        return pd.DatetimeIndex(np.asarray(p["dates"]).astype("datetime64[ns]"))
    return pd.date_range("2017-01-02", periods=T, freq="B")


def _series(p: dict, key: str) -> pd.Series:
    return pd.Series(p[key], index=_index(p, len(p[key])))


def _flatten(name: str, value, out: dict) -> None:
    """As the driver's _pf_flatten: dicts as `<name>.<key>`, tuples as `<name>.<i>`, scalars as 0-d arrays."""
    if isinstance(value, dict):
        for key, v in value.items():
            _flatten(f"{name}.{key}", v, out)
    elif isinstance(value, tuple):
        for i, v in enumerate(value):
            _flatten(f"{name}.{i}", v, out)
    else:
        out[name] = np.asarray(value)


def _qam_stats(p: dict):
    fn = str(p["fn"])
    if fn == "lo_hac_sharpe":
        return pf.lo_hac_sharpe(_series(p, "r"), **_kw(p, "ann_days", "max_lag"))
    if fn == "compounded_dd_episodes":
        return pf.compounded_dd_episodes(_series(p, "r"))
    if fn == "compute_legacy_brain_stats":
        bt = {"gross": _series(p, "gross"), "traded": _series(p, "traded")}
        return pf.compute_legacy_brain_stats(bt, **_kw(p, "cost_bps", "ann_days"))
    if fn == "ledoit_wolf_sharpe_test":
        return pf.ledoit_wolf_sharpe_test(p["a"], p["b"], **_kw(p, "max_lag", "ann_days"))
    if fn == "circular_block_bootstrap":
        return pf.circular_block_bootstrap(p["r"], **_kw(p, "n_boot", "block_len", "seed", "ann_days"))
    if fn == "newey_west_ols":
        return pf.newey_west_ols(p["y"], p["X"], **_kw(p, "max_lag"))
    raise KeyError(fn)


# --- edge cases on top of Task 1's (each pins a branch or a default Task 1's inputs leave out) ---


def edge_cases() -> dict[str, dict[str, np.ndarray]]:
    rng = np.random.default_rng(6060)
    cases: dict[str, dict[str, np.ndarray]] = {}

    def add(name: str, fn: str, **args) -> None:
        cases[name] = {"pf_fn": np.array(fn), **{f"pf_{k}": np.asarray(v) for k, v in args.items()}}

    pnl = rng.normal(3e-4, 0.01, 260)
    pnl_nan = pnl.copy()
    pnl_nan[[3, 50, 51, 200]] = np.nan
    add("hac_flat", "lo_hac_sharpe", r=np.full(40, 1e-3))  # sd < 1e-12: 0
    add("hac_n20", "lo_hac_sharpe", r=pnl[:20])  # exactly 20 observations: computed
    add("hac_nan_kw", "lo_hac_sharpe", r=pnl_nan, ann_days=260.0, max_lag=3)  # NaN dropped
    add("dd_up", "compounded_dd_episodes", r=np.abs(pnl))  # never underwater: no episode
    crash = pnl_nan.copy()
    crash[100], crash[101] = -1.4, 6.0  # outside the [-0.95, 5] clip
    crash[-30:] = -0.01  # still underwater at the end
    add("dd_clip_open", "compounded_dd_episodes", r=crash)
    add("brain_kw", "compute_legacy_brain_stats", gross=pnl_nan, traded=np.abs(rng.normal(0.05, 0.02, 260)),
        cost_bps=5.0, ann_days=250.0)  # fmt: skip
    add("brain_flat_turn", "compute_legacy_brain_stats", gross=pnl, traded=np.full(260, 0.1))  # turnover < 0.125
    add("lw_lag", "ledoit_wolf_sharpe_test", a=pnl, b=rng.normal(1e-4, 0.012, 260), max_lag=2, ann_days=260.0)
    add("lw_flat", "ledoit_wolf_sharpe_test", a=pnl, b=np.full(260, 2e-4))  # var_b floored at 1e-16
    # The bootstrap with v27's defaults (1000 draws, block 21, seed 42): n not a multiple of 21, n < 21, and others.
    add("boot_default", "circular_block_bootstrap", r=pnl)
    add("boot_short", "circular_block_bootstrap", r=pnl[:15])
    add("boot_kw", "circular_block_bootstrap", r=pnl, n_boot=300, block_len=10, seed=7, ann_days=250.0)
    X = np.column_stack([np.ones(260), rng.normal(size=(260, 2)), np.zeros(260), rng.normal(size=260)])
    add("nw_default", "newey_west_ols", y=pnl, X=X)
    add("nw_lag0", "newey_west_ols", y=pnl, X=X[:, :3], max_lag=0)
    return cases


CASES = {
    **{k: v for k, v in portfolio_unit_cases().items() if str(v["pf_fn"]) in STATS_FNS | {"hieu_portfolio"}},
    **edge_cases(),
}


@pytest.fixture(scope="module")
def units(tmp_path_factory):
    assert TASK1_CASES <= set(CASES)
    return run_units(CASES, workdir=tmp_path_factory.mktemp("performance_units"))


def _check_stats(names, units) -> None:
    for name in names:
        ours: dict = {}
        _flatten("out", _qam_stats(_params(CASES[name])), ours)
        assert set(ours) == set(units[name]), name
        for key, value in ours.items():
            assert_bitexact(value, units[name][key], f"{name}.{key}")


def test_stats_units_vs_oracle(units):
    names = [k for k, v in CASES.items() if str(v["pf_fn"]) in STATS_FNS]
    _check_stats(names, units)
    # The branches are reached (the parity is not vacuous).
    assert units["hac_short"]["out"] == 0.0 and units["hac_flat"]["out"] == 0.0 and units["hac_n20"]["out"] != 0.0
    assert units["dd_up"]["out.MaxDD_Dur(d)"] == 0.0 and units["dd_up"]["out.Comp_MaxDD(%)"] == 0.0
    open_dd = units["dd_clip_open"]
    assert open_dd["out.Comp_MaxDD(%)"] > 90.0 and open_dd["out.MaxDD_Dur(d)"] >= 30.0
    assert units["nw_ols"]["out.beta"][-1] == 0.0 and units["nw_default"]["out.beta"][3] == 0.0  # zero FF6 column
    assert "out.Legacy_NetSh@5bps" in units["brain_kw"] and "out.Legacy_NetSh@2bps" in units["brain"]


def test_brain_stats_hieu_vs_notebook(units):
    """brain_stats_hieu on the notebook reference's own PnL and traded series (Hiếu's run_portfolio is Task 10's):
    the whole-period stats and the per-year table, bit for bit."""
    p = _params(CASES["hieu_portfolio"])
    out = units["hieu_portfolio"]
    dates = _index(p, len(p["w"]))
    w = pd.DataFrame(p["w"], index=dates)
    pnl, traded = pd.Series(out["pnl"], index=dates), pd.Series(out["traded_brain"], index=dates)
    agg, yearly = pf.brain_stats_hieu(w, pnl, traded)
    assert {f"agg.{k}" for k in agg} == {k for k in out if k.startswith("agg.")}
    for key, value in agg.items():
        assert_bitexact(np.asarray(value), out[f"agg.{key}"], f"agg.{key}")
    assert_bitexact(yearly.to_numpy(dtype=np.float64), out["yearly"], "yearly")
    assert_bitexact(yearly.index.to_numpy(dtype=np.int64), out["yearly_index"], "yearly_index")
    assert list(yearly.columns) == out["yearly_columns"].tolist() and yearly.index.name == "Year"
    assert len(yearly) == 2  # the case spans two calendar years


# --- portfolio_wide: every leaderboard row and the evaluate tables (BS:92-348) ---


@pytest.fixture(scope="module")
def wide(qam_role_runs, oracle_portfolio):
    """qam's PortfolioInputs, the oracle's entries (W, bt, schedule, group) in v27's order, and its dumps."""
    rr = qam_role_runs("portfolio_wide")
    with pytest.MonkeyPatch.context() as mp:
        rr.env(mp)
        models = {role: rr.experiments[role] for role in PORTFOLIO_ROLES}
        inp = load_inputs(models, "raw_t1", PORTFOLIO_ROLES, role_targets=ROLE_TARGETS)
    suite = oracle_portfolio("portfolio_wide").suite
    meta = json.loads((suite / "meta.json").read_text())
    schedules = pd.read_pickle(suite / "schedules.pkl")
    entries: dict[str, dict] = {}
    for npz_name, groups in (
        ("candidates.npz", {c: "Individual_v7" for c in meta["candidates"]}),
        ("ensembles.npz", {e["name"]: e["group"] for e in meta["ensembles"]}),
    ):
        with np.load(suite / npz_name) as npz:
            for name, group in groups.items():
                prefix = f"bt.{name}."
                bt = {k[len(prefix):]: pd.Series(npz[k], index=inp.dates) for k in npz.files if k.startswith(prefix)}
                entries[name] = {"W": npz[f"W.{name}"], "bt": bt, "group": group, "schedule": schedules.get(name)}
    return {
        "inp": inp,
        "meta": meta,
        "entries": entries,
        "frames": pd.read_pickle(suite / "frames.pkl"),
        "tables": pd.read_pickle(suite / "tables.pkl"),
        "pf": yaml.safe_load(ORACLE_CONFIG.read_text())["portfolio"],
    }


def _assert_rows(ours: list[dict], want: pd.DataFrame, what: str) -> None:
    got = pd.DataFrame(ours)
    pd.testing.assert_frame_equal(got, want, check_exact=True, obj=what)
    for col in got.columns:
        if got[col].dtype.kind == "f":
            assert_bitexact(got[col].to_numpy(), want[col].to_numpy(), f"{what}.{col}")


def test_full_metrics_rows_vs_oracle(wide):
    """Every compute_full_metrics_row of v27's evaluate (24 candidates, the benchmark, the 87 ensembles), in call
    order: unrounded (v27 rerun with `round` shadowed) and rounded, then the sorted leaderboard."""
    inp, meta, entries, frames = wide["inp"], wide["meta"], wide["entries"], wide["frames"]
    warmup, cost = int(wide["pf"]["warmup_days"]), float(wide["pf"]["baseline_cost_bps"])
    cands = {c: entries[c]["bt"] for c in meta["candidates"]}
    best_id, best_ret = pf.best_individual(cands, warmup)
    assert best_id == meta["eval"]["best_ind_id"]
    order = [*meta["candidates"], pf.BENCH_NAME, *(e["name"] for e in meta["ensembles"])]
    rows = []
    for name in order:
        if name == pf.BENCH_NAME:
            args = (pf.BENCH_GROUP, pf.benchmark_bt(inp), None, None)
        else:
            e = entries[name]
            args = (e["group"], e["bt"], e["W"], e["schedule"])
        rows.append(pf.full_metrics_row(name, *args, inp, best_ret, warmup, pf.ANN_DAYS, cost))
    assert len(rows) == 112
    _assert_rows(rows, frames["metrics_rows_unrounded"], "unrounded")
    rounded = [pf.round_metrics_row(r) for r in rows]
    _assert_rows(rounded, frames["metrics_rows_rounded"], "rounded")
    pd.testing.assert_frame_equal(pf.leaderboard_frame(rounded), frames["leaderboard"], check_exact=True)
    # Every branch of the row is exercised: no weights (benchmark), weights without and with a schedule.
    unrounded = frames["metrics_rows_unrounded"].set_index("Strategy")
    assert np.isnan(unrounded.loc[pf.BENCH_NAME, "EffN_Stock"]) and unrounded["Alloc_TO_Ann(%)"].gt(0).any()


def _oos_net(wide, name: str, warmup: int) -> np.ndarray:
    return wide["entries"][name]["bt"]["net"].iloc[warmup:].to_numpy(dtype=np.float64)


def test_bootstrap_stream_vs_oracle(units, wide):
    """The bootstrap draws v27's stream: the default 1000 × block 21 × seed 42 units cases, and the significance
    table (Ledoit-Wolf + bootstrap on each top name's OOS net) of portfolio_wide."""
    _check_stats([k for k in CASES if str(CASES[k]["pf_fn"]) == "circular_block_bootstrap"], units)
    assert {"boot_default", "boot_short", "boot_kw", "bootstrap"} <= set(CASES)
    # Another seed gives other intervals: the seed reaches the generator.
    other = pf.circular_block_bootstrap(_params(CASES["boot_default"])["r"], seed=43)
    assert other["Sh_CI_Lo"] != units["boot_default"]["out.Sh_CI_Lo"]
    warmup = int(wide["pf"]["warmup_days"])
    sig = wide["frames"]["sig"]
    ew24 = _oos_net(wide, "A1_EW_All24", warmup)
    best = _oos_net(wide, wide["meta"]["eval"]["best_ind_id"], warmup)
    rows = [
        pf.significance_row(nm, wide["entries"][nm]["group"], _oos_net(wide, nm, warmup), ew24, best)
        for nm in sig["Strategy"]
    ]
    assert len(rows) >= 6
    _assert_rows(rows, sig, "sig")


def test_evaluate_tables_vs_oracle(wide):
    """The shared row builders of the other tab08 tables on v27's top names: cost grid (qam's simulate on the
    oracle W), fold stability, FF6 attribution, sector exposure and the allocation summary."""
    inp, entries, frames, tables, cfg = wide["inp"], wide["entries"], wide["frames"], wide["tables"], wide["pf"]
    warmup = int(cfg["warmup_days"])
    top = list(frames["sig"]["Strategy"])
    costs = {"book_size": cfg["book_size"], "borrow_ann": cfg["short_borrow_ann"], "impact_eta": cfg["impact_coeff"]}
    cost_rows, fold_rows, ff_rows, sec_rows = [], [], [], []
    for nm in top:
        e = entries[nm]
        W = pd.DataFrame(e["W"], index=inp.dates, columns=inp.sec_ids, copy=False)
        bts = {bps: simulate(W, inp, cost_bps=bps, **costs) for bps in cfg["cost_grid_bps"]}
        cost_rows.append(pf.cost_sensitivity_row(nm, e["group"], bts, warmup, v27_labels=True))
        fold_rows.append(pf.fold_stability_row(nm, e["bt"]["net"], inp.folds, warmup))
        ff_rows.append(pf.ff6_attribution_row(nm, e["bt"]["net"], inp.ff6, warmup))
        sec_rows.append(pf.sector_exposure_row(nm, e["W"], inp.sectors, warmup))
    _assert_rows(cost_rows, frames["cost"], "cost")
    _assert_rows(fold_rows, frames["folds"], "folds")
    _assert_rows(ff_rows, frames["ff6"], "ff6")
    pl_assert_frame_equal(pl.DataFrame(sec_rows), tables["tab08_sector_exposure.csv"], check_exact=True)
    alloc = [
        row
        for e in wide["meta"]["ensembles"]
        for row in pf.allocation_summary_rows(e["name"], entries[e["name"]]["schedule"], warmup)
    ]
    assert alloc
    pl_assert_frame_equal(pl.DataFrame(alloc), tables["tab08_allocation_weights_summary.csv"], check_exact=True)
    # The FF6 regression runs on a non-zero rf (net - rf is the excess return).
    assert (inp.ff6["rf"].iloc[warmup:] != 0).any()


def _grid_bts(grid: tuple[float, ...]) -> dict[float, dict[str, pd.Series]]:
    """Distinct net and all-in series per cost, so a column holding another cost's Sharpe shows."""
    idx = pd.date_range("2020-01-01", periods=40, freq="B")
    rng = np.random.default_rng(11)
    return {
        bps: {
            "net": pd.Series(rng.normal(0.001, 0.01, 40), index=idx),
            "net_allin": pd.Series(rng.normal(0.0, 0.01, 40), index=idx),
        }
        for bps in grid
    }


def test_cost_labels_v27_and_qam():
    """v27's run_portfolio_suite labels a grid cost `int(bps)` (statistics.py:253), kept where a v27 table is
    reproduced; qam's own tables use v27 CR's tab04 tag (reporting.py:284), so 7.5 bps is `Sh_7.5bps` and 2.0 and
    2.5 get one column each. A grid whose labels collide is refused instead of overwriting a column."""
    grid = (0.0, 2.0, 2.5, 5.0, 7.5)
    bts = _grid_bts(grid)
    row = pf.cost_sensitivity_row("s", "g", bts, 10, v27_labels=False)
    sh = {k: v for k, v in row.items() if k.startswith("Sh_")}
    assert list(sh) == ["Sh_0bps", "Sh_2bps", "Sh_2.5bps", "Sh_5bps", "Sh_7.5bps"]
    for bps, key in zip(grid, sh, strict=True):
        assert sh[key] == round(pf.sharpe(bts[bps]["net"].iloc[10:]), 3), key
    # The all-in Sharpe at exactly 2 and 5 bps; 2.5 bps does not overwrite the 2 bps one.
    assert [k for k in row if k.startswith("AllInSh_")] == ["AllInSh_2bps", "AllInSh_5bps"]
    assert row["AllInSh_2bps"] == round(pf.sharpe(bts[2.0]["net_allin"].iloc[10:]), 3)

    v27 = pf.cost_sensitivity_row("s", "g", _grid_bts((0.0, 2.0, 5.0, 7.5)), 10, v27_labels=True)
    assert [k for k in v27 if k.startswith("Sh_")] == ["Sh_0bps", "Sh_2bps", "Sh_5bps", "Sh_7bps"]  # v27's own names

    with pytest.raises(ValueError, match=r"Sh_2bps"):
        pf.cost_sensitivity_row("s", "g", bts, 10, v27_labels=True)  # int(2.5) == int(2.0)
    with pytest.raises(ValueError, match=r"Sh_2.2bps"):
        pf.cost_sensitivity_row("s", "g", _grid_bts((2.2, 2.24)), 10, v27_labels=False)
    assert pf.cost_labels((0.0, 2.0, 7.5), v27_labels=False) == ["0", "2", "7.5"]
    assert pf.cost_labels((0.0, 2.0, 7.5), v27_labels=True) == ["0", "2", "7"]
