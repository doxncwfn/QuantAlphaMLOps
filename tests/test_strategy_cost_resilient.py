"""CostResilient vs v27's `run_cost_resilient` (notes-p3 §1.2, §7, §9.4): the signal library (22 panels), the 59
entries (W, schedule, 2 and 5 bp backtests), the ADMM empty book on the crafted setup (Review Focus 5) and the CR
tables tab01-tab07, built by qam from its own PortfolioInputs and compared bit for bit; the CR primitives (signals,
ADMMs, smooth G overlay, BetaNeu InvVol HOLD) on the crafted `units` cases; and the look-ahead check of the pillars
(Review Focus 3, §9.4)."""
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from qam.common.errors import ConfigError
from qam.common.types import Costs, Sleeve, StrategyResult
from qam.portfolio import construction as co
from qam.portfolio.inputs import load_inputs
from qam.portfolio.simulator import bind_costs
from qam.portfolio.strategies import cost_resilient as cr
from qam.portfolio.strategies.base import KNOWN_ROLE_TARGETS, Strategy
from qam.portfolio.strategies.cost_resilient import CostResilient
from tests.oracle.parity import BT_SERIES, PORTFOLIO_ROLES, assert_bitexact, portfolio_unit_cases, run_units
from tests.test_portfolio_construction import _assert_out, _frame, _kw, _sectors
from tests.test_strategy_v27_suite import changed_names, past_changes, perturbed_inputs

ORACLE_CONFIG = Path(__file__).resolve().parents[1] / "oracles" / "v27_a5ad0d9" / "config" / "v27.yaml"
CR_GROUPS = {
    "v27_Baseline": 6,
    "Pillar1_SignalSmoothing": 7,
    "Pillar2_RebalMechanics": 10,
    "Pillar3A_ADMM_L1_QP": 12,
    "Pillar3A_Ablation": 5,
    "Pillar3A_ADMM_Sleeve": 6,
    "Pillar3B_MethodG_Overlay": 6,
    "Pillar3C_CostAware_Ensemble": 7,
}  # notes §1.2: 6 baselines, P1 7, P2 10, P3A 23, P3B 6, P3C 7
# evaluate_and_save_all's frames (CRR:412-419) -> v27's file names.
TABLE_FILES = {
    "leaderboard": "tab02_master_leaderboard",
    "significance": "tab03_significance_vs_v27_baselines",
    "cost_grid": "tab04_cost_sensitivity_grid",
    "folds": "tab05_fold_stability_net2_and_net5",
    "ff6": "tab06_ff6_attribution_and_sectors",
    "ablation": "tab07_ablation_and_pareto_frontier",
}
FINALISTS = [
    "P3C_ENS_Cross_Hier_DualParadigm",
    "P3C_ENS_Cross_ERC_ADMM_F4",
    "P3C_ENS_ReturnOriented_150x",
    "P3C_ENS_UltraLowTurn_Sub10",
    "P3A_ADMM_Kal3_L1_4bp",
    "P3A_ADMM_All3Sm_L1_3bp",
]  # CRR:385-392, the exported weights


def _v27_cfg() -> dict:
    return yaml.safe_load(ORACLE_CONFIG.read_text())


def _strategy(cfg: dict) -> CostResilient:
    pf = cfg["portfolio"]
    return Strategy.load("cost_resilient", {}, warmup=pf["warmup_days"], purge=pf["purge_days"])


def _inputs(rr, cfg: dict):
    pf = cfg["portfolio"]
    with pytest.MonkeyPatch.context() as mp:
        rr.env(mp)
        inp = load_inputs(
            {role: rr.experiments[role] for role in PORTFOLIO_ROLES},
            CostResilient.BASE_ROLE,
            CostResilient.ROLES,
            role_targets=CostResilient.ROLE_TARGETS,
        )
    costs = Costs(
        cost_bps=pf["baseline_cost_bps"],
        book_size=pf["book_size"],
        borrow_ann=pf["short_borrow_ann"],
        impact_eta=pf["impact_coeff"],
    )
    return bind_costs(inp, costs)


@pytest.fixture(scope="module")
def built(qam_role_runs):
    """{config_id: (inp, CostResilientRun, StrategyResult)}, each run once per module."""
    cache: dict = {}

    def get(config_id: str):
        if config_id not in cache:
            cfg = _v27_cfg()
            inp = _inputs(qam_role_runs(config_id), cfg)
            strategy = _strategy(cfg)
            run = strategy.run(inp)
            cache[config_id] = (inp, run, strategy.result(run, inp))
        return cache[config_id]

    return get


def _layout(a: np.ndarray) -> tuple[bool, bool]:
    return a.flags.c_contiguous, a.flags.f_contiguous


def test_signals_vs_oracle(built, oracle_portfolio):
    """build_signal_library (CRS:124-170): the 22 panels, bit for bit and in v27's memory layout."""
    _, run, _ = built("portfolio_wide")
    want = pd.read_pickle(oracle_portfolio("portfolio_wide").cr / "signals.pkl")
    assert len(want) == 22
    assert list(run.signals) == list(want)
    for name, panel in want.items():
        pd.testing.assert_frame_equal(run.signals[name], panel, check_exact=True, obj=name)
        assert _layout(run.signals[name].to_numpy()) == _layout(panel.to_numpy()), name


@pytest.mark.parametrize("config_id", ["portfolio_wide", "portfolio_crafted"])
def test_59_entries_vs_oracle(built, oracle_portfolio, config_id):
    """The 59 entries in v27's order (6 baselines, P1-P3C): W (bits and layout), group, schedule, and the 13 series of
    the 2 and 5 bp backtests (`_eval_entry`, CRP:50-88)."""
    inp, run, res = built(config_id)
    out = oracle_portfolio(config_id).cr
    meta = json.loads((out / "meta.json").read_text())
    schedules = pd.read_pickle(out / "schedules.pkl")
    names = [e["name"] for e in meta["entries"]]
    assert len(names) == 59
    assert list(run.entries) == names == list(res.sleeves)
    groups = [e["group"] for e in meta["entries"]]
    assert {g: groups.count(g) for g in CR_GROUPS} == CR_GROUPS
    compared = []
    with np.load(out / "entries.npz") as npz:
        for e in meta["entries"]:
            name = e["name"]
            entry = run.entries[name]
            sleeve = res.sleeves[name]
            assert isinstance(sleeve, Sleeve) and sleeve is entry.sleeve
            assert sleeve.group == e["group"], name
            oracle = npz[f"W.{name}"]
            want = pd.DataFrame(oracle, index=inp.dates, columns=inp.sec_ids, copy=False)
            pd.testing.assert_frame_equal(sleeve.W, want, check_exact=True, obj=f"{name}.W")
            got = sleeve.W.to_numpy(dtype=np.float64)
            assert got.dtype == oracle.dtype and _layout(got) == _layout(oracle), f"{name}: W layout differs"
            if schedules[name] is None:
                assert sleeve.schedule is None, name
            else:
                pd.testing.assert_frame_equal(sleeve.schedule, schedules[name], check_exact=True, obj=f"{name}.sched")
            for key in ("bt2", "bt5"):
                bt = getattr(entry, key)
                assert tuple(bt) == BT_SERIES, name
                for series in BT_SERIES:
                    assert bt[series].index.equals(inp.dates)
                    assert_bitexact(bt[series].to_numpy(), npz[f"{key}.{name}.{series}"], f"{key}.{name}.{series}")
            compared.append(name)
    assert compared == names


def test_admm_empty_book_vs_oracle(built, oracle_portfolio):
    """Review Focus 5: on the crafted dates where risk_t5 scores fewer than 20 names, every ADMM sleeve on a signal
    built from z_r5 holds an empty book (CRO:223-224), as v27's does, and the next day drifts from 0."""
    inp, run, _ = built("portfolio_crafted")
    oracle = oracle_portfolio("portfolio_crafted")
    starved = pd.DatetimeIndex(oracle.crafted["starved"]["dates"])
    rows = [inp.dates.get_loc(d) for d in starved]
    assert all(np.isfinite(run.signals["z_r5"].iloc[t]).sum() < cr.ADMM_MIN_NAMES for t in rows)
    on_r5 = ["P3A_SLV_r5_L1_3bp", "P3A_SLV_r5_L1_5bp", "P3A_ADMM_All3Sm_L1_3bp", "P3A_ADMM_EW3_L1_4bp"]
    with np.load(oracle.cr / "entries.npz") as npz:
        for name in on_r5:
            W = run.entries[name].sleeve.W.to_numpy()
            assert_bitexact(W, npz[f"W.{name}"], name)
            for t in rows:
                assert (W[t] == 0).all(), (name, t)
                if t - 1 not in rows:  # not vacuous: a book was held the day before (two starved dates are adjacent)
                    assert np.abs(W[t - 1]).sum() > 0, (name, t)
    # The other sleeves keep their books on those dates (their signals have names).
    assert all(np.abs(run.entries["P3A_SLV_r1_L1_5bp"].sleeve.W.to_numpy()[t]).sum() > 0 for t in rows)


def _sort_by_strategy(df: pd.DataFrame) -> pd.DataFrame:
    return df.set_index("Strategy", drop=False).sort_index(kind="stable")


@pytest.mark.parametrize("config_id", ["portfolio_wide", "portfolio_crafted"])
def test_cr_tables_vs_oracle(built, oracle_portfolio, config_id):
    """tab01-tab07 (CRS:173-228, CRR:93-382): the rounded tables as v27 writes them, and the unrounded ones (v27's
    second call with `round` shadowed), compared keyed by Strategy (the unrounded leaderboard sorts on unrounded
    values); the finalists are v27's exported names."""
    inp, run, res = built(config_id)
    out = oracle_portfolio(config_id).cr
    frames = pd.read_pickle(out / "frames.pkl")
    tables = pd.read_pickle(out / "tables.pkl")

    sig_decay = res.extras["tab01_signal_persistence_and_decay"]
    pd.testing.assert_frame_equal(sig_decay, frames["sig_decay"], check_exact=True)
    pd.testing.assert_frame_equal(sig_decay, tables["tab01_signal_persistence_and_decay.csv"], check_exact=True)
    for key, file in TABLE_FILES.items():
        pd.testing.assert_frame_equal(res.extras[file], frames[key], check_exact=True, obj=file)
        pd.testing.assert_frame_equal(res.extras[file], tables[f"{file}.csv"], check_exact=True, obj=f"{file}.csv")

    unrounded = run.tables(inp, rnd=cr.keep)
    assert set(unrounded) == set(TABLE_FILES.values()) | {"tab01_signal_persistence_and_decay"}
    for key, file in TABLE_FILES.items():
        got, want = unrounded[file], frames["unrounded"][key]
        if key == "leaderboard":  # sorted on the unrounded Sharpes: compare row by row, keyed by Strategy
            got, want = _sort_by_strategy(got), _sort_by_strategy(want)
        pd.testing.assert_frame_equal(got, want, check_exact=True, obj=f"unrounded {file}")
    lb = frames["unrounded"]["leaderboard"]
    rounded_net2 = frames["leaderboard"].set_index("Strategy").loc[lb["Strategy"], "Net2_Sharpe"].to_numpy()
    assert (lb["Net2_Sharpe"].to_numpy() != rounded_net2).any()  # not vacuous: the unrounded values differ
    assert res.extras["finalists"] == FINALISTS
    assert len(res.extras["tab02_master_leaderboard"]) == 59


# t0 = warmup + 63 is a P3C and F re-optimization row (21 divides 63): a schedule decided at t0 that reads any return
# of row t0 or later is caught. t0 = warmup + 1 catches a drift that reads R[t] instead of R[t - 1]. t0 = warmup
# catches a warmup-window fit that reads row warmup.
LOOK_AHEAD_OFFSETS = (63, 1, 0)


@pytest.mark.parametrize("offset", LOOK_AHEAD_OFFSETS)
def test_look_ahead_pillars(built, offset):
    """Review Focus 3 (notes §9.4): returns changed from row t0 >= warmup on leave every entry's W and schedule
    unchanged on rows <= t0. Every CR entry is causal (its bases are named, not picked on the OOS period); P3C keeps
    v27's hard-coded 252-row warmup."""
    inp, run, res = built("portfolio_wide")
    cfg = _v27_cfg()
    t0 = cfg["portfolio"]["warmup_days"] + offset
    assert t0 < len(inp.dates) - 40
    other_run = _strategy(cfg).run(perturbed_inputs(inp, t0))
    other = StrategyResult({n: e.sleeve for n, e in other_run.entries.items()})
    assert list(other.sleeves) == list(res.sleeves)
    assert past_changes(res, other, t0) == []
    for name in run.signals:  # the signals read scores only
        assert run.signals[name].equals(other_run.signals[name]), name
    changed = changed_names(res, other)
    # Not vacuous: drifting books, the ADMM drifts and the walk-forward schedules see the new returns after t0.
    for name in (
        "P2_Buf10_25_NTB10bp",
        "P2_BetaNeu_InvVol_HOLD5",
        "P3A_ADMM_All3Sm_L1_3bp",
        "P3A_Abl_InsideVolTgt8_L1_3bp",
        "P3B_F4_ADMM_Proj_L1_10",
        "P3B_F4_G5_Sm_NTB8bp",
        "P3C_ENS_Cross_Hier_DualParadigm",
        "v27_F4_Hier_Dual1d5d",
        "v27_G_ScoreBest_G1",
    ):
        assert name in changed, name


def test_cost_resilient_declares_its_roles_and_takes_no_params():
    assert CostResilient.ROLES == PORTFOLIO_ROLES
    assert CostResilient.BASE_ROLE == "raw_t1"
    assert CostResilient.ROLE_TARGETS is KNOWN_ROLE_TARGETS
    s = Strategy.load("cost_resilient", {}, warmup=252, purge=6)
    assert (s.warmup, s.purge) == (252, 6)
    with pytest.raises(ConfigError, match=r"unexpected params \['hold_days'\]"):
        Strategy.load("cost_resilient", {"hold_days": 5}, warmup=252, purge=6)


def test_build_needs_simulate(built):
    inp, _, _ = built("portfolio_wide")
    with pytest.raises(ValueError, match="simulate"):
        _strategy(_v27_cfg()).build(dataclasses.replace(inp, simulate=None))


# --- the CR primitives on crafted inputs (Task 1's `units` cases plus the edges below) ---

CR_FNS = {
    "xs_zscore", "xs_rank", "causal_ema_panel", "causal_kalman_panel", "solve_admm_tail_l1",
    "solve_admm_turnover_projection", "apply_smooth_method_g_overlay", "build_betaneu_invvol_hold",
}  # fmt: skip
TASK1_CR_CASES = {
    "zscore", "xs_rank", "ema", "kalman", "kalman_fixed", "admm_tail", "admm_tail_vt", "admm_proj", "smooth_g",
    "smooth_g_ntb", "betaneu_hold",
}  # fmt: skip


def _qam_cr_unit(case: dict) -> dict:
    """qam's function for one CR units case, called as the driver calls v27's (`_pf_signals`, `_pf_cr_optimizers`)."""
    p = {k[len("pf_"):]: v for k, v in case.items() if k.startswith("pf_")}
    fn = str(p["fn"])
    if fn == "xs_zscore":
        return {"out": cr.xs_zscore(_frame(p, "df"), **_kw(p, "clip"))}
    if fn == "xs_rank":
        return {"out": cr.xs_rank(_frame(p, "df"))}
    if fn == "causal_ema_panel":
        return {"out": cr.causal_ema_panel(_frame(p, "df"), **_kw(p, "span"))}
    if fn == "causal_kalman_panel":
        return {"out": cr.causal_kalman_panel(_frame(p, "df"), **_kw(p, "q_ratio", "phi", "adaptive_phi"))}
    if fn == "solve_admm_tail_l1":
        kw = _kw(
            p, "tail_deadzone", "base_gross", "l1_cost_bps", "l2_cost", "ic_daily", "neutralize_sectors",
            "neutralize_vol", "neutralize_mom", "vol_target_ann", "vol_deadband", "dd_brake", "max_single_w",
            "max_gross", "max_adv_frac", "n_iter",
        )  # fmt: skip
        for src, dst in (("mom", "mom_np"), ("adv", "adv_np")):
            if src in p:
                kw[dst] = p[src]
        return {"out": cr.solve_admm_tail_l1(_frame(p, "sc"), p["sigma"], p["beta"], _sectors(p), p["r"], **kw)}
    if fn == "solve_admm_turnover_projection":
        kw = _kw(p, "l1_weight", "max_single_w", "max_gross", "max_adv_frac", "neutralize_sectors", "n_iter")
        if "adv" in p:
            kw["adv_np"] = p["adv"]
        return {"out": cr.solve_admm_turnover_projection(p["W_tar"], p["beta"], _sectors(p), p["r"], **kw)}
    if fn == "apply_smooth_method_g_overlay":
        kw = _kw(
            p, "vol_target", "scale_deadband", "scale_ema", "use_dd", "use_cvar", "max_single_w", "max_gross",
            "max_abs_beta", "max_sector_net", "max_adv_frac", "post_ntb",
        )  # fmt: skip
        return {"out": cr.apply_smooth_method_g_overlay(p["W0"], _sectors(p), p["r"], p["adv"], p["beta"], **kw)}
    if fn == "build_betaneu_invvol_hold":
        frames = [_frame(p, k) for k in ("sc", "beta_df", "sigma_df", "ret_df")]
        return {"out": co.build_betaneu_invvol_hold(*frames, **_kw(p, "hold_days", "q"))}
    raise KeyError(fn)


def cr_edge_cases() -> dict[str, dict[str, np.ndarray]]:
    """Branches Task 1's CR cases leave inert: the ADMM without sector or vol neutrality (a ones row, v27's BetaOnly
    ablation), the projection without sectors, a flat signal with no tail deadzone, and the smooth overlay with no
    smoothing (the raw scale) and no DD/CVaR/beta/sector/ADV steps."""
    rng = np.random.default_rng(909)
    cases: dict[str, dict[str, np.ndarray]] = {}

    def add(name: str, fn: str, **args) -> None:
        cases[name] = {"pf_fn": np.array(fn), **{f"pf_{k}": np.asarray(v) for k, v in args.items()}}

    T, N = 36, 32
    sectors = np.array(["Finance", "Tech", "Energy"])[np.arange(N) % 3]
    sc = rng.normal(size=(T, N))
    sc[rng.random((T, N)) < 0.05] = np.nan
    sc[10] = -0.3  # flat: holds the drift
    admm = {
        "sc": sc, "sigma": np.abs(rng.normal(0.02, 0.008, (T, N))), "beta": rng.normal(1.0, 0.3, (T, N)),
        "sectors": sectors, "r": rng.normal(0.0, 0.01, (T, N)), "adv": np.exp(rng.normal(17.0, 1.0, (T, N))),
    }  # fmt: skip
    add("admm_beta_only", "solve_admm_tail_l1", **admm, neutralize_sectors=False, neutralize_vol=False,
        l1_cost_bps=3.0)  # fmt: skip
    add("admm_no_adv", "solve_admm_tail_l1", **{k: v for k, v in admm.items() if k != "adv"}, tail_deadzone=0.0,
        vol_target_ann=0.10)  # fmt: skip
    W_tar = rng.normal(0.0, 0.02, (T, N))
    add("admm_proj_nosec", "solve_admm_turnover_projection", W_tar=W_tar, beta=admm["beta"], sectors=sectors,
        r=admm["r"], neutralize_sectors=False, l1_weight=0.001)  # fmt: skip
    TG = 80
    add("smooth_g_raw", "apply_smooth_method_g_overlay", W0=rng.normal(0.0, 0.03, (TG, N)),
        r=rng.normal(0.0, 0.012, (TG, N)), adv=np.exp(rng.normal(17.0, 1.0, (TG, N))),
        beta=rng.normal(1.0, 0.3, (TG, N)), sectors=sectors, scale_deadband=0.0, scale_ema=1.0, use_dd=False,
        use_cvar=False, post_ntb=0.002,
        none=np.array(["max_abs_beta", "max_sector_net", "max_adv_frac"]))  # fmt: skip
    return cases


@pytest.fixture(scope="module")
def cr_units(tmp_path_factory):
    task1 = {k: v for k, v in portfolio_unit_cases().items() if str(v["pf_fn"]) in CR_FNS}
    assert set(task1) == TASK1_CR_CASES
    cases = {**task1, **cr_edge_cases()}
    return cases, run_units(cases, workdir=tmp_path_factory.mktemp("cr_units"))


def test_cr_units_vs_oracle(cr_units):
    cases, out = cr_units
    for name, case in cases.items():
        ours = _qam_cr_unit(case)
        assert set(ours) == set(out[name]), name
        for key, value in ours.items():
            _assert_out(value, out[name][key], f"{name}.{key}")


def test_cr_units_reach_their_branches(cr_units):
    cases, out = cr_units
    p = {k: {a[len("pf_"):]: v for a, v in c.items() if a.startswith("pf_")} for k, c in cases.items()}
    # Signals: the gap rows reset the EMA (the first row after it is the raw value).
    ema, sig = out["ema"]["out"], p["ema"]["df"]
    ok = np.isfinite(sig[23])
    np.testing.assert_array_equal(ema[23, ok], sig[23, ok])
    # Kalman: fewer than 30 common names leave the adaptive phi as it was (the fixed run differs from it).
    assert np.isfinite(p["kalman"]["df"][40:60]).all(axis=0).sum() < 30
    # ADMM: < 20 finite names -> empty book; flat -> the drift; < 15 actives in the projection -> empty book.
    tail = out["admm_tail"]["out"]
    few, flat = (int(cases["admm_tail"][k]) for k in ("meta_few_row", "meta_flat_row"))
    assert (tail[few] == 0).all() and np.abs(tail[few - 1]).sum() > 0
    r = p["admm_tail"]["r"]
    np.testing.assert_array_equal(tail[flat], co.drift(tail[flat - 1], r[flat - 1]))
    assert (out["admm_proj"]["out"][1] == 0).all()
    # The edge cases differ from their default-branch twins.
    assert not np.array_equal(out["admm_beta_only"]["out"], out["admm_no_adv"]["out"])
    raw = out["smooth_g_raw"]["out"]
    assert np.isfinite(raw).all() and np.abs(raw).sum() > 0
