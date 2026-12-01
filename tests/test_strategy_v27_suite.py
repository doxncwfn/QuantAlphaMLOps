"""V27Suite vs v27's `run_portfolio_suite` (notes-p3 §1.1 steps 3, 6-11; §3; §4.1-4.4): the 24 candidates, the
orthogonal core, Methods A, B, D, E and F, the persistence precheck, the 4 picks, the G overlays, the flagship and the
ablations built by qam from its own PortfolioInputs, every W, group and schedule bit for bit and in v27's memory
layout; and the look-ahead check of Review Focus 3 (§9.4) on the causal sleeves, the OOS-selected ones excluded and
flagged."""
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from qam.common.errors import ConfigError
from qam.common.types import Costs, Sleeve, StrategyResult
from qam.portfolio.inputs import load_inputs
from qam.portfolio.simulator import bind_costs
from qam.portfolio.strategies.base import KNOWN_ROLE_TARGETS, Strategy
from qam.portfolio.strategies.v27_suite import (
    LAMBDA_GRID,
    LAMBDA_REFIT,
    OVERLAY_KEYS,
    V27Suite,
    walk_forward_lambda,
)
from tests.oracle.parity import PORTFOLIO_ROLES, ROLE_TARGETS

ORACLE_CONFIG = Path(__file__).resolve().parents[1] / "oracles" / "v27_a5ad0d9" / "config" / "v27.yaml"
CANDIDATE_GROUP = "Individual_v7"
G_TAGS = (
    "G0_Base",
    "G1_VolTgt09",
    "G2_VolTgt09_Gross18",
    "G3_VolTgt09_DDScale",
    "G4_VolTgt09_DD_CVaRCap",
    "G5_FullConstrainedOverlay",
)
G_PREFIXES = ("G_HierBest", "G_ERCOrtho", "G_ScoreBest", "G_DynBest")  # RPS:207-212, in v27's order
# The G bases picked by OOS Sharpe (RPS:199-202; notes §4.4); G_ERCOrtho's base is D2_ExpERC_LW_Ortho by name.
OOS_PREFIXES = ("G_HierBest", "G_ScoreBest", "G_DynBest")


def _v27_cfg() -> dict:
    return yaml.safe_load(ORACLE_CONFIG.read_text())  # the synth overrides leave portfolio/risk alone


def _overlay(cfg: dict) -> dict:
    """v27's `risk:` section (RiskOverlayConfig) as `strategy.params.overlay`; dd_threshold is dead in v27."""
    risk = cfg["risk"]
    return {
        "target_vol": risk["target_vol"],
        "vol_scale": {"min": risk["vol_scale_min"], "max": risk["vol_scale_max"]},
        **{k: risk[k] for k in ("max_gross", "max_single_w", "max_abs_beta", "max_sector_net", "max_adv_frac")},
    }


def _suite(cfg: dict) -> V27Suite:
    pf = cfg["portfolio"]
    return Strategy.load(
        "v27_suite",
        {"hold_days": pf["hold_days"], "overlay": _overlay(cfg)},
        warmup=pf["warmup_days"],
        purge=pf["purge_days"],
    )


def _inputs(rr, cfg: dict):
    pf = cfg["portfolio"]
    with pytest.MonkeyPatch.context() as mp:
        rr.env(mp)
        inp = load_inputs(
            {role: rr.experiments[role] for role in PORTFOLIO_ROLES},
            V27Suite.BASE_ROLE,
            V27Suite.ROLES,
            role_targets=V27Suite.ROLE_TARGETS,
        )
    # What the Simulator will bind (Task 11): v27's YAML costs.
    costs = Costs(
        cost_bps=pf["baseline_cost_bps"],
        book_size=pf["book_size"],
        borrow_ann=pf["short_borrow_ann"],
        impact_eta=pf["impact_coeff"],
    )
    return bind_costs(inp, costs)


@pytest.fixture(scope="module")
def built(qam_role_runs):
    """{config_id: (inp, StrategyResult)}, each built once per module."""
    cache: dict = {}

    def get(config_id: str):
        if config_id not in cache:
            cfg = _v27_cfg()
            inp = _inputs(qam_role_runs(config_id), cfg)
            cache[config_id] = (inp, _suite(cfg).build(inp))
        return cache[config_id]

    return get


def _layout(a: np.ndarray) -> tuple[bool, bool]:
    return a.flags.c_contiguous, a.flags.f_contiguous


@pytest.mark.parametrize("config_id", ["portfolio_wide", "portfolio_crafted"])
def test_all_87_ensembles_vs_oracle(built, oracle_portfolio, config_id):
    inp, res = built(config_id)
    assert isinstance(res, StrategyResult)
    suite = oracle_portfolio(config_id).suite
    meta = json.loads((suite / "meta.json").read_text())
    schedules = pd.read_pickle(suite / "schedules.pkl")
    want_groups = {c: CANDIDATE_GROUP for c in meta["candidates"]}
    want_groups.update({e["name"]: e["group"] for e in meta["ensembles"]})
    # Same entries, in v27's order: candidates, then A, B, D, E, F, G as RPS:184-217 builds them.
    assert list(res.sleeves) == list(want_groups)
    assert len(meta["candidates"]) == 24
    if config_id == "portfolio_wide":
        groups = list(want_groups.values())[24:]
        assert len(groups) == 87
        assert sum(g.startswith("Method_A") for g in groups) == 16
        assert groups.count("Method_B_ScoreBlend") == 20
        assert sum(g.startswith("Method_D") for g in groups) == 16
        assert groups.count("Method_E_Dynamic") == 7
        assert groups.count("Method_F_Hierarchical") == 4
        assert groups.count("Method_G_RiskOverlay") == 24
    assert res.extras["ortho_cols"] == meta["ortho_cols"]
    pd.testing.assert_frame_equal(
        res.extras["tab05_methodB_score_vs_construction_decomposition"],
        pd.read_pickle(suite / "frames.pkl")["method_b_table"],
        check_exact=True,
    )

    compared = []
    for npz_name, names in (("candidates.npz", meta["candidates"]), ("ensembles.npz", list(want_groups)[24:])):
        with np.load(suite / npz_name) as npz:
            for name in names:  # a missing oracle key raises KeyError
                sleeve = res.sleeves[name]
                assert isinstance(sleeve, Sleeve)
                assert sleeve.group == want_groups[name], name
                oracle = npz[f"W.{name}"]
                want = pd.DataFrame(oracle, index=inp.dates, columns=inp.sec_ids, copy=False)
                pd.testing.assert_frame_equal(sleeve.W, want, check_exact=True, obj=f"{name}.W")
                got = sleeve.W.to_numpy(dtype=np.float64)
                assert got.dtype == oracle.dtype and _layout(got) == _layout(oracle), f"{name}: W layout differs"
                want_sched = None if name in meta["candidates"] else schedules[name]
                if want_sched is None:
                    assert sleeve.schedule is None, name
                else:
                    pd.testing.assert_frame_equal(sleeve.schedule, want_sched, check_exact=True, obj=f"{name}.sched")
                    assert _layout(sleeve.schedule.to_numpy()) == _layout(want_sched.to_numpy()), name
                compared.append(name)
    assert compared == list(res.sleeves)


@pytest.mark.parametrize("config_id", ["portfolio_wide", "portfolio_crafted"])
def test_picks_vs_oracle(built, oracle_portfolio, config_id):
    """The 4 G bases (f_best, d_ortho, b_best, e_best by OOS Sharpe, RPS:195-202) and the flagship, by name; the G
    sleeves on the three OOS picks (so the flagship) are flagged oos_selected (plan Q2, notes §4.4)."""
    _, res = built(config_id)
    meta = json.loads((oracle_portfolio(config_id).suite / "meta.json").read_text())
    assert res.extras["picks"] == meta["picks"]
    assert list(res.extras["picks"]) == list(G_PREFIXES)
    assert res.extras["picks"]["G_ERCOrtho"] == "D2_ExpERC_LW_Ortho"
    assert res.extras["flagship"] == meta["flagship"] == "G_HierBest_G5_FullConstrainedOverlay"
    want_flagged = [f"{p}_{tag}" for p in G_PREFIXES if p in OOS_PREFIXES for tag in G_TAGS]
    assert list(res.extras["oos_selected"]) == want_flagged
    assert res.extras["flagship"] in res.extras["oos_selected"]
    g_names = [n for n, s in res.sleeves.items() if s.group == "Method_G_RiskOverlay"]
    assert g_names == [f"{p}_{tag}" for p in G_PREFIXES for tag in G_TAGS]
    for prefix, base in res.extras["picks"].items():
        for tag in G_TAGS:  # a G entry reports its base's schedule (MG:90)
            assert res.sleeves[f"{prefix}_{tag}"].schedule is res.sleeves[base].schedule


@pytest.mark.parametrize("config_id", ["portfolio_wide", "portfolio_crafted"])
def test_ablations_vs_oracle(built, oracle_portfolio, config_id):
    """tab10_ablation_study (AB:20-114, run on the flagship) and tab05_dynamic_persistence_precheck (RPS:189-191);
    v27 rounds both itself, so they are compared as v27 returns and writes them."""
    _, res = built(config_id)
    suite = oracle_portfolio(config_id).suite
    abl = res.extras["tab10_ablation_study"]
    pd.testing.assert_frame_equal(abl, pd.read_pickle(suite / "frames.pkl")["ablation"], check_exact=True)
    assert len(abl) == 10 and abl["Ablation"].iloc[-1] == "Final_Flagship_Full"
    tables = pd.read_pickle(suite / "tables.pkl")
    pd.testing.assert_frame_equal(abl, tables["tab10_ablation_study.csv"], check_exact=True)
    pre = res.extras["tab05_dynamic_persistence_precheck"]
    pd.testing.assert_frame_equal(pre, tables["tab05_dynamic_persistence_precheck.csv"], check_exact=True)
    assert len(pre) == 8


# t0 = warmup + 63 is a Method B λ refit and a D/E/F rebalance (21 divides 63): a schedule decided at t0 that reads
# any return of row t0 or later is caught. t0 = warmup + 1 catches a drift that reads R[t] instead of R[t - 1].
# t0 = warmup catches a warmup-window pick (the ortho core, A8's pair, a first fit) that reads row warmup.
LOOK_AHEAD_OFFSETS = (63, 1, 0)


def perturbed_inputs(inp, t0: int):
    """`inp` with every return from row t0 on changed (NaN stays NaN), the panel's memory layout kept: a layout change
    alone moves the last bits of A9's drift (notes §9.2). The equal-weight market return is recomputed from the new
    returns as load_inputs builds it (BU:217), so it changes from t0 on too and stays bit-equal before t0."""
    rng = np.random.default_rng(7)
    r = np.array(inp.ret1d.to_numpy(dtype=np.float64), order="K", copy=True)
    r[t0:] = -1.5 * r[t0:] + rng.normal(0.0, 0.01, size=r[t0:].shape)
    ret1d = pd.DataFrame(r, index=inp.dates, columns=inp.sec_ids, copy=False)
    assert _layout(ret1d.to_numpy()) == _layout(inp.ret1d.to_numpy())
    ew_mkt_1d = ret1d.mean(axis=1).fillna(0.0)
    assert ew_mkt_1d.iloc[:t0].equals(inp.ew_mkt_1d.iloc[:t0])
    assert not ew_mkt_1d.iloc[t0:].equals(inp.ew_mkt_1d.iloc[t0:])
    return dataclasses.replace(inp, ret1d=ret1d, ew_mkt_1d=ew_mkt_1d)


def past_changes(base: StrategyResult, other: StrategyResult, t0: int, names=None) -> list[str]:
    """Sleeves (all, or `names`) whose W or schedule differ on some row <= t0."""
    out = []
    for name in base.sleeves if names is None else names:
        sleeve, o = base.sleeves[name], other.sleeves[name]
        same_w = sleeve.W.iloc[: t0 + 1].equals(o.W.iloc[: t0 + 1])
        same_s = sleeve.schedule is None or sleeve.schedule.iloc[: t0 + 1].equals(o.schedule.iloc[: t0 + 1])
        if not (same_w and same_s):
            out.append(name)
    return out


def changed_names(base: StrategyResult, other: StrategyResult) -> list[str]:
    return [
        n
        for n, s in base.sleeves.items()
        if not s.W.equals(other.sleeves[n].W)
        or (s.schedule is not None and not s.schedule.equals(other.sleeves[n].schedule))
    ]


@pytest.fixture(scope="module")
def perturbed(built):
    """perturbed(offset) -> (t0, StrategyResult) on portfolio_wide with returns changed from t0 = warmup + offset."""
    cache: dict = {}

    def get(offset: int):
        if offset not in cache:
            inp, _ = built("portfolio_wide")
            cfg = _v27_cfg()
            t0 = cfg["portfolio"]["warmup_days"] + offset
            assert t0 < len(inp.dates) - 40
            cache[offset] = (t0, _suite(cfg).build(perturbed_inputs(inp, t0)))
        return cache[offset]

    return get


@pytest.mark.parametrize("offset", LOOK_AHEAD_OFFSETS)
def test_look_ahead_methods_abd(built, perturbed, offset):
    """Review Focus 3 (notes §9.4): returns changed from row t0 >= warmup on leave every sleeve's W (and schedule)
    unchanged on rows <= t0 (W[t] is held over day t, decided on returns up to t - 1)."""
    _, base = built("portfolio_wide")
    t0, other = perturbed(offset)

    assert list(other.sleeves) == list(base.sleeves)
    assert other.extras["ortho_cols"] == base.extras["ortho_cols"]
    abd_groups = ("Method_A", "Method_B", "Method_D")
    abd = [n for n, s in base.sleeves.items() if s.group == CANDIDATE_GROUP or s.group.startswith(abd_groups)]
    assert len(abd) == 24 + 16 + 20 + 16
    assert past_changes(base, other, t0, abd) == []
    changed = changed_names(base, other)
    # Not vacuous: drifting books and the walk-forward schedules after t0 do see the new returns.
    assert "raw_t1__top10_HOLD5" in changed and "A9_Corr5dRebal_Pair_t5_t1" in changed
    assert any(n.startswith("D2_ExpERC_LW") for n in changed)
    assert any(n.startswith("B3_ScoreWF_Opt_1d") for n in changed)


@pytest.mark.parametrize("offset", LOOK_AHEAD_OFFSETS)
def test_look_ahead_e_f(built, perturbed, offset):
    """Review Focus 3 for E, F and the G overlays on D2_ExpERC_LW_Ortho (a base named, not picked): rows <= t0 do not
    move. The G overlays on the three OOS picks, the flagship among them, pick their base on the full OOS period
    (notes §4.4): they are excluded here, and the strategy flags exactly them oos_selected (plan Q2, §9.4)."""
    _, base = built("portfolio_wide")
    t0, other = perturbed(offset)
    flagged = list(base.extras["oos_selected"])
    assert flagged == [f"{p}_{tag}" for p in OOS_PREFIXES for tag in G_TAGS]
    assert base.extras["flagship"] in flagged and list(other.extras["oos_selected"]) == flagged

    causal = [n for n in base.sleeves if n not in flagged]
    assert len(causal) == 24 + 87 - 18
    assert past_changes(base, other, t0, causal) == []
    ef = [n for n, s in base.sleeves.items() if s.group in ("Method_E_Dynamic", "Method_F_Hierarchical")]
    assert len(ef) == 11
    changed = changed_names(base, other)
    # Not vacuous: every E and F schedule re-optimizes after t0 on the new returns, and the G overlays see them.
    assert [n for n in ef if n in changed] == ef
    assert all(f"G_ERCOrtho_{tag}" in changed for tag in G_TAGS)


@pytest.mark.parametrize("offset", (63, 0))
def test_look_ahead_lambda_pick(offset):
    """Method B's λ pick is discrete, so a leak into it shows in W only when it flips the pick (on portfolio_wide the
    seven λ books share 12-16 of their 16 names on a day, and one shocked day does not reorder their Sharpes). Here
    the grid's net returns are set directly: from t0 on, every λ but the one picked at t0 earns +10 a day. The base
    returns lose money (daily Sharpe about -0.1), so even the single row t0 lifts a boosted λ's Sharpe to about
    +1/sqrt(t0) and wins: a pick that read row t0 would move at t0; the causal pick moves only at the next refit."""
    warmup, purge, T = 252, 6, 400
    rng = np.random.default_rng(3)
    grid = {lam: rng.normal(-0.001 - 0.0002 * i, 0.01, T) for i, lam in enumerate(LAMBDA_GRID)}
    base = walk_forward_lambda(grid, T, warmup, purge)
    t0 = warmup + offset
    picked = base[t0]
    boosted = {lam: r.copy() for lam, r in grid.items()}
    for lam in LAMBDA_GRID:
        if lam != picked:
            boosted[lam][t0:] += 10.0
    lam_series = walk_forward_lambda(boosted, T, warmup, purge)
    np.testing.assert_array_equal(lam_series[: t0 + 1], base[: t0 + 1])
    assert lam_series[t0 + LAMBDA_REFIT] != picked  # not vacuous: the next refit sees the boost


def test_look_ahead_ortho_core_pick():
    """The orthogonal core is a discrete pick on the warmup rows, so a leak of row `warmup` into it shows in W only
    when it flips the pick (offset 0 above does not flip it on portfolio_wide). Here e1__B tracks e1__A (|corr| above
    0.88) with a slightly lower warmup Sharpe, so the core keeps A and drops B; from row warmup on B earns +10 a day.
    A pick that read row warmup would keep B too."""
    from qam.portfolio.construction import ORTHO_CORR, select_orthogonal_subset

    warmup, T = 252, 300
    rng = np.random.default_rng(5)
    a = rng.normal(0.001, 0.01, T)
    nets = pd.DataFrame(
        {"e1__A": a, "e1__B": a - 0.0002 + rng.normal(0.0, 0.001, T), "e2__C": rng.normal(0.0005, 0.01, T)},
        index=pd.date_range("2018-01-01", periods=T, freq="B"),
    )
    base = select_orthogonal_subset(nets, ("e1", "e2"), warmup=warmup, corr_thresh=ORTHO_CORR, ann_days=252.0)
    assert base == ["e1__A", "e2__C"]
    boosted = nets.copy()
    boosted.iloc[warmup:, 1] += 10.0
    assert select_orthogonal_subset(boosted, ("e1", "e2"), warmup=warmup, corr_thresh=ORTHO_CORR) == base
    # Not vacuous: the same boost one row earlier (inside the warmup) changes the pick: B joins the core.
    early = nets.copy()
    early.iloc[warmup - 1 :, 1] += 10.0
    assert "e1__B" in select_orthogonal_subset(early, ("e1", "e2"), warmup=warmup, corr_thresh=ORTHO_CORR)


@pytest.mark.parametrize(("constant", "what"), [("G_ORTHO_BASE", "G_ERCOrtho base"), ("FLAGSHIP", "flagship")])
def test_named_recipe_missing_raises(built, monkeypatch, constant, what):
    """v27 names G_ERCOrtho's base and the flagship (RPS:200, 214-217): a renamed recipe is a RuntimeError naming the
    missing sleeve, never another sleeve built silently under the parity names."""
    from qam.portfolio.strategies import v27_suite

    inp, _ = built("portfolio_crafted")
    monkeypatch.setattr(v27_suite, constant, "Renamed_Recipe")
    with pytest.raises(RuntimeError, match=f"{what}.*Renamed_Recipe"):
        _suite(_v27_cfg()).build(inp)


def test_run_consolidated_strategy_needs_simulate(built):
    from qam.portfolio.allocation import static_schedule
    from qam.portfolio.construction import consolidate_positions, run_consolidated_strategy

    inp, res = built("portfolio_wide")
    # top10_RAW holds ~13 names per leg at 1/13 each, above the 0.05 clip.
    sched = static_schedule(inp.dates, {"raw_t1__top10_RAW": 1.0})
    cand = {"raw_t1__top10_RAW": res.sleeves["raw_t1__top10_RAW"].W.to_numpy(dtype=np.float64)}
    assert np.abs(consolidate_positions(sched, cand)).max() > 0.05
    with pytest.raises(ValueError, match="simulate"):
        run_consolidated_strategy("x", sched, cand, dataclasses.replace(inp, simulate=None))
    sleeve, bt = run_consolidated_strategy("x", sched, cand, inp)
    assert sleeve.group == "x" and sleeve.schedule is sched
    assert np.abs(sleeve.W.to_numpy()).max() == 0.05
    pd.testing.assert_series_equal(bt["net"], inp.simulate(sleeve.W, inp)["net"], check_exact=True)


def test_v27_suite_declares_its_roles():
    assert V27Suite.ROLES == PORTFOLIO_ROLES  # v27's EXPERIMENTS_V7, in order
    assert V27Suite.BASE_ROLE == "raw_t1"
    assert dict(V27Suite.ROLE_TARGETS) == {"raw_t1": "raw_1d", "risk_t1": "risk_1d", "risk_t5": "risk_5d"}
    assert V27Suite.ROLE_TARGETS is KNOWN_ROLE_TARGETS and ROLE_TARGETS is KNOWN_ROLE_TARGETS
    assert Strategy.RUNTIME_ARGS == ("warmup", "purge")


def test_overlay_keys_are_validated():
    """strategy.params.overlay must carry exactly G's limits (RiskOverlayConfig less the dead dd_threshold)."""
    cfg = _v27_cfg()
    good = _overlay(cfg)
    assert tuple(good) == OVERLAY_KEYS
    suite = V27Suite(warmup=252, purge=6, hold_days=5, overlay=good)
    assert suite.overlay.vol_scale_min == 0.35 and suite.overlay.vol_scale_max == 1.35
    assert suite.overlay.max_single_w == 0.025 and suite.overlay.target_vol == 0.09

    def bad(overlay, match):
        with pytest.raises(ConfigError, match=match):
            V27Suite(warmup=252, purge=6, hold_days=5, overlay=overlay)

    bad({k: v for k, v in good.items() if k != "max_gross"}, r"missing.*max_gross")
    bad({**good, "dd_threshold": 0.08}, r"unknown.*dd_threshold")
    bad({**good, "vol_scale": {"min": 0.35}}, r"vol_scale.*min.*max")
    bad({**good, "vol_scale": {"min": 1.5, "max": 1.35}}, r"vol_scale")
    bad({**good, "target_vol": "0.09"}, r"target_vol")
    bad({**good, "max_single_w": True}, r"max_single_w")
    bad({**good, "max_abs_beta": 0.0}, r"max_abs_beta")
    bad({**good, "max_adv_frac": float("nan")}, r"max_adv_frac")
    bad([("target_vol", 0.09)], r"overlay")


def test_check_overlay_maps_each_field_by_name():
    """Each overlay key lands in the Overlay field of the same name (Task 8 carry): distinct values per key, so a
    positional mix-up between the five `max_*` limits would show."""
    from qam.portfolio.strategies.recipes import Overlay
    from qam.portfolio.strategies.v27_suite import check_overlay

    assert Overlay._fields == (
        "target_vol", "vol_scale_min", "vol_scale_max", "max_gross", "max_single_w", "max_abs_beta",
        "max_sector_net", "max_adv_frac",
    )  # fmt: skip
    given = {
        "target_vol": 0.11,
        "vol_scale": {"min": 0.2, "max": 1.3},
        "max_gross": 1.7,
        "max_single_w": 0.03,
        "max_abs_beta": 0.07,
        "max_sector_net": 0.14,
        "max_adv_frac": 0.04,
    }
    ov = check_overlay(dict(reversed(list(given.items()))))  # key order in the YAML does not matter
    assert ov == Overlay(0.11, 0.2, 1.3, 1.7, 0.03, 0.07, 0.14, 0.04)
