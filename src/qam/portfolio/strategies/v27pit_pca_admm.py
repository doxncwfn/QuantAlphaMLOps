"""v27pit_pca_admm: the "v27 fixed" notebook's cells 20-24 (oracles/nb_v27_fixed_298035e, commit 298035e; notes-p5
§7) on the three v27pit model roles.

The notebook's point-in-time panel (`INPUTS = "pit_nb298"`, as v27pit_cost_resilient), then in its order:

1. package B's books (cell 16, through `pit_recipes.build_baselines`, `build_cr_pool` and `build_p3c`): the two
   references are B's own G5 and dual-paradigm flagship, not qam's cost_resilient builders (notes-p5 §7.4);
2. cell 20: the causal EWMA-PCA risk factors (`pit_recipes.precompute_causal_ewma_pca`) and the z-score blends;
3. cell 22: the frontier (the closed-form ceiling and L2 books, the factor-risk L1 ADMM ladder R1-R5 and the FAST
   pair), its 5 bp return pool and the three R6 ERC ensembles;
4. the tables (cells 20 and 22): `regime_forensics_frontier_leaderboard` (the notebook's CSV stem),
   `fold_net5_stability` (14-fold net 5 bp Sharpe), `forensics_ic` (1A), `forensics_lag` (1B), `forensics_era_cost`
   (1C); and cell 24's chart data (plan R6): `ladder` (the upgrade ladder's Net2 / Net5) and `nav5` (the compounded
   5 bp NAV, PnL and drawdown of figure B's five names).

Sleeves: the 15 `r6_ports` in the notebook's order and groups. Package B's other books are built but not reported, as
in the notebook's leaderboard.

A frozen notebook recipe (plan R4): no params; every constant is the notebook's (`# parity`), the costs it hard-codes
are FROZEN. `walk_forward` is the notebook's WARMUP_DAYS / PURGE_DAYS: the ERC schedules, the OOS slice and the fold
table's rows. The era dates are literals and select from the full series, warmup rows included, as in the notebook.
Every sleeve's constants were fixed after reading 2011-2024 results (notes-p5 §7.6), and so were the eras and the
stall folds: all flagged `oos_tuned` (plan R2). They are fixed before the run, so no book reads the future (plan R3,
notes-p5 §8.4).

The notebook reads `rd["F07"]`, `rd["F08"]`, `rd["F09"]` by name and raises KeyError on a layout whose OOS rows lack
one of those folds, after building everything. `run` raises ConfigError before any book is built (notes-p5 §9.2);
it runs inside `build`, after `Run.start` and the inputs are loaded, so the run is recorded as failed.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from qam.common.errors import ConfigError
from qam.common.types import PortfolioInputs, Sleeve, StrategyResult
from qam.portfolio import performance as pf
from qam.portfolio.strategies import cost_resilient as cr
from qam.portfolio.strategies import pit_recipes as pr
from qam.portfolio.strategies.base import KNOWN_ROLE_TARGETS, Strategy
from qam.portfolio.strategies.recipes import as_frame
from qam.portfolio.strategies.v27pit_cost_resilient import COST_DECAY_BPS, METRIC_BPS, NAV5_BOOK_M

TABLE_LEADERBOARD = "regime_forensics_frontier_leaderboard"  # the notebook's CSV stem (NB:2769)
TABLE_FOLDS = "fold_net5_stability"
TABLE_IC = "forensics_ic"
TABLE_LAG = "forensics_lag"
TABLE_ERA_COST = "forensics_era_cost"
TABLE_LADDER = "ladder"  # cell 24's data (plan R6)
TABLE_NAV5 = "nav5"

REF_G5 = "REF_v27_G_HierBest_G5"
REF_P3C = "REF_P3C_Flagship_HierDP"  # the leaderboard's LW reference (NB:2745)

# Cell 20 (NB:2304-2309, 2613-2618): the eras, the PCA cache, the signal blends.
ERAS = {
    "Pre_11_16": ("2011-01-03", "2016-05-31"),
    "Stall_16_20": ("2016-06-01", "2020-02-28"),
    "Post_20_24": ("2020-03-02", "2024-12-31"),
    "Full_OOS": ("2011-01-03", "2024-12-31"),
}  # parity; oos_tuned: NB:2304-2309, 2639-2641, the stall window read off 2011-2024 results
PRE, STALL, POST = "Pre_11_16", "Stall_16_20", "Post_20_24"
PCA_N, PCA_WINDOW, PCA_REBAL, PCA_HALFLIFE = 40, 252, 21, 126.0  # parity; oos_tuned: NB:2613
KAL3_W = (0.50, 0.35, 0.15)  # parity; oos_tuned: NB:2618, z_r5 / filtered z_r1 / filtered z_raw
R1R5_W = (0.55, 0.45)  # parity; oos_tuned: NB:2693
LAG_SIGNALS = (
    ("risk_t1", "z_r1_f"), ("EW3", "z_ew3_f"), ("Kal3", "z_kal3_f"), ("risk_t5", "z_r5_f"),
)  # fmt: skip  # parity: NB:2643
LAG_DELAYS = (0, 1, 2, 3, 4, 5)  # parity: NB:2646
ERA_COST_REFS = (("P3C_ENS_Cross_Hier_DualParadigm", REF_P3C), ("v27_G_HierBest_G5", REF_G5))  # parity: NB:2659
IC_ROLES = ("raw_t1", "risk_t1", "risk_t5")  # parity: NB:2622

# Cell 22 (NB:2687-2731): the frontier constants.
ADV_FALLBACK, ADV_MIN = 50e6, 1e6  # parity: NB:2691, ldv_np = log1p(ADV with these)
CF_L2_MULT = 8.0  # parity; oos_tuned: NB:2702
VT = 0.04  # parity; oos_tuned: NB:2704-2710, the in-ADMM vol target
SPCA_N, SPCA_MULT, SPCA_IDIO = 30, 0.25, 0.75  # parity; oos_tuned: NB:2706
FPCA_N, FPCA_MULT, FPCA_IDIO = 40, 1.0, 0.35  # parity; oos_tuned: NB:2707-2710
CORE4 = (
    "R2_DZ0_Kal3_InVT4_L1_5bp", "R3_DZ0_Kal3+Sz_InVT4_L1_5bp", "R4_SPCA30_Kal3+Sz_InVT4_L1_5bp",
    "R5_PCA40_Kal3+Sz_InVT4_L1_4.5bp",
)  # fmt: skip  # parity; oos_tuned: NB:2720
DUAL = (
    "R3_DZ0_Kal3+Sz_InVT4_L1_5bp", "R4_SPCA30_Kal3+Sz_InVT4_L1_5bp", "R5_PCA40_Kal3+Sz_InVT4_L1_5bp",
    "FAST_PCA40_r1r5+Sz_InVT4_L1_2bp",
)  # fmt: skip  # parity; oos_tuned: NB:2725
R6_ERC_WMAX, R6_ERC_EMA, R6_ERC_HYST = 0.45, 0.40, 0.02  # parity; oos_tuned: NB:2721, 2726
R6_RET_MULT, R6_RET_CLIP, R6_RET_GROSS = 1.50, 0.030, 2.80  # parity; oos_tuned: NB:2723
R6_RET_ADV = 0.05  # parity: NB:2723
R6_BPS = 5.0  # parity: NB:2717, the pool the ensembles allocate on

# The tables (NB:2733-2785) and cell 24's data (NB:2832-2896).
STALL_FOLDS = ("F07", "F08", "F09")  # parity; oos_tuned: NB:2783, the stall folds read off 2011-2024 results
REQUIRED_FOLDS = tuple(f.replace("F", "fold_") for f in STALL_FOLDS)
FOLD_NAMES = (
    "R6_ENS_Core4_InVT_ERC", "R6_ENS_Core4_Return150x", "R6_ENS_DualHorizon_Net2Champ_ERC", REF_P3C, REF_G5,
)  # fmt: skip  # parity: NB:2774
NAV5_NAMES = (
    "R6_ENS_Core4_InVT_ERC", "R6_ENS_Core4_Return150x", "R6_ENS_DualHorizon_Net2Champ_ERC", REF_P3C, REF_G5,
)  # fmt: skip  # parity: NB:2832-2838
LADDER = (
    ("01_v27_G5_Base", REF_G5),
    ("02_Prior_Flagship", REF_P3C),
    ("03_+DZ0_L1_5bp", "R1_DZ0_Kal3_L1_5bp"),
    ("04_+InADMM_VolTgt4%", "R2_DZ0_Kal3_InVT4_L1_5bp"),
    ("05_+Size_Neutral", "R3_DZ0_Kal3+Sz_InVT4_L1_5bp"),
    ("06_+Soft_PCA30", "R4_SPCA30_Kal3+Sz_InVT4_L1_5bp"),
    ("07_+Full_PCA40", "R5_PCA40_Kal3+Sz_InVT4_L1_4.5bp"),
    ("08_+Core4_ERC", "R6_ENS_Core4_InVT_ERC"),
    ("09_+DualH_Net2Champ", "R6_ENS_DualHorizon_Net2Champ_ERC"),
)  # parity: NB:2883-2893

# Plan R2 (notes-p5 §7.6): why each sleeve's constants are out-of-sample choices. Every package-C sleeve is flagged.
_REF = "package B's book, flagged there: {}"
_FRONT = "frontier constants (L1 cost, in-ADMM vol target 4 %, size neutrality, PCA size and risk multipliers) chosen "
_ENS = "ensemble membership and ERC caps chosen on 2011-2024 results"
OOS_TUNED_SLEEVES = MappingProxyType(
    {
        REF_G5: _REF.format("F4 (two-level dual-horizon ERC) was v27's out-of-sample HierBest pick"),
        REF_P3C: _REF.format(
            "pool membership, ERC caps, the x1.5 multiplier and gross 2.40 chosen on 2011-2024 results"
        ),
        "CEIL_PCA40_EW3_L1_0bp": "PCA size, risk multiplier and idiosyncratic share chosen on 2011-2024 results",
        "CF_L2_GP_PCA40_Kal3_m8": "the Kalman blend, PCA settings and the L2 multiplier 8 chosen on 2011-2024 results",
        "R1_DZ0_Kal3_L1_5bp": f"{_FRONT}on 2011-2024 results",
        "R2_DZ0_Kal3_InVT4_L1_5bp": f"{_FRONT}on 2011-2024 results",
        "R3_DZ0_Kal3+Sz_InVT4_L1_5bp": f"{_FRONT}on 2011-2024 results",
        "R4_SPCA30_Kal3+Sz_InVT4_L1_5bp": f"{_FRONT}on 2011-2024 results",
        "R5_PCA40_Kal3+Sz_InVT4_L1_4.5bp": f"{_FRONT}on 2011-2024 results",
        "R5_PCA40_Kal3+Sz_InVT4_L1_5bp": f"{_FRONT}on 2011-2024 results",
        "FAST_PCA40_r1r5+Sz_InVT4_L1_3bp": f"{_FRONT}on 2011-2024 results, with the r1/r5 blend for net 2 bp",
        "FAST_PCA40_r1r5+Sz_InVT4_L1_2bp": f"{_FRONT}on 2011-2024 results, with the r1/r5 blend for net 2 bp",
        "R6_ENS_Core4_InVT_ERC": _ENS,
        "R6_ENS_Core4_Return150x": f"{_ENS}; the x1.5 multiplier and gross 2.80 too",
        "R6_ENS_DualHorizon_Net2Champ_ERC": _ENS,
    }
)
# The tables built on the eras or the stall folds (notes-p5 §9.3), and those columns.
OOS_TUNED_TABLES = (TABLE_IC, TABLE_LAG, TABLE_ERA_COST, TABLE_FOLDS, TABLE_LEADERBOARD)
OOS_TUNED_COLUMNS = ("Pre_N5", "Stall_N5", "Post_N5", "Stall(07-09)")


def _sh_ann(s: pd.Series) -> float:
    # _sh_ann (NB:2312-2313) is the inline Sharpe of cell 16: pf.sharpe (notes-p5 §6.2).
    return pf.sharpe(s, pr.ANN_DAYS)


def _era_mask(dates: pd.DatetimeIndex, era: str) -> np.ndarray:
    d0, d1 = ERAS[era]
    return (dates >= d0) & (dates <= d1)


@dataclass(frozen=True, eq=False)
class PcaTables:
    """The tables and chart data by name, with the 2 and 5 bp backtests of each port (R6_BT2, R6_BT5:
    backtest_weights_daily_full with ADV, sigma and rf)."""

    tables: dict[str, pd.DataFrame]
    R6_BT2: dict[str, dict[str, pd.Series]]
    R6_BT5: dict[str, dict[str, pd.Series]]


@dataclass(frozen=True, eq=False)
class V27pitPcaRun:
    """Everything `V27pitPcaAdmm.run` builds: package B's arrays and books, the PCA cache, cell 20's signals, 1B's aim
    books, `ports` (the notebook's `r6_ports`: name -> (group, book)), the frontier's 5 bp pool, the two ensemble
    schedules and the OOS start of the tables."""

    arrays: pr.PitArrays
    base: pr.Baselines
    pool: pr.CRPool
    p3c: pr.P3C
    pca: tuple[list[np.ndarray | None], list[np.ndarray | None]]
    signals: dict[str, pd.DataFrame]  # z_raw_f, z_r1_f, z_r5_f, z_ew3_f, z_kal3_f, z_r1r5_f
    ldv_np: np.ndarray
    aims: dict[str, np.ndarray]  # 1B: the closed form PCA40 at l2 0, by signal label
    ports: dict[str, tuple[str, np.ndarray]]
    r6_r5_pool: pd.DataFrame
    sch_core4: pd.DataFrame
    sch_dual: pd.DataFrame
    warmup: int

    def tables(self, inp: PortfolioInputs, rnd: Callable[..., Any] = round) -> PcaTables:
        """The tables as the notebook builds them; `rnd=cost_resilient.keep` gives them before rounding."""
        return pca_tables(self, inp, rnd)


class V27pitPcaAdmm(Strategy):
    name = "v27pit_pca_admm"
    ROLES = pr.ROLES_B
    BASE_ROLE = "raw_t1"
    ROLE_TARGETS = KNOWN_ROLE_TARGETS
    INPUTS = "pit_nb298"
    CANDIDATE_GROUPS = ()
    EVAL_REFERENCE = REF_P3C  # the leaderboard's Ledoit-Wolf reference (NB:2745, 2763)
    V27_EVALUATION = False
    # As v27pit_cost_resilient: the notebook charges BOOK_SIZE, 0.0050 borrow and 0.10 impact in every backtest and
    # 2 / 5 bp in its tables (notes-p5 §9.2); the grid is package B's, which this experiment shares.
    FROZEN = MappingProxyType(
        {
            "costs.baseline_bps": METRIC_BPS[0],
            "costs.grid_bps": COST_DECAY_BPS,
            "costs.book_size": pr.BOOK_SIZE,
            "costs.borrow_ann": pr.BORROW_ANN,
            "costs.impact_eta": pr.IMPACT_ETA,
        }
    )
    FROZEN_NOTE = (
        "it takes no params; its tables backtest at the notebook's hard-coded 2 / 5 bp, over the literal eras "
        f"{', '.join(ERAS)} and the stall folds {', '.join(STALL_FOLDS)} (walk_forward reaches the ERC schedules, the "
        "tables' OOS rows and the fold table, as the notebook's WARMUP_DAYS / PURGE_DAYS do)"
    )

    def __init__(self, warmup: int, purge: int):
        if warmup < 1 or purge < 0:
            raise ConfigError(
                f"{self.name}: walk-forward warmup must be >= 1 and purge >= 0, got {warmup}, {purge}"
            )
        self.warmup, self.purge = int(warmup), int(purge)

    def build(self, inp: PortfolioInputs) -> StrategyResult:
        return self.result(self.run(inp), inp)

    def check_folds(self, inp: PortfolioInputs) -> None:
        """ConfigError unless the OOS rows (from `warmup`) hold folds fold_07, fold_08 and fold_09, whose Sharpes the
        fold table averages by name (NB:2783; the notebook raises KeyError there, after building every book)."""
        oos = set(inp.folds.iloc[self.warmup :].dropna().tolist())
        if missing := [f for f in REQUIRED_FOLDS if f not in oos]:
            raise ConfigError(
                f"{self.name}: the out-of-sample rows (from warmup {self.warmup}) hold no {missing}; the fold table's "
                f"Stall(07-09) column averages {list(STALL_FOLDS)} by name (the notebook stops with a KeyError). "
                f"Out-of-sample folds: {sorted(oos)}"
            )

    def run(self, inp: PortfolioInputs) -> V27pitPcaRun:
        """Package B's books (cell 16), then cells 20 and 22's books (NB:2613-2618, 2691-2731)."""
        self.check_folds(inp)
        arrays = pr.pit_arrays(inp)
        wf = {"warmup": self.warmup, "purge": self.purge}
        base = pr.build_baselines(inp, arrays, **wf)
        pool = pr.build_cr_pool(inp, arrays, base.W_f4)
        p3c = pr.build_p3c(pool, arrays, **wf)
        a = arrays

        pca = pr.precompute_causal_ewma_pca(a.r1_np, n_pca=PCA_N, window=PCA_WINDOW, rebal=PCA_REBAL,
                                            halflife=PCA_HALFLIFE)  # fmt: skip
        z_raw, z_r1, z_r5 = (cr.xs_zscore(inp.scores[r]) for r in ("raw_t1", "risk_t1", "risk_t5"))
        kal = {"q_ratio": pr.KALMAN_Q, "phi": pr.KALMAN_PHI, "adaptive_phi": True}
        z_kal3 = (KAL3_W[0] * z_r5 + KAL3_W[1] * cr.causal_kalman_panel(z_r1, **kal)
                  + KAL3_W[2] * cr.causal_kalman_panel(z_raw, **kal))  # fmt: skip
        signals = {
            "z_raw_f": z_raw,
            "z_r1_f": z_r1,
            "z_r5_f": z_r5,
            "z_ew3_f": (z_raw + z_r1 + z_r5) / 3.0,
            "z_kal3_f": z_kal3,
            "z_r1r5_f": R1R5_W[0] * z_r1 + R1R5_W[1] * z_r5,
        }

        def closed_form(sig: str, l2_mult: float) -> np.ndarray:
            return pr.solve_closed_form_l2_pca(signals[sig], a.sig_np, a.bet_np, a.sectors, a.r1_np, pca_cache=pca,
                                               n_pca=FPCA_N, l2_mult=l2_mult)  # fmt: skip

        # 1B's aim books (NB:2643-2644). EW3's is also the ceiling entry (NB:2701): the same deterministic call.
        aims = {label: closed_form(sig, 0.0) for label, sig in LAG_SIGNALS}

        ldv_np = np.log1p(np.maximum(np.nan_to_num(a.adv_np, nan=ADV_FALLBACK), ADV_MIN))

        def f_admm(sig: str, **kw: Any) -> np.ndarray:
            return pr.solve_factor_risk_admm(signals[sig], a.sig_np, a.bet_np, a.sectors, a.r1_np, adv_mat=a.adv_np,
                                             **kw)  # fmt: skip

        sz_vt = {"extra_neutral_mats": [ldv_np], "vol_target_ann": VT}
        spca = {"pca_cache": pca, "n_pca": SPCA_N, "pca_risk_mult": SPCA_MULT, "idio_var_frac": SPCA_IDIO}
        fpca = {"pca_cache": pca, "n_pca": FPCA_N, "pca_risk_mult": FPCA_MULT, "idio_var_frac": FPCA_IDIO}
        ports: dict[str, tuple[str, np.ndarray]] = {
            REF_G5: ("Reference_Baseline", base.W_g5_base),
            REF_P3C: ("Reference_Baseline", p3c.W_hier_dp),
            "CEIL_PCA40_EW3_L1_0bp": ("Structural_Ceiling", aims["EW3"]),
            "CF_L2_GP_PCA40_Kal3_m8": ("L2_Comparison", closed_form("z_kal3_f", CF_L2_MULT)),
            "R1_DZ0_Kal3_L1_5bp": ("Ablation_Ladder", f_admm("z_kal3_f", l1_cost_bps=5.0)),
            "R2_DZ0_Kal3_InVT4_L1_5bp": ("Ablation_Ladder", f_admm("z_kal3_f", l1_cost_bps=5.0, vol_target_ann=VT)),
            "R3_DZ0_Kal3+Sz_InVT4_L1_5bp": ("Ablation_Ladder", f_admm("z_kal3_f", l1_cost_bps=5.0, **sz_vt)),
            "R4_SPCA30_Kal3+Sz_InVT4_L1_5bp": ("Ablation_Ladder", f_admm("z_kal3_f", l1_cost_bps=5.0, **spca, **sz_vt)),
            "R5_PCA40_Kal3+Sz_InVT4_L1_4.5bp": ("Ablation_Ladder", f_admm("z_kal3_f", l1_cost_bps=4.5, **fpca,
                                                                          **sz_vt)),
            "R5_PCA40_Kal3+Sz_InVT4_L1_5bp": ("Single_Sleeve", f_admm("z_kal3_f", l1_cost_bps=5.0, **fpca, **sz_vt)),
            "FAST_PCA40_r1r5+Sz_InVT4_L1_3bp": ("Fast_Net2_Frontier", f_admm("z_r1r5_f", l1_cost_bps=3.0, **fpca,
                                                                            **sz_vt)),
            "FAST_PCA40_r1r5+Sz_InVT4_L1_2bp": ("Fast_Net2_Frontier", f_admm("z_r1r5_f", l1_cost_bps=2.0, **fpca,
                                                                            **sz_vt)),
        }  # fmt: skip  # parity; oos_tuned: NB:2698-2711, names, groups, order and L1 costs

        w_pool = {k: W for k, (_g, W) in ports.items()}
        # Built from a dict, as the notebook does: its block layout decides the schedules' covariance bits.
        r6_r5_pool = pd.DataFrame(
            {k: pr.backtest_nb(W, a.r1_np, a.dates, cost_bps=R6_BPS)["net"] for k, W in w_pool.items()}, index=a.dates
        )
        erc = {"w_max": R6_ERC_WMAX, "ema_alpha": R6_ERC_EMA, "hyst_tau": R6_ERC_HYST, **wf}
        sch_core4 = pr.causal_erc_schedule_nb(r6_r5_pool[list(CORE4)], a.dates, **erc)
        W_core4_erc = pr.consolidate_nb(sch_core4, w_pool)
        W_core4_150x = pr.apply_constraints_pit(
            R6_RET_MULT * W_core4_erc, adv_np=a.adv_np, r1d_np=a.r1_np, max_single_w=R6_RET_CLIP,
            max_gross=R6_RET_GROSS, max_abs_beta=None, max_sector_net=None, max_adv_frac=R6_RET_ADV,
        )  # fmt: skip
        sch_dual = pr.causal_erc_schedule_nb(r6_r5_pool[list(DUAL)], a.dates, **erc)
        W_dual_erc = pr.consolidate_nb(sch_dual, w_pool)
        ports["R6_ENS_Core4_InVT_ERC"] = ("Champion_Ensemble", W_core4_erc)
        ports["R6_ENS_Core4_Return150x"] = ("Champion_Ensemble", W_core4_150x)
        ports["R6_ENS_DualHorizon_Net2Champ_ERC"] = ("Champion_Ensemble", W_dual_erc)
        return V27pitPcaRun(arrays, base, pool, p3c, pca, signals, ldv_np, aims, ports, r6_r5_pool, sch_core4,
                            sch_dual, self.warmup)  # fmt: skip

    def result(self, run: V27pitPcaRun, inp: PortfolioInputs) -> StrategyResult:
        """The 15 sleeves and the extras: the tables (rounded, as the notebook builds them), cell 24's data and the
        oos_tuned flags."""
        schedules = {
            REF_G5: run.base.sch_f4,
            REF_P3C: run.p3c.s_hier,
            "R6_ENS_Core4_InVT_ERC": run.sch_core4,
            "R6_ENS_Core4_Return150x": run.sch_core4,  # x1.5 the Core4 book
            "R6_ENS_DualHorizon_Net2Champ_ERC": run.sch_dual,
        }
        sleeves = {
            name: Sleeve(as_frame(W, inp), group, schedules.get(name)) for name, (group, W) in run.ports.items()
        }
        extras: dict[str, Any] = dict(run.tables(inp).tables)
        extras["oos_tuned"] = {
            "sleeves": dict(OOS_TUNED_SLEEVES),
            "tables": list(OOS_TUNED_TABLES),
            "columns": list(OOS_TUNED_COLUMNS),
        }
        return StrategyResult(sleeves, extras)


def pca_tables(run: V27pitPcaRun, inp: PortfolioInputs, rnd: Callable[..., Any] = round) -> PcaTables:
    """Forensics 1A-1C (NB:2620-2671), the frontier leaderboard and the 14-fold table (NB:2733-2785), and cell 24's
    data (NB:2832-2896). `rnd` rounds each table value as the notebook's `round` does; the NAV data is never
    rounded, the ladder carries the leaderboard's values."""
    a = run.arrays
    dates, T = a.dates, len(a.dates)
    sl_oos = slice(run.warmup, None)
    ann = pr.ANN_DAYS

    # 1A: daily Spearman IC against the same day's return, and the rank autocorrelation, per role and era.
    ic_rows = []
    for role in IC_ROLES:
        sc = inp.scores[role]
        ic1 = sc.corrwith(inp.ret1d, axis=1, method="spearman")
        rk = sc.rank(axis=1, pct=True)
        ac1 = rk.corrwith(rk.shift(1), axis=1)
        for era in ERAS:
            m = _era_mask(dates, era)
            ic_rows.append({
                "Model": role, "Era": era, "Days": int(m.sum()),
                "IC_1d": rnd(float(ic1.loc[m].mean()), 4),
                "ICIR_1d": rnd(_sh_ann(ic1.loc[m].dropna()), 2),
                "RankAC1": rnd(float(ac1.loc[m].mean()), 3),
            })  # fmt: skip

    # 1B: the gross Sharpe of each aim book held k days late.
    m_pre, m_st, m_po = (_era_mask(dates, e) for e in (PRE, STALL, POST))
    lag_rows = []
    for label, _sig in LAG_SIGNALS:
        W_aim = run.aims[label]
        for k in LAG_DELAYS:
            Wk = np.zeros_like(W_aim)
            Wk[k:] = W_aim[: len(W_aim) - k]
            rg = pd.Series(np.einsum("ij,ij->i", Wk, a.r1_np), index=dates)
            lag_rows.append({
                "Signal": label, "Delay_k": k,
                "Full_GrossSh": rnd(_sh_ann(rg.iloc[sl_oos]), 3),
                "Pre_GrossSh": rnd(_sh_ann(rg.loc[m_pre]), 3),
                "Stall_GrossSh": rnd(_sh_ann(rg.loc[m_st]), 3),
                "Post_GrossSh": rnd(_sh_ann(rg.loc[m_po]), 3),
            })  # fmt: skip

    # The ports' full backtests (NB:2738-2740).
    full = {"adv20_np": a.adv_np, "sigma_np": a.sig_np, "rf_np": a.rf_np}
    R6_BT2 = {n: pr.backtest_nb(W, a.r1_np, dates, cost_bps=METRIC_BPS[0], **full) for n, (_g, W) in run.ports.items()}
    R6_BT5 = {n: pr.backtest_nb(W, a.r1_np, dates, cost_bps=METRIC_BPS[1], **full) for n, (_g, W) in run.ports.items()}

    # 1C: gross return and 5 bp cost drag by era, on package B's BTS2 / BTS5 of the flagship and G5 (NB:2659-2671),
    # which are the same backtests of the same books as the REF ports'.
    era_rows = []
    for nb_name, port in ERA_COST_REFS:
        for era in ERAS:
            m = _era_mask(dates, era)
            rg = R6_BT2[port]["gross"].loc[m]
            r5 = R6_BT5[port]["net"].loc[m]
            era_rows.append({
                "Strategy": nb_name, "Era": era,
                "GrossRet(%)": rnd(float(rg.mean() * ann * 100.0), 2),
                "TC5(%)": rnd(float((rg - r5).mean() * ann * 100.0), 2),
                "Gross_Sh": rnd(_sh_ann(rg), 3), "Net5_Sh": rnd(_sh_ann(r5), 3),
                "1Way(%/d)": rnd(float(R6_BT2[port]["traded"].loc[m].mean() * pr.TURNOVER_TO_1WAY), 2),
            })  # fmt: skip

    # The frontier leaderboard (NB:2742-2768).
    ff_oos = inp.ff6.iloc[sl_oos]
    X_ff = pf.ff6_design(ff_oos)
    rf_oos = ff_oos["rf"].to_numpy(dtype=np.float64)
    fl_r5_ref = R6_BT5[REF_P3C]["net"].iloc[sl_oos].to_numpy(dtype=np.float64)
    lb_rows = []
    for name, (group, _W) in run.ports.items():
        rg = R6_BT2[name]["gross"].iloc[sl_oos]
        r2 = R6_BT2[name]["net"].iloc[sl_oos]
        r5 = R6_BT5[name]["net"].iloc[sl_oos]
        ra5 = R6_BT5[name]["net_allin"].iloc[sl_oos]
        _nav5, cagr5, mdd5 = pr.nav_cagr_mdd_nb(r5, ann)
        d1w = float(R6_BT2[name]["traded"].iloc[sl_oos].mean() * pr.TURNOVER_TO_1WAY)
        ff = pf.newey_west_ols(r5.to_numpy(dtype=np.float64) - rf_oos, X_ff, max_lag=pr.HAC_LAGS)
        d_fl, _z_fl, p_fl = pf.ledoit_wolf_sharpe_test(r5.to_numpy(dtype=np.float64), fl_r5_ref)
        net5 = R6_BT5[name]["net"]
        lb_rows.append({
            "Strategy": name, "Group": group,
            "Gross_Sh": rnd(_sh_ann(rg), 3), "Net2_Sh": rnd(_sh_ann(r2), 3), "Net5_Sh": rnd(_sh_ann(r5), 3),
            "AllIn5_Sh": rnd(_sh_ann(ra5), 3), "HAC5_Sh": rnd(pr.lo_hac_sharpe_nb(r5, ann_days=ann), 3),
            "CAGR5(%)": rnd(cagr5, 2), "MDD5(%)": rnd(mdd5, 2), "1Way(%/d)": rnd(d1w, 2),
            "FF6_A5(%)": rnd(float(ff["beta"][0] * ann * 100.0), 2), "FF6_t": rnd(float(ff["tstat"][0]), 2),
            "Pre_N5": rnd(_sh_ann(net5.loc[m_pre]), 2),
            "Stall_N5": rnd(_sh_ann(net5.loc[m_st]), 2),
            "Post_N5": rnd(_sh_ann(net5.loc[m_po]), 2),
            "LW_dN5_vs_Fl": rnd(d_fl, 3), "LW_p_vs_Fl": rnd(p_fl, 4),
        })  # fmt: skip
    df_lb = pd.DataFrame(lb_rows).sort_values("Net5_Sh", ascending=False).reset_index(drop=True)

    # The 14-fold table (NB:2771-2785): each OOS fold's 5 bp net Sharpe on rows >= warmup, no minimum length.
    folds_oos = sorted(inp.folds.iloc[sl_oos].dropna().unique().tolist())
    after_warmup = np.arange(T) >= run.warmup
    fold_rows = []
    for name in FOLD_NAMES:
        r5s = R6_BT5[name]["net"]
        rd: dict[str, Any] = {"Strategy": name}
        vals = []
        for fd in folds_oos:
            v = _sh_ann(r5s.loc[(inp.folds == fd) & after_warmup])
            rd[fd.replace("fold_", "F")] = rnd(v, 2)
            vals.append(v)
        rd["Pos"] = f"{sum(v > 0 for v in vals)}/{len(vals)}"
        # The mean of the rounded fold Sharpes, as written (NB:2783).
        rd["Stall(07-09)"] = rnd(float(np.mean([rd[f] for f in STALL_FOLDS])), 2)
        fold_rows.append(rd)

    # Cell 24, figure B: the ladder's Net2 / Net5 from the leaderboard; the compounded 5 bp NAV of five names.
    lb_m = df_lb.set_index("Strategy")
    ladder = pd.DataFrame({
        "Label": [lbl for lbl, _ in LADDER], "Strategy": [k for _, k in LADDER],
        "Net2_Sh": [lb_m.loc[k, "Net2_Sh"] for _, k in LADDER], "Net5_Sh": [lb_m.loc[k, "Net5_Sh"] for _, k in LADDER],
    })  # fmt: skip
    oos_dates = dates[sl_oos]
    nav_parts = []
    for name in NAV5_NAMES:
        r5 = R6_BT5[name]["net"].iloc[sl_oos]
        nav5 = (1.0 + r5.clip(lower=pr.NAV_FLOOR)).cumprod()
        pnl5 = NAV5_BOOK_M * (nav5 - 1.0)
        dd5 = (nav5 / np.maximum.accumulate(np.maximum(nav5, 1.0)) - 1.0) * 100.0
        nav_parts.append(pd.DataFrame({
            "Strategy": name, "date": oos_dates.to_numpy(), "nav5": nav5.to_numpy(), "pnl5": pnl5.to_numpy(),
            "dd5": np.asarray(dd5, dtype=np.float64),
        }))  # fmt: skip

    tables = {
        TABLE_LEADERBOARD: df_lb,
        TABLE_FOLDS: pd.DataFrame(fold_rows),
        TABLE_IC: pd.DataFrame(ic_rows),
        TABLE_LAG: pd.DataFrame(lag_rows),
        TABLE_ERA_COST: pd.DataFrame(era_rows),
        TABLE_LADDER: ladder,
        TABLE_NAV5: pd.concat(nav_parts, ignore_index=True),
    }
    return PcaTables(tables, R6_BT2, R6_BT5)
