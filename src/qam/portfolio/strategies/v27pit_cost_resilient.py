"""v27pit_cost_resilient: the "v27 fixed" notebook's cells 14-18 (oracles/nb_v27_fixed_298035e, commit 298035e;
notes-p5 §6) on the three v27pit model roles.

The notebook's point-in-time panel (`INPUTS = "pit_nb298"`, `inputs.load_inputs_pit`: score-only rows, sigma with
the median fill, f32 ADV, the 2-D point-in-time sectors), then cell 16 in its order:

1. the 24 bases (8 constructions x 3 roles) and their 2 bp net returns; the v27 baselines A1, F4 (internal), G5, B5
   (internal) and G1 (`pit_recipes.build_baselines`);
2. the cost-resilient pool: six tail-deadzone L1 ADMMs on z-score blends, F4 under Method G with an 8 bp no-trade band,
   and F4 projected by the turnover ADMM (`pit_recipes.build_cr_pool`);
3. four ERC ensembles of the pool on its 5 bp net returns (`pit_recipes.build_p3c`);
4. the notebook's tables, under its CSV stems: `full_24_sleeves_oos`, `cost_resilient_full_metrics_oos`,
   `ledoit_wolf_significance_oos`; and cell 18's chart data (plan R6): `cost_decay` (the OOS net Sharpe of five books
   at six costs) and `nav5` (their compounded 5 bp NAV, PnL on the 20M book and drawdown).

Sleeves: the 24 bases (group `Base_24`, the leaderboard's individuals) then the 13 `final_portfolios` in the notebook's
order. The pool's EW3, R5R1 and Proj15, F4 and B5 are built but not reported, as in the notebook.

A frozen notebook recipe (plan R4): no params; every constant is the notebook's (`pit_recipes`, `# parity`), and the
costs the notebook hard-codes are FROZEN. `walk_forward` is the notebook's WARMUP_DAYS / PURGE_DAYS: the ERC schedules
and the tables' OOS slice. Most constants were fixed after reading 2011-2024 results (notes-p5 §6.5): those sleeves
are flagged `oos_tuned` (plan R2). They are fixed before the run, so no book reads the future: every W[t] is decided on
scores up to t and returns up to t - 1, every schedule on returns up to t - purge (plan R3, notes-p5 §8.4).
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
from qam.portfolio.strategies import pit_recipes as pr
from qam.portfolio.strategies.base import KNOWN_ROLE_TARGETS, Strategy
from qam.portfolio.strategies.recipes import as_frame

BASE_GROUP = "Base_24"  # parity: NB:2148
TABLE_BASES = "full_24_sleeves_oos"  # the notebook's CSV stems (NB:2151, 2196-2197)
TABLE_METRICS = "cost_resilient_full_metrics_oos"
TABLE_SIGNIFICANCE = "ledoit_wolf_significance_oos"
TABLE_COST_DECAY = "cost_decay"  # cell 18's data (plan R6)
TABLE_NAV5 = "nav5"
METRIC_BPS = (2.0, 5.0)  # parity: NB:2124-2125, every table's two backtests
G5 = "v27_G_HierBest_G5"  # parity: NB:2176-2177, the significance reference
R5BUF = "v27_risk_t5_BetaNeu_Buf"  # parity; oos_tuned: NB:2178
COST_DECAY_BPS = (0.0, 2.0, 5.0, 7.5, 10.0, 15.0)  # parity: NB:2240
COST_DECAY_NAMES = (
    "P3C_ENS_Cross_Hier_DualParadigm", "P3C_ENS_UltraLowTurn_Sub10", "P3A_ADMM_Kal3_L1_4bp", G5, R5BUF,
)  # fmt: skip  # parity: NB:2241-2247
NAV5_NAMES = (
    "P3C_ENS_Cross_Hier_DualParadigm", "P3C_ENS_ReturnOriented_150x", "P3C_ENS_UltraLowTurn_Sub10", G5, R5BUF,
)  # fmt: skip  # parity: NB:2264-2270
NAV5_BOOK_M = pr.BOOK_SIZE / 1e6  # parity: NB:2263, PnL in USD millions on the book

# Plan R2 (notes-p5 §6.5): why each sleeve's constants are out-of-sample choices. Not flagged: the 24 bases and A1.
_F4 = "F4 (two-level dual-horizon ERC) was v27's out-of-sample HierBest pick"
_P3A = "L1 cost, tail deadzone 0.80 and signal blend weights chosen on 2011-2024 results"
_P3C = "pool membership, ERC caps, the x1.5 multiplier and gross 2.40 chosen on 2011-2024 results"
OOS_TUNED_SLEEVES = MappingProxyType(
    {
        "P3C_ENS_Cross_Hier_DualParadigm": _P3C,
        "P3C_ENS_Cross_ERC_ADMM_F4": _P3C,
        "P3C_ENS_ReturnOriented_150x": _P3C,
        "P3C_ENS_UltraLowTurn_Sub10": _P3C,
        "P3A_Abl_NoDeadzone_dz0_L1_4bp": _P3A,
        "P3A_ADMM_Kal3_L1_4bp": _P3A,
        "P3A_ADMM_All3Sm_L1_3bp": _P3A,
        "P3A_SLV_r5_L1_5bp": _P3A,
        "P3B_F4_G5_Sm_NTB8bp": f"{_F4}; its smoothing and 8 bp no-trade band chosen on 2011-2024 results",
        G5: _F4,
        "v27_G_ScoreBest_G1": "B5 (the three-role rank blend's buffer) was v27's out-of-sample ScoreBest pick",
        R5BUF: "v27 cost_resilient's r5Buf reference, a name read off v27's 2011-2024 results",
    }
)


@dataclass(frozen=True, eq=False)
class NbTables:
    """Cell 16's tables and cell 18's data by name, with the 2 and 5 bp backtests of each final portfolio (BTS2,
    BTS5: backtest_weights_daily_full with ADV, sigma and rf)."""

    tables: dict[str, pd.DataFrame]
    BTS2: dict[str, dict[str, pd.Series]]
    BTS5: dict[str, dict[str, pd.Series]]


@dataclass(frozen=True, eq=False)
class V27pitCRRun:
    """Everything `V27pitCostResilient.run` builds: cell 16's arrays, books and schedules, `final` (the notebook's
    `final_portfolios`: name -> (group, book)) and the OOS start of the tables."""

    arrays: pr.PitArrays
    base: pr.Baselines
    pool: pr.CRPool
    p3c: pr.P3C
    final: dict[str, tuple[str, np.ndarray]]
    warmup: int

    def tables(self, inp: PortfolioInputs, rnd: Callable[..., Any] = round) -> NbTables:
        """The tables as the notebook writes them; `rnd=cost_resilient.keep` gives them before rounding."""
        return nb_tables(self, inp, rnd)


class V27pitCostResilient(Strategy):
    name = "v27pit_cost_resilient"
    ROLES = pr.ROLES_B
    BASE_ROLE = "raw_t1"
    ROLE_TARGETS = KNOWN_ROLE_TARGETS
    INPUTS = "pit_nb298"
    CANDIDATE_GROUPS = (BASE_GROUP,)
    EVAL_REFERENCE = G5  # the notebook's significance reference (NB:2175-2192)
    # The notebook charges BOOK_SIZE, 0.0050 borrow and 0.10 impact in every backtest (NB:1933-1957), 2 / 5 bp in its
    # tables and the cell-18 grid: the experiment's costs must be these, or the Simulator's re-simulation and cost grid
    # would differ from the notebook's own tables (notes-p5 §9.2).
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
        "it takes no params; its tables backtest at the notebook's hard-coded 2 / 5 bp and cell 18 at "
        f"{list(COST_DECAY_BPS)} bp (walk_forward reaches the ERC schedules and the tables' OOS rows, as the "
        "notebook's WARMUP_DAYS / PURGE_DAYS do)"
    )

    def __init__(self, warmup: int, purge: int):
        if warmup < 1 or purge < 0:
            raise ConfigError(
                f"{self.name}: walk-forward warmup must be >= 1 and purge >= 0, got {warmup}, {purge}"
            )
        self.warmup, self.purge = int(warmup), int(purge)

    def build(self, inp: PortfolioInputs) -> StrategyResult:
        return self.result(self.run(inp), inp)

    def run(self, inp: PortfolioInputs) -> V27pitCRRun:
        """Cell 16's books (NB:2010-2167)."""
        arrays = pr.pit_arrays(inp)
        wf = {"warmup": self.warmup, "purge": self.purge}
        base = pr.build_baselines(inp, arrays, **wf)
        pool = pr.build_cr_pool(inp, arrays, base.W_f4)
        p3c = pr.build_p3c(pool, arrays, **wf)
        final = {
            "P3C_ENS_Cross_Hier_DualParadigm": ("CostRes_Ensemble", p3c.W_hier_dp),
            "P3C_ENS_Cross_ERC_ADMM_F4": ("CostRes_Ensemble", p3c.W_cross_erc),
            "P3C_ENS_ReturnOriented_150x": ("CostRes_Ensemble", p3c.W_ret150),
            "P3C_ENS_UltraLowTurn_Sub10": ("CostRes_Ensemble", p3c.W_sub10),
            "P3A_Abl_NoDeadzone_dz0_L1_4bp": ("ADMM_L1_QP", pool.W_admm_dz0),
            "P3A_ADMM_Kal3_L1_4bp": ("ADMM_L1_QP", pool.W_admm_kal3),
            "P3A_ADMM_All3Sm_L1_3bp": ("ADMM_L1_QP", pool.W_admm_all3),
            "P3A_SLV_r5_L1_5bp": ("ADMM_L1_QP", pool.W_admm_r5),
            "P3B_F4_G5_Sm_NTB8bp": ("MethodG_NTB", pool.W_f4_ntb8),
            G5: ("v27_Baseline", base.W_g5_base),
            "v27_G_ScoreBest_G1": ("v27_Baseline", base.W_g1_score),
            R5BUF: ("v27_Baseline", base.W_24["risk_t5__top10_BetaNeu_InvVol_Buf"]),
            "v27_A1_EW_All24": ("v27_Baseline", base.W_ew24),
        }  # parity: NB:2153-2167, names, groups and order
        return V27pitCRRun(arrays, base, pool, p3c, final, self.warmup)

    def result(self, run: V27pitCRRun, inp: PortfolioInputs) -> StrategyResult:
        """The sleeves (24 bases, 13 final portfolios) and the extras: the notebook's tables (rounded, as it writes
        them), cell 18's data and the oos_tuned flags."""
        schedules = {
            G5: run.base.sch_f4,
            "P3C_ENS_Cross_Hier_DualParadigm": run.p3c.s_hier,
            "P3C_ENS_Cross_ERC_ADMM_F4": run.p3c.sch_cross,
            "P3C_ENS_ReturnOriented_150x": run.p3c.s_hier,  # x1.5 the dual-paradigm book
            "P3C_ENS_UltraLowTurn_Sub10": run.p3c.sch_sub10,
        }
        sleeves = {cid: Sleeve(as_frame(W, inp), BASE_GROUP) for cid, W in run.base.W_24.items()}
        for name, (group, W) in run.final.items():
            sleeves[name] = Sleeve(as_frame(W, inp), group, schedules.get(name))
        extras: dict[str, Any] = dict(run.tables(inp).tables)
        # B's tables rest on the flagged sleeves row by row; no table or column is built on an OOS-chosen constant of
        # its own (C's eras and fold columns are, notes-p5 §9.3).
        extras["oos_tuned"] = {"sleeves": dict(OOS_TUNED_SLEEVES), "tables": [], "columns": []}
        return StrategyResult(sleeves, extras)


def nb_tables(run: V27pitCRRun, inp: PortfolioInputs, rnd: Callable[..., Any] = round) -> NbTables:
    """Cell 16's tables (NB:2119-2197) and cell 18's data (NB:2238-2276). `rnd` rounds each table value as the
    notebook's `round` does; the chart data is never rounded."""
    a = run.arrays
    sl_oos = slice(run.warmup, None)
    ff_oos = inp.ff6.iloc[sl_oos]
    metrics = {
        "r1_np": a.r1_np, "dates": a.dates, "adv_np": a.adv_np, "sig_np": a.sig_np, "rf_np": a.rf_np,
        "X_ff": pf.ff6_design(ff_oos), "rf_oos": ff_oos["rf"].to_numpy(dtype=np.float64), "sl_oos": sl_oos,
        "book_size": pr.BOOK_SIZE, "rnd": rnd,
    }  # fmt: skip

    rows_24 = [pr.metrics_row_nb(cid, BASE_GROUP, W, **metrics)[0] for cid, W in run.base.W_24.items()]
    df_24 = pd.DataFrame(rows_24).sort_values("Net2_Sh", ascending=False).reset_index(drop=True)

    rows_ens: list[dict[str, Any]] = []
    BTS2: dict[str, dict[str, pd.Series]] = {}
    BTS5: dict[str, dict[str, pd.Series]] = {}
    for name, (group, W) in run.final.items():
        row, BTS2[name], BTS5[name] = pr.metrics_row_nb(name, group, W, **metrics)
        rows_ens.append(row)

    def oos_net(bts: dict[str, dict[str, pd.Series]], name: str) -> np.ndarray:
        return bts[name]["net"].iloc[sl_oos].to_numpy()

    g5_r2, g5_r5, r5b_r5 = oos_net(BTS2, G5), oos_net(BTS5, G5), oos_net(BTS5, R5BUF)
    sig_rows = []
    for row in rows_ens:
        name = row["Strategy"]
        r2_a, r5_a = oos_net(BTS2, name), oos_net(BTS5, name)
        d2, z2, p2 = pf.ledoit_wolf_sharpe_test(r2_a, g5_r2)
        d5, z5, p5 = pf.ledoit_wolf_sharpe_test(r5_a, g5_r5)
        dr5, zr5, pr5 = pf.ledoit_wolf_sharpe_test(r5_a, r5b_r5)
        row["LW_p_N5_vs_G5"] = rnd(p5, 4)  # the metrics row gains its last column here (NB:2187), as in the notebook
        sig_rows.append({
            "Strategy": name, "dN2_vs_G5": rnd(d2, 3), "z_N2_vs_G5": rnd(z2, 2), "p_N2_vs_G5": rnd(p2, 4),
            "dN5_vs_G5": rnd(d5, 3), "z_N5_vs_G5": rnd(z5, 2), "p_N5_vs_G5": rnd(p5, 4),
            "dN5_vs_r5Buf": rnd(dr5, 3), "z_N5_vs_r5Buf": rnd(zr5, 2), "p_N5_vs_r5Buf": rnd(pr5, 4),
        })  # fmt: skip

    # Cell 18, panel 2: the OOS net Sharpe of each name's book backtested at each cost (no impact, no rf).
    decay = [
        {"Strategy": name, "Cost_bps": bps, "Net_Sh": pf.sharpe(
            pr.backtest_nb(run.final[name][1], a.r1_np, a.dates, cost_bps=bps)["net"].iloc[sl_oos], pr.ANN_DAYS)}
        for name in COST_DECAY_NAMES
        for bps in COST_DECAY_BPS
    ]  # fmt: skip
    # Panels 3-4: the compounded 5 bp NAV, its PnL on the book (USD M) and the drawdown (%) over the OOS dates.
    oos_dates = a.dates[sl_oos]
    nav_parts = []
    for name in NAV5_NAMES:
        r5 = BTS5[name]["net"].iloc[sl_oos]
        nav5 = (1.0 + r5.clip(lower=pr.NAV_FLOOR)).cumprod()
        pnl5 = NAV5_BOOK_M * (nav5 - 1.0)
        dd5 = (nav5 / np.maximum.accumulate(np.maximum(nav5, 1.0)) - 1.0) * 100.0
        nav_parts.append(pd.DataFrame({
            "Strategy": name, "date": oos_dates.to_numpy(), "nav5": nav5.to_numpy(), "pnl5": pnl5.to_numpy(),
            "dd5": np.asarray(dd5, dtype=np.float64),
        }))  # fmt: skip

    tables = {
        TABLE_BASES: df_24,
        TABLE_METRICS: pd.DataFrame(rows_ens),
        TABLE_SIGNIFICANCE: pd.DataFrame(sig_rows),
        TABLE_COST_DECAY: pd.DataFrame(decay),
        TABLE_NAV5: pd.concat(nav_parts, ignore_index=True),
    }
    return NbTables(tables, BTS2, BTS5)
