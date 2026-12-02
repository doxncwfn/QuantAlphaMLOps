"""v27_suite: v27's `run_portfolio_suite` (pipelines/run_portfolio_suite.py, RPS:67-255; notes-p3 §1.1, §3, §4).

Three model roles, one per v27 experiment: raw_t1 (raw 1-day target), risk_t1 (risk-adjusted 1-day) and risk_t5
(risk-adjusted 5-day). raw_t1 is the base role: its predictions give the dates, ids, folds and returns. Sleeves, in
v27's order (RPS:88-217):

1. the 24 candidates: the 8 construction rules on each role's scores (parity_audit.py, PA:19-114);
2. the orthogonal core: candidates kept by warmup Sharpe and max |corr| 0.88 (CO:122-147), used by D and E;
3. Method A, static allocations over candidate books (method_a_static.py, MA:26-159);
4. Method B, score blends built into books (method_b_score_blend.py, MB:19-157);
5. Method D, walk-forward risk and return-risk optimizers over candidate net returns (optimization/method_d_opt.py,
   MD:25-180);
6. Method E, rolling walk-forward allocators over the orthogonal core with EMA and hysteresis (method_e_dynamic.py,
   ME:24-236);
7. Method F, two-level hierarchical ERC (method_f_hierarchical.py, MF:24-104);
8. Method G, risk overlays (risk/method_g_overlay.py, MG:17-129) on 4 bases (RPS:195-212): the best F, the best B and
   the best E by OOS net Sharpe, and D2_ExpERC_LW_Ortho by name. The flagship is G5 on the best F.

Extras (not sleeves): the orthogonal core, v27's tables `tab05_methodB_score_vs_construction_decomposition`,
`tab05_dynamic_persistence_precheck` (signal_analysis/score_persistence.py, SP:35-95) and `tab10_ablation_study`
(experiments/ablations.py, AB:20-114), the 4 picks, the flagship and the `oos_selected` sleeves.

Every recipe is a frozen v27 recipe: its constants are hard-coded here (`# parity`), as v27 hard-codes them in its
recipe files, and only `hold_days`, the G overlay limits (`overlay`, v27's RiskOverlayConfig), the walk-forward
`warmup`/`purge` and the experiment's costs come from the experiment, as v27 reads them from its YAML. Method B
charges backtest_weights_daily's own defaults for book size, borrow and impact (MB:62-64, 110-118), not the
experiment's (notes-p3 §4.2, §7.4).

The candidates, F and G recipes are shared with cost_resilient (recipes.py).

Ported op for op: books and return frames are built with v27's constructors and conversions, because their memory
layout decides the bits of later reductions, SLSQP iterates and the effective N (notes-p3 §9.2). v27 holds every
book as a numpy array; a sleeve's W wraps that array with `copy=False`.

Look-ahead (notes-p3 §4.4, §9.4): every sleeve but the OOS-selected ones is causal from row `warmup` on. The
orthogonal core and A8's pair are chosen on the warmup rows, so the warmup-period schedules use a warmup-chosen set.
The G overlays on the best F, B and E pick their base by Sharpe over the whole OOS period, as v27 does: those 18
sleeves (the flagship among them) are listed in `extras["oos_selected"]` (plan Q2). The precheck table reads
forward returns by design; it is a diagnostic, not a sleeve.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from qam.common.errors import ConfigError
from qam.common.types import PortfolioInputs, Sleeve, StrategyResult
from qam.portfolio import allocation as al
from qam.portfolio import construction as co
from qam.portfolio.simulator import ANN_DAYS
from qam.portfolio.strategies import recipes as rc
from qam.portfolio.strategies.base import KNOWN_ROLE_TARGETS, Strategy
from qam.portfolio.strategies.recipes import CANDIDATES_1D_16, CANDIDATES_24, V27_ROLES, Entry, Overlay, as_frame

CANDIDATE_GROUP = "Individual_v7"  # parity: BS:131, the candidates' leaderboard group
# Method B's backtests leave these backtest_weights_daily arguments at their defaults (SI:9-21; MB:62-64, 110-118).
METHOD_B_SIM = {"book_size": 20_000_000.0, "borrow_ann": 0.0050, "impact_eta": 0.10}  # parity
_SHARPE_EPS = 1e-12  # parity: MA:95, MB:75, 126

# Method A (MA:26-159)
A_GROUP, A9_GROUP = "Method_A_Static", "Method_A_5dRebal"  # parity
A4_FAMILIES = (
    "rank_RAW",
    "top10_InvVol",
    "top10_InvVol_Buf",
    "top10_BetaNeu_InvVol_Buf",
    "top10_HOLD5",
    "top10_InvVol_HOLD5",
)  # parity: MA:62-69
A_PAIRS = {
    "A5_Pair_rawInvVol_riskBetaNeu": ("raw_t1__top10_InvVol", "risk_t1__top10_BetaNeu_InvVol_Buf"),
    "A6_Pair_riskBetaNeu_risk5HOLD5": ("risk_t1__top10_BetaNeu_InvVol_Buf", "risk_t5__top10_InvVol_HOLD5"),
    "A7_Pair_rawBuf_riskBetaNeu": ("raw_t1__top10_Buf10_20", "risk_t1__top10_BetaNeu_InvVol_Buf"),
}  # parity: MA:73-92, 50/50 each
A8_MIN_SHARPE = 0.6  # parity: MA:96, warmup Sharpe of A8's pool (all 24 when none qualifies)
A8_CORR_PENALTY = 1.5  # parity: MA:104, pair score = mean Sharpe - 1.5 corr
A8_DEFAULT_PAIR = ("raw_t1__top10_BetaNeu_InvVol_Buf", "risk_t5__top10_InvVol_HOLD5")  # parity: MA:98
A8_NO_SCORE = -1e9  # parity: MA:99
A9_LEGS = ("risk_t5__top10_InvVol_HOLD5", "risk_t1__top10_BetaNeu_InvVol_Buf")  # parity: MA:116-133
A9_STRIDE = 5  # parity: MA:123, 132
A9_MAX_W = 0.05  # parity: MA:135

# Method B (MB:19-157)
B_GROUP = "Method_B_ScoreBlend"  # parity
B_TABLE = "tab05_methodB_score_vs_construction_decomposition"  # v27's file name for the decomposition table
LAMBDA_GRID = (0.0, 0.25, 0.40, 0.50, 0.60, 0.75, 1.0)  # parity: MB:54, weight of z(raw_t1) against z(risk_t1)
LAMBDA_DEFAULT = 0.50  # parity: MB:68, 72
LAMBDA_REFIT = 63  # parity: MB:70, rows between walk-forward λ picks
LAMBDA_NO_SCORE = -1e9  # parity: MB:72
LAMBDA_MIN_HISTORY = 20  # parity: MB:71, the λ pick's history ends at max(t - purge, 20)
Z_STD_FLOOR = 1e-8  # parity: MB:37
B_KEY_CONSTRUCTIONS = ("top10_InvVol", "top10_InvVol_Buf", "top10_BetaNeu_InvVol_Buf", "top10_InvVol_HOLD5")  # parity

# Method D (MD:25-180)
D_RISK_GROUP, D_RETURN_GROUP = "Method_D_RiskOpt", "Method_D_ReturnRisk"  # parity
D_CAPS = {"1d16": 0.25, "All24": 0.22, "Ortho": 0.35}  # parity: MD:41, per-sleeve cap of each pool
D_FULL_POOLS = ("1d16", "Ortho")  # parity: MD:81, the pools that also get D3-D7
D_MINVAR_L2 = 0.10  # parity: MD:86, 105
D_CORR_SHRINK = 0.30  # parity: MD:105
D_CVAR_ROWS = 504  # parity: MD:143, the CVaR LP's scenario window

# Precheck (SP:35-95)
PRECHECK_TABLE = "tab05_dynamic_persistence_precheck"  # v27's file name
PRECHECK_LOOKBACKS = (21, 63, 126, 252)  # parity: SP:45
PRECHECK_FORWARDS = (21, 63)  # parity: SP:46
PRECHECK_TAIL = 6  # parity: SP:65-66, the sleeves averaged at each end of the past-Sharpe ranking
PRECHECK_STD_EPS = 1e-9  # parity: SP:62, a flat Sharpe cross-section gives no correlation
PRECHECK_VERDICT_IC = 0.03  # parity: SP:87-89

# Method E (ME:24-236): every sleeve capped at 0.35; the tilted ones floored at 0.02.
E_GROUP = "Method_E_Dynamic"  # parity
E_CAP = 0.35  # parity: ME:53, 74, 95, 115-117, 141-146, 174-184, 209-214
E_W_MIN = 0.02  # parity: ME:117, 146, 184, 214
E_MKT_WINDOW = 20  # parity: ME:40-47, EW-market vol and cross-sectional dispersion windows
E_REGIME_VOL_PCT, E_REGIME_DISP_PCT = 75, 65  # parity: ME:177-178
E_LOW_TURNOVER_TAGS = ("HOLD5", "Buf", "rank_RAW")  # parity: ME:169-171

# Method G picks (RPS:195-217); the F and G recipes are in recipes.py.
G_PICKS = ("G_HierBest", "G_ERCOrtho", "G_ScoreBest", "G_DynBest")  # parity: RPS:207-212, prefix of each base
G_ORTHO_BASE = "D2_ExpERC_LW_Ortho"  # parity: RPS:200
OOS_PICKS = ("G_HierBest", "G_ScoreBest", "G_DynBest")  # bases picked by OOS Sharpe (RPS:199-202, notes §4.4)
FLAGSHIP = "G_HierBest_G5_FullConstrainedOverlay"  # parity: RPS:214-217

# Ablations (AB:20-114)
ABLATION_TABLE = "tab10_ablation_study"  # v27's file name
ABLATION_GROUP = "Ablation"  # parity
ABL_REF_CAP, ABL_DROP_CAP = 0.22, 0.25  # parity: AB:58, 91

# strategy.params.overlay: v27's RiskOverlayConfig (CFG:154-164) less the dead dd_threshold, vol_scale as {min, max}.
OVERLAY_KEYS = (
    "target_vol",
    "vol_scale",
    "max_gross",
    "max_single_w",
    "max_abs_beta",
    "max_sector_net",
    "max_adv_frac",
)
VOL_SCALE_KEYS = ("min", "max")


class V27Suite(Strategy):
    name = "v27_suite"
    ROLES = V27_ROLES
    BASE_ROLE = "raw_t1"
    ROLE_TARGETS = KNOWN_ROLE_TARGETS
    CANDIDATE_GROUPS = (CANDIDATE_GROUP,)  # BS:129-150
    EVAL_REFERENCE = "A1_EW_All24"  # parity: BS:189, the significance table's equal-weight ensemble
    V27_EVALUATION = True  # the executor's leaderboard and tab08 tables are v27's run_portfolio_suite ones
    # Method B backtests at backtest_weights_daily's defaults, not the experiment's (MB:62-64, 110-118): the Simulator
    # re-simulates its books at the experiment's costs, which equal v27's only at these values (plan Q9).
    FROZEN = MappingProxyType({f"costs.{k}": v for k, v in METHOD_B_SIM.items()})

    def __init__(self, warmup: int, purge: int, hold_days: int, overlay: Mapping[str, Any]):
        if hold_days < 1:
            raise ConfigError(f"v27_suite: hold_days must be at least 1, got {hold_days}")
        if warmup < 1 or purge < 0:
            raise ConfigError(f"v27_suite: walk-forward warmup must be >= 1 and purge >= 0, got {warmup}, {purge}")
        self.warmup, self.purge, self.hold_days = int(warmup), int(purge), int(hold_days)
        self.overlay = check_overlay(overlay)

    def build(self, inp: PortfolioInputs) -> StrategyResult:
        if inp.simulate is None:
            raise ValueError("v27_suite: inp.simulate is not set (the Simulator binds it)")
        cand_weights, cand_bts = rc.candidates(inp, self.ROLES, self.hold_days)
        net_df = pd.DataFrame({c: cand_bts[c]["net"] for c in CANDIDATES_24}, index=inp.dates)  # RPS:139-141
        ortho_cols = co.select_orthogonal_subset(
            net_df, self.ROLES, warmup=self.warmup, corr_thresh=co.ORTHO_CORR, ann_days=ANN_DAYS
        )
        # A, B, D, the precheck, E, F, the picks, G, the flagship and the ablations, as RPS:184-222 runs them.
        method_a = self._method_a(inp, cand_weights, net_df)
        method_b, b_table = self._method_b(inp)
        method_d = self._method_d(inp, cand_weights, net_df, ortho_cols)
        precheck = persistence_precheck(net_df, self.purge, ANN_DAYS)
        method_e = self._method_e(inp, cand_weights, net_df, ortho_cols)
        method_f = rc.method_f(inp, cand_weights, net_df, self.ROLES, self.warmup, self.purge)

        # v27 picks three of the four G bases by their Sharpe over the whole OOS period (RPS:195-202; notes §4.4).
        f_best = max(method_f, key=lambda n: self._oos_sharpe(method_f[n]))
        d_ortho = _named(method_d, G_ORTHO_BASE, "G_ERCOrtho base")
        b_best = max(method_b, key=lambda n: self._oos_sharpe(method_b[n]))
        e_best = max(method_e, key=lambda n: self._oos_sharpe(method_e[n]))
        bases = {**method_b, **method_d, **method_e, **method_f}
        picks = dict(zip(G_PICKS, (f_best, d_ortho, b_best, e_best), strict=True))
        method_g: dict[str, Entry] = {}
        oos_selected: list[str] = []
        for prefix, base in picks.items():
            W0, sched = bases[base].sleeve.W.to_numpy(dtype=np.float64), bases[base].sleeve.schedule
            overlays = rc.method_g(W0, sched, prefix, inp, self.overlay)
            method_g.update(overlays)
            if prefix in OOS_PICKS:
                oos_selected += list(overlays)
        flagship = _named(method_g, FLAGSHIP, "flagship")
        ablation = self._ablations(inp, cand_weights, net_df, method_g[flagship])

        entries: dict[str, Entry] = {}
        for part in (method_a, method_b, method_d, method_e, method_f, method_g):
            if dup := set(entries) & set(part):
                raise RuntimeError(f"v27_suite: sleeve names built twice: {sorted(dup)}")
            entries.update(part)

        sleeves = {c: Sleeve(as_frame(cand_weights[c], inp), CANDIDATE_GROUP) for c in CANDIDATES_24}
        sleeves.update({name: e.sleeve for name, e in entries.items()})
        extras = {
            "ortho_cols": ortho_cols,
            B_TABLE: b_table,
            PRECHECK_TABLE: precheck,
            ABLATION_TABLE: ablation,
            "picks": picks,  # G prefix -> base sleeve
            "flagship": flagship,
            "oos_selected": oos_selected,  # sleeves built on an OOS pick, in sleeve order
        }
        return StrategyResult(sleeves, extras)

    def _oos_sharpe(self, entry: Entry) -> float:
        """RPS:195-197: the net daily Sharpe on rows from `warmup` on, annualized."""
        r = entry.bt["net"].iloc[self.warmup :]
        return float(r.mean() / (r.std(ddof=1) + _SHARPE_EPS) * math.sqrt(ANN_DAYS))

    # --- Method A (MA:26-159) ---

    def _method_a(
        self, inp: PortfolioInputs, cand_weights: dict[str, np.ndarray], ret_net_df: pd.DataFrame
    ) -> dict[str, Entry]:
        dates = inp.dates
        out: dict[str, Entry] = {}

        def add_static(name: str, wmap: dict[str, float]) -> None:
            sched = al.static_schedule(dates, wmap)
            out[name] = Entry(*co.run_consolidated_strategy(A_GROUP, sched, cand_weights, inp))

        add_static("A1_EW_All24", {c: 1.0 / len(CANDIDATES_24) for c in CANDIDATES_24})
        add_static("A2_EW_1d16", {c: 1.0 / len(CANDIDATES_1D_16) for c in CANDIDATES_1D_16})
        for role in self.ROLES:
            cols = [f"{role}__{s}" for s in co.RULES]
            add_static(f"A3_EW_Exp_{role}", {c: 1.0 / len(cols) for c in cols})
        for fam in A4_FAMILIES:
            cols = [f"{e}__{fam}" for e in self.ROLES]
            add_static(f"A4_EW_Fam_{fam}", {c: 1.0 / len(cols) for c in cols})
        for name, (c1, c2) in A_PAIRS.items():
            add_static(name, {c1: 0.50, c2: 0.50})

        # A8: the best cross-role pair on the warmup rows (MA:94-114).
        w_ret = ret_net_df.iloc[: self.warmup]
        w_sh = (w_ret.mean() / (w_ret.std(ddof=1) + _SHARPE_EPS)) * math.sqrt(ANN_DAYS)
        top_pool = w_sh[w_sh > A8_MIN_SHARPE].index.tolist() or list(CANDIDATES_24)
        cmat = w_ret[top_pool].corr()
        best_pair = A8_DEFAULT_PAIR
        best_score = A8_NO_SCORE
        for i, c1 in enumerate(top_pool):
            for c2 in top_pool[i + 1 :]:
                if c1.split("__")[0] == c2.split("__")[0]:
                    continue
                sc = 0.5 * (float(w_sh[c1]) + float(w_sh[c2])) - A8_CORR_PENALTY * float(cmat.loc[c1, c2])
                if sc > best_score:
                    best_score = sc
                    best_pair = (c1, c2)
        add_static("A8_Discovered_LowCorr_Pair", {best_pair[0]: 0.50, best_pair[1]: 0.50})

        # A9: 50/50 of two candidates rebalanced every 5 rows, clipped, no schedule (MA:116-159).
        W_5d_t5, W_5d_t1 = (
            co.non_overlapping_rebal_weights(
                pd.DataFrame(cand_weights[leg], index=dates, columns=inp.sec_ids), inp.ret1d, stride=A9_STRIDE
            ).to_numpy(dtype=np.float64)
            for leg in A9_LEGS
        )
        W_5d_blend = co.apply_portfolio_constraints(0.50 * W_5d_t5 + 0.50 * W_5d_t1, max_single_w=A9_MAX_W)
        W_df = as_frame(W_5d_blend, inp)
        out["A9_Corr5dRebal_Pair_t5_t1"] = Entry(Sleeve(W_df, A9_GROUP, None), inp.simulate(W_df, inp))
        return out

    # --- Method B (MB:19-157) ---

    def _method_b(self, inp: PortfolioInputs) -> tuple[dict[str, Entry], pd.DataFrame]:
        dates = inp.dates
        r1_df = inp.ret1d
        sig_df = inp.sigma_prev
        beta_df = inp.beta_prev

        def _xs_z(df: pd.DataFrame) -> pd.DataFrame:
            return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1).clip(lower=Z_STD_FLOOR), axis=0)

        def _xs_rank(df: pd.DataFrame) -> pd.DataFrame:
            return df.rank(axis=1, pct=True) - 0.5

        z_raw, z_risk1, z_risk5 = (_xs_z(inp.scores[r]) for r in self.ROLES)
        rk_raw, rk_risk1, rk_risk5 = (_xs_rank(inp.scores[r]) for r in self.ROLES)

        # λ grid on the 1-day blend, BetaNeu InvVol Buf, linear cost only (no impact, no rf) (MB:54-66).
        grid_rets: dict[float, np.ndarray] = {}
        for lam in LAMBDA_GRID:
            sc_g = lam * z_raw + (1.0 - lam) * z_risk1
            inv_vol_g = (1.0 / sig_df).where(sc_g.notna()).fillna(0.0)
            w_g = co.strat_top10_buf(co.neutralize_beta(sc_g, beta_df), inv_vol_g).to_numpy(dtype=np.float64)
            bt_g = inp.simulate(as_frame(w_g, inp), inp, use_rf=False, impact=False, **METHOD_B_SIM)
            grid_rets[lam] = bt_g["net"].to_numpy(dtype=np.float64)

        lam_series = walk_forward_lambda(grid_rets, len(dates), self.warmup, self.purge)
        sc_wf_opt = z_raw.mul(lam_series, axis=0) + z_risk1.mul(1.0 - lam_series, axis=0)
        blended_scores = {
            "B1_ScoreEW_Rank_1d": 0.5 * rk_raw + 0.5 * rk_risk1,
            "B2_ScoreEW_Z_1d": 0.5 * z_raw + 0.5 * z_risk1,
            "B3_ScoreWF_Opt_1d": sc_wf_opt,
            "B4_ScoreEW_Z_All3": (z_raw + z_risk1 + z_risk5) / 3.0,
            "B5_ScoreEW_Rank_All3": (rk_raw + rk_risk1 + rk_risk5) / 3.0,
        }
        all_score_sets: dict[str, pd.DataFrame] = {
            **{f"Standalone_{r}": inp.scores[r] for r in self.ROLES},
            **blended_scores,
        }

        # Every score set x rule into the decomposition table; blends x key rules are promoted (MB:96-150).
        decomp_rows = []
        promoted: dict[str, Entry] = {}
        for sc_name, sc_df in all_score_sets.items():
            w_dict = co.build_8_strategies_for_score(sc_df, r1_df, sig_df, beta_df, hold_days=self.hold_days)
            for sname in co.RULES:
                W_np = w_dict[sname].to_numpy(dtype=np.float64)
                W_df = as_frame(W_np, inp)
                bt = inp.simulate(W_df, inp, **METHOD_B_SIM)
                r_oos = bt["net"].iloc[self.warmup :]
                nav = (1.0 + r_oos).cumprod()
                mdd = float(-(nav / np.maximum.accumulate(np.maximum(nav, 1.0)) - 1.0).min() * 100.0)
                cagr = float((nav.iloc[-1] ** (ANN_DAYS / len(r_oos)) - 1.0) * 100.0)
                sh = float(r_oos.mean() / (r_oos.std(ddof=1) + _SHARPE_EPS) * math.sqrt(ANN_DAYS))
                tvr = float(bt["traded"].iloc[self.warmup :].mean() * 100.0)
                decomp_rows.append(
                    {
                        "Score_Source": sc_name,
                        "Construction": sname,
                        "Is_Blended": not sc_name.startswith("Standalone_"),
                        "OOS_Net2_Sharpe": round(sh, 4),
                        "OOS_CAGR(%)": round(cagr, 2),
                        "OOS_MaxDD(%)": round(mdd, 2),
                        "OOS_Turnover(%)": round(tvr, 2),
                    }
                )
                if sc_name in blended_scores and sname in B_KEY_CONSTRUCTIONS:
                    promoted[f"{sc_name}__{sname}"] = Entry(Sleeve(W_df, B_GROUP, None), bt)
        return promoted, pd.DataFrame(decomp_rows)

    # --- Method D (MD:25-180) ---

    def _method_d(
        self,
        inp: PortfolioInputs,
        cand_weights: dict[str, np.ndarray],
        ret_net_df: pd.DataFrame,
        ortho_cols: list[str],
    ) -> dict[str, Entry]:
        pools = {"1d16": list(CANDIDATES_1D_16), "All24": list(CANDIDATES_24), "Ortho": ortho_cols}
        out: dict[str, Entry] = {}
        for pname, cols in pools.items():
            R_df = ret_net_df[cols]
            for prefix, group, solve in _d_recipes(D_CAPS[pname], full=pname in D_FULL_POOLS):
                sched = al.causal_wf_schedule(R_df, inp.dates, solve, warmup=self.warmup, purge=self.purge)
                out[f"{prefix}_{pname}"] = Entry(*co.run_consolidated_strategy(group, sched, cand_weights, inp))
        return out


    # --- Method E (ME:24-236) ---

    def _method_e(
        self,
        inp: PortfolioInputs,
        cand_weights: dict[str, np.ndarray],
        ret_net_df: pd.DataFrame,
        ortho_cols: list[str],
    ) -> dict[str, Entry]:
        dates = inp.dates
        R_df = ret_net_df[ortho_cols]
        N = len(ortho_cols)

        # E6's regime inputs, read at row t - 1 (ME:39-48).
        ew_mkt = inp.ew_mkt_1d.reindex(dates).fillna(0.0).to_numpy(dtype=np.float64)
        vol20_mkt = pd.Series(ew_mkt).rolling(E_MKT_WINDOW).std().to_numpy(dtype=np.float64) * math.sqrt(ANN_DAYS)
        xs_disp = inp.ret1d.std(axis=1, skipna=True).rolling(E_MKT_WINDOW).mean().to_numpy(dtype=np.float64)
        low_turn_mask = np.array([any(tag in c for tag in E_LOW_TURNOVER_TAGS) for c in ortho_cols], dtype=float)

        def roll_perf_solve(X: np.ndarray, wp: np.ndarray, t: int) -> np.ndarray:
            sh = np.mean(X, axis=0) / (np.std(X, axis=0, ddof=1) + _SHARPE_EPS) * math.sqrt(ANN_DAYS)
            iv = al.solve_inv_vol(X, w_max=E_CAP)
            tilt = np.exp(0.35 * np.clip(sh - np.median(sh), -2.0, 2.0))  # parity: ME:116
            return al.project_simplex_bounded(iv * tilt, w_max=E_CAP, w_min=E_W_MIN)

        def dd_aware_solve(X: np.ndarray, wp: np.ndarray, t: int) -> np.ndarray:
            base = al.solve_erc(al.ledoit_wolf_cov(X), w_max=E_CAP)
            nav = np.cumprod(1.0 + np.clip(X, -0.5, 1.0), axis=0)  # parity: ME:142
            hwm = np.maximum.accumulate(np.maximum(nav, 1.0), axis=0)
            cur_dd = -(nav[-1] / hwm[-1] - 1.0)
            pen = np.exp(-8.0 * np.clip(cur_dd, 0.0, 0.25))  # parity: ME:145
            return al.project_simplex_bounded(base * pen, w_max=E_CAP, w_min=E_W_MIN)

        def regime_solve(X: np.ndarray, wp: np.ndarray, t: int) -> np.ndarray:
            base = al.solve_erc(al.ledoit_wolf_cov(X), w_max=E_CAP)
            v_hist, d_hist = vol20_mkt[: max(t - 1, 20)], xs_disp[: max(t - 1, 20)]  # parity: ME:175
            v_now, d_now = vol20_mkt[t - 1], xs_disp[t - 1]
            hi_vol = np.isfinite(v_now) and v_now > np.nanpercentile(v_hist, E_REGIME_VOL_PCT)
            hi_disp = np.isfinite(d_now) and d_now > np.nanpercentile(d_hist, E_REGIME_DISP_PCT)
            tilt = np.ones(N, dtype=np.float64)
            if hi_vol:
                tilt = np.where(low_turn_mask > 0.5, 1.25, 0.80)  # parity: ME:181
            elif hi_disp:
                tilt = np.where(low_turn_mask < 0.5, 1.20, 0.85)  # parity: ME:183
            return al.project_simplex_bounded(base * tilt, w_max=E_CAP, w_min=E_W_MIN)

        def corr_aware_solve(X: np.ndarray, wp: np.ndarray, t: int) -> np.ndarray:
            cov = al.ledoit_wolf_cov(X)
            base = al.solve_erc(cov, w_max=E_CAP)
            sd = np.sqrt(np.maximum(np.diag(cov), 1e-12))  # parity: ME:210
            C = np.clip(cov / np.outer(sd, sd), -0.99, 0.99)  # parity: ME:211
            avg_c = (C.sum(axis=1) - 1.0) / max(N - 1, 1)
            pen = np.exp(-0.75 * np.maximum(avg_c, 0.0))  # parity: ME:213
            return al.project_simplex_bounded(base * pen, w_max=E_CAP, w_min=E_W_MIN)

        # (name, solve, roll_window, ema_alpha, hyst_tau), in v27's order (ME:50-235).
        recipes = (
            ("E1_RollInvVol_63d_Hyst", lambda X, wp, t: al.solve_inv_vol(X, w_max=E_CAP), 63, 0.35, 0.015),
            (
                "E2_RollERC_126d_Hyst",
                lambda X, wp, t: al.solve_erc(al.ledoit_wolf_cov(X), w_max=E_CAP),
                126,
                0.30,
                0.015,
            ),
            (
                "E3_RollMinVar_126d_Hyst",
                lambda X, wp, t: al.solve_min_var(al.ledoit_wolf_cov(X), w_max=E_CAP, l2_reg=0.15),
                126,
                0.30,
                0.015,
            ),
            ("E4_RollPerfTilt_63d", roll_perf_solve, 63, 0.30, 0.02),
            ("E5_DrawdownAware_ERC", dd_aware_solve, 126, 0.30, 0.015),
            ("E6_RegimeAware_DispVol", regime_solve, 126, 0.25, 0.015),
            ("E7_CorrAware_ERC", corr_aware_solve, 126, 0.30, 0.015),
        )  # parity: ME:56-58, 77-79, 95-100, 125-127, 154-156, 192-194, 222-224
        out: dict[str, Entry] = {}
        for name, solve, roll, ema, hyst in recipes:
            sched = al.causal_wf_schedule(
                R_df,
                dates,
                solve,
                warmup=self.warmup,
                purge=self.purge,
                roll_window=roll,
                ema_alpha=ema,
                hyst_tau=hyst,
            )
            out[name] = Entry(*co.run_consolidated_strategy(E_GROUP, sched, cand_weights, inp))
        return out

    # --- Ablations (AB:20-114) ---

    def _ablations(
        self,
        inp: PortfolioInputs,
        cand_weights: dict[str, np.ndarray],
        ret_net_df: pd.DataFrame,
        flagship: Entry,
    ) -> pd.DataFrame:
        """v27's tab10_ablation_study: OOS stats of ERC over candidate subsets, EW and the flagship, each against the
        reference ERC over all 24. Its books are not sleeves (v27 reports only this table)."""
        dates = inp.dates

        def erc(cols: list[str], cap: float) -> Entry:
            sch = al.causal_wf_schedule(
                ret_net_df[cols],
                dates,
                lambda X, wp, t: al.solve_erc(al.ledoit_wolf_cov(X), w_max=cap),
                warmup=self.warmup,
                purge=self.purge,
            )
            return Entry(*co.run_consolidated_strategy(ABLATION_GROUP, sch, cand_weights, inp))

        ref = _oos_stats(erc(list(CANDIDATES_24), ABL_REF_CAP).bt, self.warmup)
        abl_specs = {
            "Baseline_ERC_All24": None,
            "Drop_BetaNeu": [c for c in CANDIDATES_24 if "BetaNeu" not in c],
            "Drop_InvVol": [c for c in CANDIDATES_24 if "InvVol" not in c],
            "Drop_Buffer": [c for c in CANDIDATES_24 if "Buf" not in c],
            "Drop_HOLD5": [c for c in CANDIDATES_24 if "HOLD5" not in c],
            "Drop_risk_t1": [c for c in CANDIDATES_24 if not c.startswith("risk_t1__")],
            "Drop_raw_t1": [c for c in CANDIDATES_24 if not c.startswith("raw_t1__")],
            "Drop_risk_t5": [c for c in CANDIDATES_24 if not c.startswith("risk_t5__")],
        }  # parity: AB:73-82
        rows = []
        for label, cols in abl_specs.items():
            stats = ref if cols is None else _oos_stats(erc(cols, ABL_DROP_CAP).bt, self.warmup)
            rows.append(_ablation_row(label, stats, ref))
        ew_sched = al.static_schedule(dates, {c: 1.0 / len(CANDIDATES_24) for c in CANDIDATES_24})
        _, ew_bt = co.run_consolidated_strategy(ABLATION_GROUP, ew_sched, cand_weights, inp)
        rows.append(_ablation_row("Replace_CovOpt_With_EW", _oos_stats(ew_bt, self.warmup), ref))
        rows.append(_ablation_row("Final_Flagship_Full", _oos_stats(flagship.bt, self.warmup), ref))
        return pd.DataFrame(rows)


def _named(built: Mapping[str, Any], name: str, what: str) -> str:
    """`name` when the recipe built it; v27 names this sleeve (RPS:200, 214-217), so another one under the parity names
    would be a silent change of recipe."""
    if name not in built:
        raise RuntimeError(f"v27_suite: the {what} {name!r} was not built; built {sorted(built)}")
    return name


def check_overlay(overlay: Mapping[str, Any]) -> Overlay:
    """`strategy.params.overlay` as Method G's limits: exactly OVERLAY_KEYS, `vol_scale` exactly {min, max} with
    0 < min <= max, every value a finite number > 0. ConfigError otherwise."""
    if not isinstance(overlay, Mapping):
        raise ConfigError(f"v27_suite: overlay must be a mapping of {list(OVERLAY_KEYS)}, got {overlay!r}")
    if missing := [k for k in OVERLAY_KEYS if k not in overlay]:
        raise ConfigError(f"v27_suite: overlay is missing {missing}")
    if unknown := sorted(set(overlay) - set(OVERLAY_KEYS)):
        raise ConfigError(f"v27_suite: overlay has unknown keys {unknown}; it takes exactly {list(OVERLAY_KEYS)}")
    vol_scale = overlay["vol_scale"]
    if not isinstance(vol_scale, Mapping) or set(vol_scale) != set(VOL_SCALE_KEYS):
        raise ConfigError(f"v27_suite: overlay.vol_scale must have exactly the keys min and max, got {vol_scale!r}")

    def number(label: str, v: Any) -> float:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            raise ConfigError(f"v27_suite: overlay.{label} must be a finite number > 0, got {v!r}")
        return float(v)

    lo, hi = number("vol_scale.min", vol_scale["min"]), number("vol_scale.max", vol_scale["max"])
    if lo > hi:
        raise ConfigError(f"v27_suite: overlay.vol_scale min {lo} is above max {hi}")
    return Overlay(
        target_vol=number("target_vol", overlay["target_vol"]),
        vol_scale_min=lo,
        vol_scale_max=hi,
        max_gross=number("max_gross", overlay["max_gross"]),
        max_single_w=number("max_single_w", overlay["max_single_w"]),
        max_abs_beta=number("max_abs_beta", overlay["max_abs_beta"]),
        max_sector_net=number("max_sector_net", overlay["max_sector_net"]),
        max_adv_frac=number("max_adv_frac", overlay["max_adv_frac"]),
    )


def persistence_precheck(ret_net_df: pd.DataFrame, purge: int, ann_days: float) -> pd.DataFrame:
    """v27's tab05_dynamic_persistence_precheck (SP:35-95): does a sleeve's past Sharpe (lookback rows ending `purge`
    rows back) rank its forward Sharpe? A diagnostic over the full sample: it reads forward returns by design."""
    rows = []
    R = ret_net_df.to_numpy(dtype=np.float64)
    T, _ = R.shape
    for lb in PRECHECK_LOOKBACKS:
        for fwd in PRECHECK_FORWARDS:
            cs_corrs = []
            top_f_sh, bot_f_sh = [], []
            for t in range(lb + purge, T - fwd, fwd):
                past = R[t - lb - purge : t - purge]
                fut = R[t : t + fwd]
                p_sh = np.mean(past, axis=0) / (np.std(past, axis=0, ddof=1) + _SHARPE_EPS) * math.sqrt(ann_days)
                f_sh = np.mean(fut, axis=0) / (np.std(fut, axis=0, ddof=1) + _SHARPE_EPS) * math.sqrt(ann_days)
                if np.std(p_sh) > PRECHECK_STD_EPS and np.std(f_sh) > PRECHECK_STD_EPS:
                    cs_corrs.append(float(np.corrcoef(p_sh, f_sh)[0, 1]))
                rk = np.argsort(p_sh)
                top_f_sh.append(float(np.mean(f_sh[rk[-PRECHECK_TAIL:]])))
                bot_f_sh.append(float(np.mean(f_sh[rk[:PRECHECK_TAIL]])))
            arr = np.asarray(cs_corrs, dtype=np.float64)
            rows.append(
                {
                    "Lookback(d)": lb,
                    "Forward(d)": fwd,
                    "N_Periods": len(arr),
                    "Mean_RankIC": round(float(arr.mean()), 4),
                    "IC_tstat": round(
                        float(arr.mean() / (arr.std(ddof=1) / math.sqrt(max(len(arr), 1)) + _SHARPE_EPS)), 2
                    ),
                    "Pos_IC_Frac(%)": round(float((arr > 0).mean() * 100.0), 1),
                    "TopQuartile_FwdSh": round(float(np.mean(top_f_sh)), 3),
                    "BotQuartile_FwdSh": round(float(np.mean(bot_f_sh)), 3),
                    "Spread_TopMinusBot": round(float(np.mean(top_f_sh) - np.mean(bot_f_sh)), 3),
                    "Verdict": "Persistence"
                    if np.mean(arr) > PRECHECK_VERDICT_IC
                    else ("MeanReversion" if np.mean(arr) < -PRECHECK_VERDICT_IC else "Neutral"),
                }
            )
    return pd.DataFrame(rows)


class _OosStats(NamedTuple):
    sharpe: float
    cagr: float
    mdd: float
    turnover: float


def _oos_stats(bt: dict[str, pd.Series], warmup: int) -> _OosStats:
    """AB:36-43 (and AB:65-71 for the reference): net Sharpe, CAGR %, max drawdown % and mean turnover % on rows from
    `warmup` on."""
    r = bt["net"].iloc[warmup:]
    nav = (1.0 + r).cumprod()
    cagr = float((nav.iloc[-1] ** (ANN_DAYS / len(r)) - 1.0) * 100.0)
    mdd = float(-(nav / np.maximum.accumulate(np.maximum(nav, 1.0)) - 1.0).min() * 100.0)
    sh = float(r.mean() / (r.std(ddof=1) + _SHARPE_EPS) * math.sqrt(ANN_DAYS))
    tvr = float(bt["traded"].iloc[warmup:].mean() * 100.0)
    return _OosStats(sh, cagr, mdd, tvr)


def _ablation_row(label: str, s: _OosStats, ref: _OosStats) -> dict[str, Any]:
    """AB:44-53."""
    return {
        "Ablation": label,
        "OOS_Net2_Sharpe": round(s.sharpe, 4),
        "Delta_Sharpe": round(s.sharpe - ref.sharpe, 4),
        "OOS_CAGR(%)": round(s.cagr, 2),
        "Delta_CAGR(%)": round(s.cagr - ref.cagr, 2),
        "OOS_MaxDD(%)": round(s.mdd, 2),
        "Delta_MaxDD(%)": round(s.mdd - ref.mdd, 2),
        "OOS_Turnover(%)": round(s.turnover, 2),
    }


def walk_forward_lambda(grid_rets: Mapping[float, np.ndarray], T: int, warmup: int, purge: int) -> np.ndarray:
    """Method B's λ per row (MB:67-78): 0.5 before `warmup`; at warmup and every 63 rows after, the λ of LAMBDA_GRID
    whose grid net returns on rows [0, max(t - purge, 20)) have the best daily Sharpe (first wins a tie)."""
    lam_series = np.full(T, LAMBDA_DEFAULT, dtype=np.float64)
    for t in range(warmup, T):
        if t == warmup or ((t - warmup) % LAMBDA_REFIT == 0):
            end_i = max(t - purge, LAMBDA_MIN_HISTORY)
            best_lam, best_sh = LAMBDA_DEFAULT, LAMBDA_NO_SCORE
            for lam in LAMBDA_GRID:
                seg = grid_rets[lam][:end_i]
                sh = float(np.mean(seg) / (np.std(seg, ddof=1) + _SHARPE_EPS))
                if sh > best_sh:
                    best_sh, best_lam = sh, lam
            lam_series[t:] = best_lam
    return lam_series


def _d_recipes(m: float, *, full: bool) -> list[tuple[str, str, Callable[[np.ndarray, np.ndarray, int], np.ndarray]]]:
    """Method D's (name prefix, group, solve(history, w_curr, t)) in v27's order (MD:46-178), capped at `m`: D1, D2
    on every pool; D3-D7 on the 1d16 and Ortho pools only."""
    recipes = [
        ("D1_ExpInvVol", D_RISK_GROUP, lambda X, wp, t: al.solve_inv_vol(X, w_max=m)),
        ("D2_ExpERC_LW", D_RISK_GROUP, lambda X, wp, t: al.solve_erc(al.ledoit_wolf_cov(X), w_max=m)),
    ]
    if full:
        recipes += [
            (
                "D3_ExpMinVar_LW",
                D_RISK_GROUP,
                lambda X, wp, t: al.solve_min_var(al.ledoit_wolf_cov(X), w_max=m, l2_reg=D_MINVAR_L2),
            ),
            (
                "D4_ExpCovCorrShrink",
                D_RISK_GROUP,
                lambda X, wp, t: al.solve_min_var(al.cov_corr_shrink(X, D_CORR_SHRINK), w_max=m, l2_reg=D_MINVAR_L2),
            ),
            (
                "D5_ExpMaxSharpe_BS",
                D_RETURN_GROUP,
                lambda X, wp, t: al.solve_max_sharpe(
                    al.bayes_stein_mu(X, al.ledoit_wolf_cov(X)), al.ledoit_wolf_cov(X), w_max=m
                ),
            ),
            (
                "D6_ExpMeanCVaR95_LP",
                D_RETURN_GROUP,
                lambda X, wp, t: al.solve_mean_cvar_lp(
                    X[-D_CVAR_ROWS:], al.bayes_stein_mu(X, al.ledoit_wolf_cov(X)), w_max=m
                ),
            ),
            (
                "D7_ExpRegRetRisk",
                D_RETURN_GROUP,
                lambda X, wp, t: al.solve_regularized_return_risk(
                    al.bayes_stein_mu(X, al.ledoit_wolf_cov(X)), al.ledoit_wolf_cov(X), wp, w_max=m
                ),
            ),
        ]
    return recipes

