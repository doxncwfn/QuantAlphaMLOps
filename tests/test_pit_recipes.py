"""pit_recipes (the "v27 fixed" notebook's portfolio helpers qam cannot reuse, notes-p5 §6.2 "port" rows, §7.1-7.3)
against the notebook (oracles/nb_v27_fixed_298035e), bit for bit:

- crafted `nb_units` calls with the edge cases of notes-p5 §8.3 (a sector change mid-panel and binding caps, an
  infeasible ERC cap, a short and a floored ERC warmup, thin and flat days with and without the vol target, a constant
  extra neutral matrix, PCA with n_pca > N);
- the same ports on the notebook's own CTX (nb_pf_crafted), against the books and schedules of its portfolio stage;
- the §6.2 "reuse" claims: qam's own helpers equal their notebook counterparts, on crafted units and on that CTX.
  `al.ledoit_wolf_cov` and `pf.lo_hac_sharpe` do not (another BLAS kernel; Python's compensated float `sum`), so
  they are ported (test_ledoit_wolf_cov_units, test_lo_hac_sharpe_units).

Each units case is called on both sides with one argument dict. Frame arguments reach the notebook through parquet
(column-major), so the qam side gets the same read-back frames: the layout decides later bits (notes-p3 §9.2).
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from qam.portfolio import allocation as al
from qam.portfolio import construction as co
from qam.portfolio import performance as pf
from qam.portfolio.strategies import cost_resilient as cr
from qam.portfolio.strategies import pit_recipes as pr
from qam.portfolio.inputs import load_inputs_pit
from qam.portfolio.strategies.base import KNOWN_ROLE_TARGETS
from tests.oracle.nb298 import NB_ROLES, load_npz, run_nb_units
from tests.oracle.nb298_driver import read_frame, write_frame
from tests.oracle.parity import assert_bitexact

# --- crafted units (notes-p5 §8.3, the nb_units row) ----------------------------------------------------------------

SEED = 20261201
T_U, N_U = 120, 30
THIN_ROWS = (0, 35, 70)  # 12 finite scores: below the ADMMs' 20 (35: VT on, before 63; 70: after)
FLAT_ROW = 50  # every score equal: sd 0, the solvers hold the drift


def _dates(T: int) -> np.ndarray:
    return pd.bdate_range("2016-07-01", periods=T).to_numpy().astype("datetime64[s]")


def _frame(values: np.ndarray, columns=None) -> pd.DataFrame:
    T, N = values.shape
    cols = pd.Index(np.arange(10001, 10001 + N, dtype=np.int64), name="security_id") if columns is None else columns
    return pd.DataFrame(values, index=pd.DatetimeIndex(_dates(T), name="date"), columns=cols)


def _sectors(rng, T: int, N: int) -> np.ndarray:
    """int8 codes as CTX.sectors holds them. Half-way five names move; two go to code 11, unseen before, and code 0
    loses its last name on some rows, so a one-hot row is empty there."""
    sec = np.tile(rng.choice(np.array([0, 2, 5, 9], dtype=np.int8), size=N), (T, 1))
    sec[T // 2 :, :5] = np.array([11, 11, 2, 9, 5], dtype=np.int8)
    sec[T // 3 : T // 2, sec[0] == 0] = 9
    return sec.astype(np.int8)


def _panel(rng, T: int = T_U, N: int = N_U) -> dict[str, np.ndarray]:
    sigma = rng.uniform(0.002, 0.30, (T, N))  # outside [0.005, 0.20] on both sides
    sigma[rng.random((T, N)) < 0.05] = np.nan
    beta = rng.normal(1.0, 0.4, (T, N))
    beta[rng.random((T, N)) < 0.05] = np.nan
    adv = np.exp(rng.normal(np.log(8e6), 1.2, (T, N)))  # some below the 1e6 floor; the 5 % band binds
    adv[rng.random((T, N)) < 0.05] = np.nan
    r1 = rng.normal(0.0, 0.02, (T, N))  # filled, as the notebook's r1_np
    return {"sigma": sigma, "beta": beta, "adv": adv, "r1": r1, "sec": _sectors(rng, T, N)}


def _scores(rng, T: int = T_U, N: int = N_U) -> pd.DataFrame:
    S = rng.normal(0.0, 1.0, (T, N))
    S[rng.random((T, N)) < 0.08] = np.nan
    for t in THIN_ROWS:
        S[t, 12:] = np.nan
    S[FLAT_ROW] = 0.3
    return _frame(S)


def _constraint_book(rng, p: dict) -> np.ndarray:
    T, N = p["r1"].shape
    W = rng.normal(0.0, 0.02, (T, N))
    W[p["sec"] == 2] += 0.03  # sector nets beyond +-0.15 on both sides
    W[p["sec"] == 5] -= 0.03
    W[:, :3] += 0.04  # the single-name clip binds
    W[10:13, 6:] = 0.0  # fewer than 10 active names: the beta step skips these rows
    W[rng.random((T, N)) < 0.04] = np.nan
    return W


def _overlay_inputs(rng) -> dict[str, np.ndarray]:
    T, N = 150, N_U
    p = _panel(rng, T, N)
    W0 = rng.normal(0.0, 1.0, (T, N))
    W0 = 1.8 * W0 / np.abs(W0).sum(axis=1, keepdims=True)
    r1 = rng.normal(0.0, 0.02, (T, N))
    r1[70:100] -= 0.012 * np.sign(W0[70:100])  # a drawdown deep enough for the DD and CVaR scales
    return {"W0": W0, "r1_np": r1, "adv_np": p["adv"], "beta_np": p["beta"], "sectors_2d": p["sec"]}


def _covs(rng) -> list[tuple[np.ndarray, float]]:
    out = []
    for i in range(24):
        N = int(rng.integers(2, 11))
        A = rng.normal(0.0, 1.0, (N, N + 3))
        cov = (A @ A.T) / (N + 3) * 1e-4 + np.diag(rng.uniform(1e-6, 4e-4, N))
        out.append((cov, float((0.20, 0.40, 0.45, 0.60, 0.65)[i % 5])))
    # Infeasible caps (N * w_max < 1): SLSQP fails, the start is clipped and renormalized above the cap.
    for N, w_max in ((3, 0.2), (4, 0.2), (6, 0.15)):
        A = rng.normal(0.0, 1.0, (N, N))
        out.append(((A @ A.T) * 1e-4 + np.eye(N) * 1e-5, w_max))
    out.append((np.array([[2.5e-4]]), 0.45))  # one sleeve
    return out


def _erc_returns(rng, T: int, N: int) -> pd.DataFrame:
    R = rng.normal(3e-4, 0.01, (T, N)) + rng.normal(0.0, 0.006, (T, 1))
    R[:, 1] *= 2.5
    R[rng.random((T, N)) < 0.02] = np.nan
    return _frame(R, columns=pd.Index([f"s{j}" for j in range(N)]))


def _vt_panel(seed: int = 2, T: int = 100, N: int = 40, calm: int = 45) -> dict:
    """Calm returns, then a shock. The factor ADMM's book grows past its caps while trading is free (ADV 1e9); after
    the shock the vol target falls in one step (vol_ema 1) while the ADV band (ADV below the 1e6 floor: 0.0025 per
    name per day) keeps the book large, so `max(1.25·tgt, 2.00)` binds on both of its branches."""
    rng = np.random.default_rng(seed)
    sigma = rng.uniform(0.01, 0.03, (T, N))
    beta = rng.normal(1.0, 0.3, (T, N))
    adv = np.full((T, N), 1e9)
    adv[calm:] = 5e5
    r1 = rng.normal(0.0, 1.0, (T, N)) * np.r_[np.full(calm, 0.002), np.full(T - calm, 0.05)][:, None]
    S = rng.normal(0.0, 1.0, (T, N))
    S[rng.random((T, N)) < 0.03] = np.nan
    return {"sigma": sigma, "beta": beta, "adv": adv, "r1": r1, "sec": _sectors(rng, T, N), "scores": _frame(S)}


VT_CAP = {"base_gross": 8.0, "l1_cost_bps": 2.0, "vol_target_ann": 0.04, "vol_scale_bounds": (0.15, 1.80),
          "vol_ema": 1.0, "vol_deadband": 0.0, "max_single_w": 0.10, "max_gross": 3.0}  # fmt: skip


def _gross_cases(W_c: np.ndarray, p: dict) -> dict:
    """Cases where every gross cap binds (review fix 1): the books are wider or larger than the parity cases', whose
    0.025 box on 30 names keeps every gross below 0.75."""
    cases: dict[str, dict] = {}
    W_big = 0.12 * np.sign(np.random.default_rng(SEED + 2).normal(0.0, 1.0, W_c.shape))  # clipped to 0.10: gross 3.0
    W_big[np.isnan(W_c)] = np.nan
    full = {"beta_np": p["beta"], "sectors_2d": p["sec"], "adv_np": p["adv"], "r1d_np": p["r1"]}
    cases["gross_cons"] = {"fn": "_apply_constraints_pit", "arrays": {"W_in": W_big, **full},
                           "kwargs": {"max_single_w": 0.10}}  # fmt: skip
    cases["gross_cons_noadv"] = {"fn": "_apply_constraints_pit",
                                 "arrays": {"W_in": W_big, "beta_np": p["beta"], "sectors_2d": p["sec"]},
                                 "kwargs": {"max_single_w": 0.10, "max_adv_frac": None}}  # fmt: skip
    cases["gross_ret150"] = {
        "fn": "_apply_constraints_pit",
        "arrays": {"W_in": 1.5 * W_big, "adv_np": p["adv"], "r1d_np": p["r1"]},
        "kwargs": {"max_single_w": 0.10, "max_gross": 2.40, "max_abs_beta": None, "max_sector_net": None,
                   "max_adv_frac": 0.05},
    }  # fmt: skip

    v = _vt_panel()
    free = {"sigma": v["sigma"], "beta": v["beta"], "sec": v["sec"], "r1": v["r1"], "adv": np.full_like(v["adv"], 1e9)}
    cases["gross_l1"] = {  # base gross 6 aims past the default 2.00 cap
        "fn": "_solve_admm_l1",
        "arrays": {"sigma_np": free["sigma"], "beta_np": free["beta"], "sec_2d": free["sec"], "r1_np": free["r1"],
                   "adv_np": free["adv"]},
        "frames": {"score_df": v["scores"]},
        "kwargs": {"base_gross": 6.0, "max_single_w": 0.10},
    }  # fmt: skip
    f_arr = {"sigma_mat": v["sigma"], "beta_mat": v["beta"], "sec_2d": v["sec"], "r1_mat": v["r1"]}
    cases["gross_fadmm_vt"] = {"fn": "solve_factor_risk_admm", "arrays": {**f_arr, "adv_mat": v["adv"]},
                               "frames": {"score_df": v["scores"]}, "kwargs": VT_CAP}  # fmt: skip
    cases["gross_fadmm_plain"] = {"fn": "solve_factor_risk_admm", "arrays": {**f_arr, "adv_mat": free["adv"]},
                                  "frames": {"score_df": v["scores"]},
                                  "kwargs": {"base_gross": 8.0, "max_single_w": 0.10}}  # fmt: skip
    cases["gross_cf"] = {"fn": "solve_closed_form_l2_pca", "arrays": f_arr, "frames": {"score_df": v["scores"]},
                         "kwargs": {"base_gross": 6.0, "max_single_w": 0.10}}  # fmt: skip

    # 120 names: the projection's 0.025 box allows a gross of 3.0, and G1's 0.035 clip 4.2.
    rng = np.random.default_rng(SEED + 1)
    w = _panel(rng, 40, 120)
    W_tar = 0.05 * np.sign(rng.normal(0.0, 1.0, (40, 120)))
    cases["gross_proj"] = {"fn": "_solve_admm_proj", "arrays": {"W_tar": W_tar, "beta_np": w["beta"],
                           "sec_2d": w["sec"], "r1_np": w["r1"], "adv_np": np.full((40, 120), 1e9)}}  # fmt: skip
    W0 = rng.normal(0.0, 1.0, (60, 120))
    W0 = 4.0 * W0 / np.abs(W0).sum(axis=1, keepdims=True)
    g = _panel(rng, 60, 120)
    cases["gross_ntb"] = {  # G1's overlay (no gross cap) under the NTB band: the NTB's 1.80 is the only cap
        "fn": "_apply_method_g_overlay",
        "arrays": {"W0": W0, "r1_np": 0.1 * g["r1"], "adv_np": g["adv"], "beta_np": g["beta"], "sectors_2d": g["sec"]},
        "kwargs": {"full_constraints": False, "post_ntb": 0.0008, "ctx": {"__namespace__": {"sectors": "sectors_2d"}}},
    }  # fmt: skip
    return cases


def _unit_cases() -> tuple[dict, list]:
    """(cases at the notebook's WARMUP_DAYS 252 / PURGE_DAYS 6, [(overrides, cases)] for the short warmups)."""
    rng = np.random.default_rng(SEED)
    p = _panel(rng)
    scores = _scores(rng)
    W_c = _constraint_book(rng, p)
    cases: dict[str, dict] = {}

    # _apply_constraints_pit: the full PIT limits, the clip-only call (A1, F4) and the return-oriented call (x1.5).
    full = {"W_in": W_c, "beta_np": p["beta"], "sectors_2d": p["sec"], "adv_np": p["adv"], "r1d_np": p["r1"]}
    cases["cons_full"] = {"fn": "_apply_constraints_pit", "arrays": full}
    cases["cons_sector_only"] = {
        "fn": "_apply_constraints_pit",
        "arrays": {"W_in": W_c, "sectors_2d": p["sec"]},
        "kwargs": {"max_single_w": None, "max_gross": None, "max_abs_beta": None, "max_adv_frac": None},
    }
    cases["cons_clip"] = {
        "fn": "_apply_constraints_pit",
        "arrays": {"W_in": W_c},
        "kwargs": {"max_single_w": 0.05, "max_gross": None, "max_abs_beta": None, "max_sector_net": None,
                   "max_adv_frac": None},
    }  # fmt: skip
    cases["cons_ret150"] = {
        "fn": "_apply_constraints_pit",
        "arrays": {"W_in": 1.5 * W_c, "adv_np": p["adv"], "r1d_np": p["r1"]},
        "kwargs": {"max_single_w": 0.030, "max_gross": 2.40, "max_abs_beta": None, "max_sector_net": None,
                   "max_adv_frac": 0.05},
    }  # fmt: skip

    # _solve_admm_l1 / _solve_admm_proj: thin and flat days hold the drift; 2-D sectors with a mid-panel change.
    admm = {"sigma_np": p["sigma"], "beta_np": p["beta"], "sec_2d": p["sec"], "r1_np": p["r1"], "adv_np": p["adv"]}
    cases["admm_dz80"] = {"fn": "_solve_admm_l1", "arrays": admm, "frames": {"score_df": scores}}
    cases["admm_dz0"] = {
        "fn": "_solve_admm_l1",
        "arrays": admm,
        "frames": {"score_df": scores},
        "kwargs": {"tail_deadzone": 0.0, "l1_cost_bps": 3.0},
    }
    W_tar = 0.02 * rng.normal(0.0, 1.0, (T_U, N_U))
    W_tar[:3, 10:] = 0.0  # 10 active names and no drift yet: held
    W_tar[40, :] = np.nan
    proj = {"W_tar": W_tar, "beta_np": p["beta"], "sec_2d": p["sec"], "r1_np": p["r1"], "adv_np": p["adv"]}
    cases["proj"] = {"fn": "_solve_admm_proj", "arrays": proj, "kwargs": {"l1_weight": 0.0015}}

    # _apply_method_g_overlay: G5 (full), the smoothed NTB8 and G1 (VT only); CTX enters as a namespace.
    ov = _overlay_inputs(rng)
    for name, kw in (
        ("mg_g5", {}),
        ("mg_ntb8", {"smooth_deadband": 0.10, "smooth_ema": 0.30, "post_ntb": 0.0008}),
        ("mg_g1", {"full_constraints": False}),
    ):
        cases[name] = {
            "fn": "_apply_method_g_overlay",
            "arrays": ov,
            "kwargs": {**kw, "ctx": {"__namespace__": {"sectors": "sectors_2d"}}},
        }

    # _solve_erc: random pools, infeasible caps, one sleeve.
    for i, (cov, w_max) in enumerate(_covs(rng)):
        cases[f"erc{i:02d}"] = {"fn": "_solve_erc", "arrays": {"cov": cov}, "kwargs": {"w_max": w_max}}

    # _ledoit_wolf_cov: one column, fewer than 5 rows, a zero target distance, NaN cells, and the expanding
    # histories a schedule feeds it.
    X = rng.normal(0.0, 0.01, (60, 6))
    X[rng.random(X.shape) < 0.05] = np.nan
    for name, arr in (("lw_one", X[:, :1]), ("lw_short", X[:4]), ("lw_flat", np.zeros((30, 4))), ("lw_nan", X)):
        cases[name] = {"fn": "_ledoit_wolf_cov", "arrays": {"X": arr}}
    H = _erc_returns(rng, 80, 4).to_numpy()
    for end in range(20, 80):
        cases[f"lw_h{end}"] = {"fn": "_ledoit_wolf_cov", "arrays": {"X": H[:end]}}

    # The reused signal, construction and statistics helpers (notes-p5 §6.2), beyond the CTX.
    Z = rng.normal(0.0, 1.0, (T_U, 40)) + np.cumsum(rng.normal(0.0, 0.3, (T_U, 40)), axis=0)
    Z[rng.random(Z.shape) < 0.03] = np.nan  # >= 30 common names on most rows: the adaptive phi updates
    Z[20:23, 10:] = np.nan  # rows with fewer: phi holds; names leave and come back
    Z = _frame(Z)
    beta40 = _frame(rng.normal(1.0, 0.4, (T_U, 40)))
    iv40 = _frame(1.0 / rng.uniform(0.005, 0.05, (T_U, 40)))
    cases["re_xs_z"] = {"fn": "_xs_z", "frames": {"df": Z}}
    cases["re_xs_z2"] = {"fn": "_xs_z", "frames": {"df": Z}, "kwargs": {"clip": 2.0}}
    cases["re_ema"] = {"fn": "_causal_ema", "frames": {"df": Z}, "kwargs": {"span": 3.0}}
    cases["re_kalman"] = {"fn": "_causal_kalman", "frames": {"df": Z}}
    cases["re_kalman2"] = {"fn": "_causal_kalman", "frames": {"df": Z}, "kwargs": {"q_ratio": 0.1, "phi": 0.7}}
    cases["re_neutralize"] = {"fn": "_neutralize_beta", "frames": {"sc_df": Z, "beta_df": beta40}}
    cases["re_buf"] = {"fn": "_strat_top10_buf", "frames": {"sc_df": Z}}
    cases["re_buf_iv"] = {"fn": "_strat_top10_buf", "frames": {"sc_df": Z, "inv_vol_df": iv40}}
    ret = rng.normal(4e-4, 0.01, 300) + 0.3 * np.r_[0.0, rng.normal(0.0, 0.01, 299)]
    ret_b = rng.normal(2e-4, 0.012, 300)
    s_ret = pd.Series(ret, index=pd.DatetimeIndex(_dates(300), name="date"), name="net")
    # _lo_hac_sharpe: fewer than 20 values, NaN values, and series where compensated summation changes a bit.
    cases["hac_short"] = {"fn": "_lo_hac_sharpe", "frames": {"r": s_ret.iloc[:19]}}
    s_nan = s_ret.copy()
    s_nan.iloc[::17] = np.nan
    cases["hac_nan"] = {"fn": "_lo_hac_sharpe", "frames": {"r": s_nan}, "kwargs": {"max_lag": 3}}
    for i in range(40):
        x = rng.normal(5e-4, 0.01, 250) + 0.2 * np.r_[0.0, rng.normal(0.0, 0.01, 249)]
        cases[f"hac_{i:02d}"] = {"fn": "_lo_hac_sharpe", "frames": {"r": s_ret.iloc[:250] * 0.0 + x}}
    X_ff = np.column_stack([np.ones(300), rng.normal(0.0, 0.01, (300, 6))])
    cases["re_nw"] = {"fn": "_newey_west_ols", "arrays": {"y": ret, "X": X_ff}}
    cases["re_lw_test"] = {"fn": "_ledoit_wolf_test", "arrays": {"ra": ret, "rb": ret_b}}

    # _causal_erc_schedule at WARMUP_DAYS 252: the defaults, F4's (ema 0.5, no hysteresis), no EMA, a hysteresis
    # that blocks every move, an infeasible cap, and T <= warmup (all EW).
    R = _erc_returns(rng, 330, 4)
    for name, kw, frame in (
        ("sch_default", {}, R),
        ("sch_f4", {"w_max": 0.45, "ema_alpha": 0.50, "hyst_tau": 0.0}, R),
        ("sch_noema", {"w_max": 0.60, "ema_alpha": 1.0, "hyst_tau": 0.0}, R),
        ("sch_hyst", {"hyst_tau": 0.9}, R),
        ("sch_capped", {"w_max": 0.2}, R),
        ("sch_short", {}, R.iloc[:200]),
    ):
        cases[name] = {
            "fn": "_causal_erc_schedule",
            "frames": {"ret_df": frame},
            "arrays": {"dates": frame.index.to_numpy()},
            "kwargs": kw,
        }

    # precompute_causal_ewma_pca: n_pca > N (k = N), a short window for the solvers below, and n_pca 0.
    r1_pca = rng.normal(0.0, 0.03, (T_U, N_U))
    r1_pca[rng.random(r1_pca.shape) < 0.05] = np.nan
    r1_pca[5, 3], r1_pca[80, 7] = 0.6, -0.4  # clipped to +-0.25
    cases["pca_big"] = {"fn": "precompute_causal_ewma_pca", "arrays": {"r1_mat": r1_pca},
                        "kwargs": {"n_pca": 40, "window": 60, "rebal": 21, "halflife": 30.0}}  # fmt: skip
    cases["pca_small"] = {"fn": "precompute_causal_ewma_pca", "arrays": {"r1_mat": r1_pca},
                          "kwargs": {"n_pca": 5, "window": 40, "rebal": 10, "halflife": 15.0}}  # fmt: skip
    cases["pca_none"] = {"fn": "precompute_causal_ewma_pca", "arrays": {"r1_mat": r1_pca[:50]},
                         "kwargs": {"n_pca": 0}}  # fmt: skip

    # solve_factor_risk_admm: thin / flat days with the vol target (t < 30, 30 <= t < 63, t >= 63), rows before
    # the PCA window (diagonal risk), an extra neutral matrix with std 0 (skipped) and one with NaN cells.
    ldv = np.log1p(np.maximum(np.nan_to_num(p["adv"], nan=50e6), 1e6))
    const = np.full((T_U, N_U), 3.0)
    f_arr = {"sigma_mat": p["sigma"], "beta_mat": p["beta"], "sec_2d": p["sec"], "r1_mat": p["r1"]}
    cases["fadmm_plain"] = {"fn": "solve_factor_risk_admm", "arrays": f_arr, "frames": {"score_df": scores}}
    cases["fadmm_vt"] = {
        "fn": "solve_factor_risk_admm",
        "arrays": {**f_arr, "adv_mat": p["adv"]},
        "frames": {"score_df": scores},
        "kwargs": {"vol_target_ann": 0.04, "l1_cost_bps": 5.0},
    }
    cases["fadmm_full"] = {
        "fn": "solve_factor_risk_admm",
        "arrays": {**f_arr, "adv_mat": p["adv"], "ldv": ldv, "const": const, "adv_nan": p["adv"]},
        "frames": {"score_df": scores},
        "kwargs": {"pca_cache": {"__ref__": "pca_small"}, "n_pca": 30, "pca_risk_mult": 0.25, "idio_var_frac": 0.75,
                   "extra_neutral_mats": {"__list__": ["ldv", "const", "adv_nan"]}, "l1_cost_bps": 4.5,
                   "vol_target_ann": 0.04, "tail_deadzone": 0.8},
    }  # fmt: skip
    cases["fadmm_pca40"] = {
        "fn": "solve_factor_risk_admm",
        "arrays": {**f_arr, "adv_mat": p["adv"], "ldv": ldv},
        "frames": {"score_df": scores},
        "kwargs": {"pca_cache": {"__ref__": "pca_big"}, "n_pca": 40, "pca_risk_mult": 1.0, "idio_var_frac": 0.35,
                   "extra_neutral_mats": {"__list__": ["ldv"]}, "l1_cost_bps": 2.0, "vol_target_ann": 0.04},
    }  # fmt: skip

    # solve_closed_form_l2_pca: thin / flat days, with and without PCA, with and without the L2 term.
    c_arr = {"sigma_mat": p["sigma"], "beta_mat": p["beta"], "sec_2d": p["sec"], "r1_mat": p["r1"]}
    for name, kw in (
        ("cf_pca_l0", {"pca_cache": {"__ref__": "pca_big"}, "n_pca": 40, "l2_mult": 0.0}),
        ("cf_pca_l8", {"pca_cache": {"__ref__": "pca_big"}, "n_pca": 40, "l2_mult": 8.0}),
        ("cf_diag_l8", {"l2_mult": 8.0}),
        ("cf_small", {"pca_cache": {"__ref__": "pca_small"}, "n_pca": 5, "pca_risk_mult": 0.5, "idio_var_frac": 1.0}),
    ):
        cases[name] = {"fn": "solve_closed_form_l2_pca", "arrays": c_arr, "frames": {"score_df": scores},
                       "kwargs": kw}  # fmt: skip

    cases.update(_gross_cases(W_c, p))

    # WARMUP_DAYS 3 < PURGE_DAYS 6: the first re-optimization sees max(3 - 6, 0) = 0 rows (skipped). WARMUP_DAYS
    # 26: the first sees exactly 20 rows, the least the `>= 20` test accepts.
    R2 = _erc_returns(rng, 120, 3)
    extra = []
    for name, warmup in (("sch_floor", 3), ("sch_floor26", 26)):
        extra.append(({"WARMUP_DAYS": warmup}, {name: {
            "fn": "_causal_erc_schedule",
            "frames": {"ret_df": R2},
            "arrays": {"dates": R2.index.to_numpy()},
            "kwargs": {"w_max": 0.6},
            "qam_kwargs": {"warmup": warmup, "purge": 6},
        }}))  # fmt: skip
    return cases, extra


QAM_FN = {
    "_apply_constraints_pit": pr.apply_constraints_pit,
    "_solve_admm_l1": pr.solve_admm_l1_pit,
    "_solve_admm_proj": pr.solve_admm_proj_pit,
    "_apply_method_g_overlay": pr.method_g_overlay_pit,
    "_solve_erc": pr.solve_erc_nb,
    "_causal_erc_schedule": pr.causal_erc_schedule_nb,
    "_ledoit_wolf_cov": pr.ledoit_wolf_cov_nb,
    "_lo_hac_sharpe": pr.lo_hac_sharpe_nb,
    # reused (notes-p5 §6.2)
    "_xs_z": cr.xs_zscore,
    "_causal_ema": cr.causal_ema_panel,
    "_causal_kalman": lambda df, q_ratio=0.30, phi=0.88: cr.causal_kalman_panel(df, q_ratio, phi, adaptive_phi=True),
    "_neutralize_beta": co.neutralize_beta,
    "_strat_top10_buf": co.strat_top10_buf,
    "_newey_west_ols": lambda y, X, max_lag=5: (lambda d: (d["beta"], d["tstat"]))(pf.newey_west_ols(y, X, max_lag)),
    "_ledoit_wolf_test": lambda ra, rb, max_lag=5: pf.ledoit_wolf_sharpe_test(ra, rb, max_lag),
    "precompute_causal_ewma_pca": pr.precompute_causal_ewma_pca,
    "solve_factor_risk_admm": pr.solve_factor_risk_admm,
    "solve_closed_form_l2_pca": pr.solve_closed_form_l2_pca,
}


def _roundtrip(frame: pd.DataFrame, directory: Path, name: str) -> pd.DataFrame:
    write_frame(directory, name, frame)
    return read_frame(directory, name)


def _npz_roundtrip(arr: np.ndarray) -> np.ndarray:
    # np.save stores a non-contiguous view as a C-ordered copy: the notebook gets that layout, so qam gets it too.
    buf = io.BytesIO()
    np.save(buf, np.asarray(arr))
    buf.seek(0)
    return np.load(buf)


def _qam_calls(cases: dict, tmp: Path) -> dict[str, object]:
    """Each case on the qam side with the notebook's arguments: arrays and frames read back from npz and parquet as
    the driver reads them; the markers resolved as the driver resolves them, except CTX, whose `sectors` the qam
    port takes as `sectors_2d` (pit_recipes.method_g_overlay_pit)."""
    done: dict[str, object] = {}
    for case, c in cases.items():
        arrays = {k: _npz_roundtrip(v) for k, v in c.get("arrays", {}).items()}
        kwargs = {}
        for k, v in c.get("kwargs", {}).items():
            if isinstance(v, dict) and "__ref__" in v:
                kwargs[k] = done[v["__ref__"]]
            elif isinstance(v, dict) and "__list__" in v:
                kwargs[k] = [arrays.pop(n) for n in v["__list__"]]
            elif isinstance(v, dict) and "__namespace__" in v:
                continue
            else:
                kwargs[k] = v
        kwargs.update(arrays)
        kwargs.update({k: _roundtrip(v, tmp, f"{case}__{k}") for k, v in c.get("frames", {}).items()})
        kwargs.update(c.get("qam_kwargs", {}))
        done[case] = QAM_FN[c["fn"]](**kwargs)
    return done


def _assert_same(ours, theirs: dict, key: str, name: str) -> None:
    if isinstance(ours, tuple):
        for i, part in enumerate(ours):
            _assert_same(part, theirs, f"{key}{i}", f"{name}[{i}]")
    elif isinstance(ours, list):
        # Both lists whole: the driver saves item j as `<key>_<j>`.
        n_nb = sum(1 for k in theirs if k.startswith(f"{key}_") and k[len(key) + 1 :].isdigit())
        assert len(ours) == n_nb > 0, f"{name}: {len(ours)} items vs oracle {n_nb}"
        for j, item in enumerate(ours):
            if item is None:
                assert theirs[f"{key}_{j}"] is None, f"{name}[{j}]"
            else:
                assert_bitexact(item, theirs[f"{key}_{j}"], f"{name}[{j}]")
    elif isinstance(ours, pd.DataFrame):
        pd.testing.assert_frame_equal(ours, theirs[key], check_exact=True, obj=name)
    elif isinstance(ours, float):
        assert ours == theirs[key], f"{name}: {ours!r} vs oracle {theirs[key]!r}"
    else:
        assert_bitexact(ours, theirs[key], name)


def test_list_comparison_is_whole():
    """A list output (the PCA cache's) is compared item for item over both whole lists: a shorter or empty qam list
    fails (review fix 3)."""
    nb = {"out0_0": np.zeros(2), "out0_1": None}
    _assert_same(([np.zeros(2), None],), nb, "out", "whole")
    for ours, theirs in (([np.zeros(2)], nb), ([], nb), ([], {})):
        with pytest.raises(AssertionError, match="items vs oracle"):
            _assert_same((ours,), theirs, "out", "short")


@pytest.fixture(scope="module")
def units(tmp_path_factory):
    cases, extra = _unit_cases()
    nb = run_nb_units(cases, workdir=tmp_path_factory.mktemp("pit_units"))
    for overrides, more in extra:
        nb.update(run_nb_units(more, workdir=tmp_path_factory.mktemp("pit_units_warmup"), overrides=overrides))
        cases.update(more)
    ours = _qam_calls(cases, tmp_path_factory.mktemp("pit_units_qam"))
    return cases, ours, nb


def _check(units, prefix: str) -> list[str]:
    cases, ours, nb = units
    names = [c for c in cases if c.startswith(prefix)]
    assert names, prefix
    for case in names:
        _assert_same(ours[case], nb[case], "out", case)
    return names


def test_apply_constraints_pit_units(units):
    _check(units, "cons_")
    cases, ours, _ = units
    a = cases["cons_full"]["arrays"]
    # Not vacuous: the sector cap binds on both sides (in the sector-only call) and the mid-panel change moves codes.
    W = ours["cons_sector_only"]
    W_in = np.nan_to_num(a["W_in"])
    for code in (2, 5):
        sm = a["sectors_2d"] == code
        net_in, net_out = np.where(sm, W_in, 0.0).sum(axis=1), np.where(sm, W, 0.0).sum(axis=1)
        assert (np.abs(net_in) > 0.15).any() and (np.abs(net_out) <= 0.15 + 1e-12).all(), code
    assert (a["sectors_2d"][0] != a["sectors_2d"][-1]).any()
    assert np.abs(ours["cons_clip"]).max() == 0.05


def test_admm_units(units):
    _check(units, "admm_")
    _check(units, "proj")
    cases, ours, _ = units
    r1 = cases["admm_dz80"]["arrays"]["r1_np"]
    for case in ("admm_dz80", "admm_dz0"):
        W = ours[case]
        # Thin and flat days hold the drifted book (v27's solver leaves them empty, notes-p5 §6.2).
        for t in (*THIN_ROWS[1:], FLAT_ROW):
            gp = float(np.dot(W[t - 1], r1[t - 1]))
            assert_bitexact(W[t], W[t - 1] * (1.0 + r1[t - 1]) / max(1.0 + gp, 0.25), f"{case} hold {t}")
            assert np.abs(W[t]).sum() > 0, (case, t)
    assert np.abs(ours["proj"][:3]).sum() == 0 and np.abs(ours["proj"][3]).sum() > 0


def test_method_g_overlay_pit_units(units):
    names = _check(units, "mg_")
    cases, ours, _ = units
    assert len(names) == 3
    # The DD and CVaR scales bind: G5 is smaller than the clipped, VT-scaled-only G1 on the drawdown rows.
    assert np.abs(ours["mg_g5"][100:120]).sum() < np.abs(ours["mg_g1"][100:120]).sum()


def test_solve_erc_nb_units(units):
    names = _check(units, "erc")
    cases, ours, _ = units
    infeasible = [c for c in names if 1 < len(cases[c]["arrays"]["cov"]) < 1 / cases[c]["kwargs"]["w_max"]]
    assert len(infeasible) >= 3
    for case in infeasible:
        cov, w_max = cases[case]["arrays"]["cov"], cases[case]["kwargs"]["w_max"]
        N = len(cov)
        # No feasible point, so SLSQP fails; the clipped start is renormalized above the cap (notes-p5 §6.2).
        res = minimize(lambda w: float(w @ w), np.full(N, w_max), method="SLSQP", bounds=[(0.0, w_max)] * N,
                       constraints=[{"type": "eq", "fun": lambda w: float(w.sum() - 1.0)}])  # fmt: skip
        assert not res.success
        assert ours[case].max() > w_max and ours[case].sum() == pytest.approx(1.0), case
    # qam's v27 solver (simplex projection, maxiter 180) is another function on these pools.
    assert any(not np.array_equal(al.solve_erc(cases[c]["arrays"]["cov"], cases[c]["kwargs"]["w_max"]), ours[c])
               for c in names)  # fmt: skip
    assert_bitexact(ours["erc27"], np.array([1.0]), "one sleeve")


def test_causal_erc_schedule_nb_units(units):
    _check(units, "sch_")
    cases, ours, _ = units
    assert (ours["sch_short"].to_numpy() == 0.25).all()  # T <= warmup: equal weights throughout
    hyst = ours["sch_hyst"].to_numpy()
    assert (hyst[252:] == hyst[252]).all() and not (hyst[252] == 0.25).all()  # only the first solve moves
    floor = ours["sch_floor"].to_numpy()
    # warmup 3: t = 3 sees 0 rows and t = 24 sees 18 (both skipped); t = 45 sees 39 rows and moves.
    assert (floor[:45] == 1 / 3).all() and not (floor[45] == 1 / 3).all()
    floor26 = ours["sch_floor26"].to_numpy()
    # warmup 26: t = 26 sees exactly 20 rows and moves.
    assert (floor26[:26] == 1 / 3).all() and not (floor26[26] == 1 / 3).all()


def _gross(W: np.ndarray) -> np.ndarray:
    return np.abs(W).sum(axis=1)


def _binds(gross: np.ndarray, cap) -> np.ndarray:
    return np.abs(gross - cap) < 1e-12


def _vt_scale(W: np.ndarray, r1: np.ndarray, kw: dict) -> np.ndarray:
    """The factor ADMM's vol-target scale per row, recomputed from its own book (NB:2391-2406)."""
    T = len(W)
    port, g, out = np.zeros(T), 1.0, np.ones(T)
    for t in range(T):
        if t > 0:
            port[t - 1] = float(np.dot(W[t - 1], r1[t - 1]))
        if t >= 30:
            v20 = float(np.std(port[max(0, t - 20) : t], ddof=1)) * np.sqrt(252.0)
            v63 = float(np.std(port[max(0, t - 63) : t], ddof=1)) * np.sqrt(252.0) if t >= 63 else v20
            raw = float(np.clip(kw["vol_target_ann"] / max(0.5 * v20 + 0.5 * v63, 0.012), *kw["vol_scale_bounds"]))
            if abs(raw - g) / max(g, 1e-6) > kw["vol_deadband"]:
                g = kw["vol_ema"] * raw + (1.0 - kw["vol_ema"]) * g
        out[t] = g
    return out


def test_gross_caps_bind_units(units):
    """Every gross cap binds on some row, bit for bit with the notebook (review fix 1)."""
    names = _check(units, "gross_")
    cases, ours, _ = units
    assert len(names) == 9
    # _apply_constraints_pit: 1.80 (row 0 precedes the ADV band; without the band, every capped row); the x1.5
    # call's 2.40.
    assert _binds(_gross(ours["gross_cons"])[0], 1.80)
    assert _binds(_gross(ours["gross_cons_noadv"]), 1.80).sum() > 10
    assert _binds(_gross(ours["gross_ret150"])[0], 2.40)
    assert _binds(_gross(ours["gross_l1"]), 2.00).any()  # the L1 ADMM's max_gross
    assert _binds(_gross(ours["gross_proj"]), 1.80).any()  # the projection's 1.80
    assert _binds(_gross(ours["gross_ntb"])[1:], 1.80).any()  # the NTB's 1.80 (row 0 is the overlay's)
    assert _binds(_gross(ours["gross_cf"]), 2.00).any()  # the closed form's max_gross
    assert _binds(_gross(ours["gross_fadmm_plain"]), 2.40).any()  # no vol target: max_gross
    # Under the vol target the cap is min(max_gross, max(1.25 tgt, 2.00)): each branch binds on some row.
    W = ours["gross_fadmm_vt"]
    tgt = VT_CAP["base_gross"] * _vt_scale(W, cases["gross_fadmm_vt"]["arrays"]["r1_mat"], VT_CAP)
    eff = np.minimum(VT_CAP["max_gross"], np.maximum(1.25 * tgt, 2.00))
    hit = _binds(_gross(W), eff)
    assert (hit & (eff == VT_CAP["max_gross"])).any() and (hit & (eff == 2.00)).any()
    assert (hit & (eff > 2.00) & (eff < VT_CAP["max_gross"])).any()


def test_ledoit_wolf_cov_units(units):
    names = _check(units, "lw_")
    cases, ours, _ = units
    # Why it is ported: qam's al.ledoit_wolf_cov computes Y2.T @ Y2 on one buffer (numpy's symmetric BLAS kernel);
    # the notebook's two temporaries take the general one. Other last bits on part of these histories.
    differ = [c for c in names if not np.array_equal(al.ledoit_wolf_cov(cases[c]["arrays"]["X"]), ours[c])]
    assert differ, "al.ledoit_wolf_cov now equals the notebook's on every history: reuse it (notes-p5 §6.2)"


def test_reused_helpers_units(units):
    """notes-p5 §6.2 "reuse" rows on crafted data: cr.xs_zscore, cr.causal_ema_panel,
    cr.causal_kalman_panel(adaptive_phi=True), co.neutralize_beta, co.strat_top10_buf, pf.newey_west_ols and
    pf.ledoit_wolf_sharpe_test equal _xs_z, _causal_ema, _causal_kalman, _neutralize_beta, _strat_top10_buf,
    _newey_west_ols and _ledoit_wolf_test."""
    assert len(_check(units, "re_")) == 10


def test_lo_hac_sharpe_units(units):
    names = _check(units, "hac_")
    cases, ours, _ = units
    assert ours["hac_short"] == 0.0
    # Why it is ported: pf.lo_hac_sharpe adds the lag terms one by one (v27); the notebook's built-in sum() is
    # compensated on floats since Python 3.12.
    differ = [c for c in names if pf.lo_hac_sharpe(cases[c]["frames"]["r"], max_lag=cases[c].get("kwargs", {}).get(
        "max_lag", 5)) != ours[c]]  # fmt: skip
    assert differ, "pf.lo_hac_sharpe now equals the notebook's on every series: reuse it (notes-p5 §6.2)"


def test_pca_units(units):
    _check(units, "pca_")
    cases, ours, _ = units
    V, lam = ours["pca_big"]
    assert V[59] is None and V[60].shape == (N_U, N_U) and V[80] is V[60] and V[81] is not V[60]
    assert all(v is None for v in ours["pca_none"][0])


def test_factor_risk_admm_units(units):
    _check(units, "fadmm_")
    cases, ours, _ = units
    assert ours["fadmm_vt"].shape == (T_U, N_U)
    assert not np.array_equal(ours["fadmm_plain"], ours["fadmm_vt"])


def test_closed_form_l2_pca_units(units):
    _check(units, "cf_")
    cases, ours, _ = units
    assert not np.array_equal(ours["cf_pca_l0"], ours["cf_pca_l8"])


def test_ports_reject_one_dimensional_sectors():
    """PIT code reads the 2-D sectors_pit; a 1-D code vector (PortfolioInputs.sectors: the last date's) would be
    look-ahead, so the ports refuse it."""
    rng = np.random.default_rng(1)
    p = _panel(rng)
    scores = _scores(rng)
    one_d = p["sec"][-1]
    with pytest.raises(ValueError, match="2-D"):
        pr.apply_constraints_pit(np.zeros((T_U, N_U)), sectors_2d=one_d)
    with pytest.raises(ValueError, match="2-D"):
        pr.solve_admm_l1_pit(scores, p["sigma"], p["beta"], one_d, p["r1"], p["adv"])
    with pytest.raises(ValueError, match="2-D"):
        pr.solve_admm_proj_pit(np.zeros((T_U, N_U)), p["beta"], one_d, p["r1"], p["adv"])
    with pytest.raises(ValueError, match="2-D"):
        pr.solve_factor_risk_admm(scores, p["sigma"], p["beta"], one_d, p["r1"])
    with pytest.raises(ValueError, match="2-D"):
        pr.solve_closed_form_l2_pca(scores, p["sigma"], p["beta"], one_d, p["r1"])


def test_nav_cagr_mdd_nb():
    r = pd.Series([0.01, -0.02, -0.99, 0.5, 0.03])
    nav, cagr, mdd = pr.nav_cagr_mdd_nb(r)
    expect = (1.0 + r.clip(lower=-0.95)).cumprod()
    pd.testing.assert_series_equal(nav, expect, check_exact=True)
    assert cagr == float((expect.iloc[-1] ** (252.0 / 5) - 1.0) * 100.0)
    assert mdd == float(-(expect / np.maximum.accumulate(np.maximum(expect, 1.0)) - 1.0).min() * 100.0)


# --- the notebook's CTX (nb_pf_crafted) -----------------------------------------------------------------------------

BASE = "raw_t1"
STRATEGIES_8 = co.RULES  # the notebook's STRATEGIES_8, same names and order
BT_COLUMNS = ("gross", "net", "net_allin", "traded", "gross_exp")  # backtest_weights_daily_full's series


class Ctx:
    """The nb_pf_crafted dump, and qam's PIT inputs of the same predictions (Task 7: equal to CTX)."""

    def __init__(self, nb, inp) -> None:
        out = nb.portfolio
        self.out = out
        self.inp = inp
        self.books = load_npz(out / "books.npz")
        self.arrays = load_npz(out / "arrays.npz")
        self.maps = json.loads((out / "books.json").read_text())
        self.dates = inp.dates
        self.r1 = inp.ret1d.fillna(0.0).to_numpy(dtype=np.float64)
        self.adv = inp.adv20.to_numpy(dtype=np.float64)
        self.sig = inp.sigma_prev.to_numpy(dtype=np.float64)
        self.bet = inp.beta_prev.to_numpy(dtype=np.float64)
        self.rf = inp.ff6["rf"].to_numpy(dtype=np.float64)
        self.sec = inp.sectors_pit

    def frame(self, name: str) -> pd.DataFrame | pd.Series:
        return read_frame(self.out / "frames", name)

    def book(self, group: str, name: str) -> np.ndarray:
        return self.books[self.maps[group][name]["book"]]

    def w24(self) -> dict[str, np.ndarray]:
        return {f"{r}__{s}": self.books[f"W_24__{r}__{s}"] for r in NB_ROLES for s in STRATEGIES_8}


@pytest.fixture(scope="module")
def ctx(nb_pf_crafted, qam_nb_role_runs):
    mp = pytest.MonkeyPatch()
    try:
        rr = qam_nb_role_runs("nb_pf_crafted")
        rr.env(mp)
        inp = load_inputs_pit({r: rr.experiments[r] for r in NB_ROLES}, BASE, NB_ROLES, role_targets=KNOWN_ROLE_TARGETS)
    finally:
        mp.undo()
    return Ctx(nb_pf_crafted, inp)


@pytest.fixture(scope="module")
def signals(ctx):
    """Cell 16's and cell 20's signals from qam's reused helpers (asserted equal in test_reuse_signals)."""
    sc = ctx.inp.scores
    z = {r: cr.xs_zscore(sc[r]) for r in NB_ROLES}
    kal = {r: cr.causal_kalman_panel(z[r], adaptive_phi=True) for r in ("raw_t1", "risk_t1")}
    ema = {r: cr.causal_ema_panel(z[r], 3.0) for r in ("raw_t1", "risk_t1")}
    z_raw, z_r1, z_r5 = z["raw_t1"], z["risk_t1"], z["risk_t5"]
    return {
        "z_raw": z_raw,
        "z_r1": z_r1,
        "z_r5": z_r5,
        "z_ew3": (z_raw + z_r1 + z_r5) / 3.0,
        "z_all3_ema3": 0.50 * z_r5 + 0.35 * ema["risk_t1"] + 0.15 * ema["raw_t1"],
        "z_all3_kal": 0.50 * z_r5 + 0.35 * kal["risk_t1"] + 0.15 * kal["raw_t1"],
        "z_r5r1_ema3": 0.60 * z_r5 + 0.40 * ema["risk_t1"],
        # cell 20 recomputes the same z-scores and filters under other names
        "z_kal3_f": 0.50 * z_r5 + 0.35 * kal["risk_t1"] + 0.15 * kal["raw_t1"],
        "z_r1r5_f": 0.55 * z_r1 + 0.45 * z_r5,
    }


def _assert_series_values(ours: pd.Series, theirs: pd.Series, name: str) -> None:
    pd.testing.assert_index_equal(ours.index, theirs.index, exact=True, obj=name)
    assert_bitexact(ours.to_numpy(), theirs.to_numpy(), name)


def _nb_frame_like(cols: dict[str, np.ndarray | pd.Series], dates) -> pd.DataFrame:
    # Built as the notebook builds R2_24_df, R5_cr, grp_f4, grp_dp and r6_r5_pool: a dict, so the same block layout.
    return pd.DataFrame(cols, index=dates)


# --- §6.2 reuse claims ----------------------------------------------------------------------------------------------


def test_reuse_inputs_arrays(ctx):
    for ours, theirs in (("r1", "r1_np"), ("adv", "adv_np"), ("sig", "sig_np"), ("bet", "bet_np"), ("rf", "rf_np")):
        assert_bitexact(getattr(ctx, ours), ctx.arrays[theirs], theirs)
    assert_bitexact(ctx.sec, ctx.arrays["CTX.sectors"], "sectors")


def test_reuse_build_8_strategies(ctx):
    inp = ctx.inp
    for role in NB_ROLES:
        w8 = co.build_8_strategies_for_score(inp.scores[role], inp.ret1d, inp.sigma_prev, inp.beta_prev, 5)
        assert tuple(w8) == STRATEGIES_8
        for rule, W in w8.items():
            assert_bitexact(W.to_numpy(dtype=np.float64), ctx.books[f"W_24__{role}__{rule}"], f"{role}__{rule}")


def test_reuse_backtest(ctx):
    """simulator._backtest (through pr.backtest_nb) = backtest_weights_daily_full: the net-only calls (R2_24, R5_cr)
    and the full ones (BTS2 / BTS5)."""
    r2 = ctx.frame("R2_24_df")
    for cid, W in ctx.w24().items():
        _assert_series_values(pr.backtest_nb(W, ctx.r1, ctx.dates, cost_bps=2.0)["net"], r2[cid], f"R2_24[{cid}]")
    r5 = ctx.frame("R5_cr")
    for name in ctx.maps["cr_pool"]:
        bt = pr.backtest_nb(ctx.book("cr_pool", name), ctx.r1, ctx.dates, cost_bps=5.0)
        _assert_series_values(bt["net"], r5[name], f"R5_cr[{name}]")
    for tag, bps in (("BTS2", 2.0), ("BTS5", 5.0)):
        for name in ctx.maps["final_portfolios"]:
            bt = pr.backtest_nb(ctx.book("final_portfolios", name), ctx.r1, ctx.dates, cost_bps=bps,
                                adv20_np=ctx.adv, sigma_np=ctx.sig, rf_np=ctx.rf)  # fmt: skip
            nb = ctx.frame(f"{tag}__{name}")
            assert tuple(nb.columns) == BT_COLUMNS
            for col in BT_COLUMNS:
                _assert_series_values(bt[col], nb[col], f"{tag}[{name}].{col}")


def test_ledoit_wolf_cov_nb_on_ctx(ctx, tmp_path):
    """ledoit_wolf_cov_nb = _ledoit_wolf_cov on the histories the F4 and P3C schedules feed it."""
    r2, r5 = ctx.frame("R2_24_df"), ctx.frame("R5_cr")
    c_1d = [f"{e}__{s}" for e in ("raw_t1", "risk_t1") for s in STRATEGIES_8]
    inputs = {
        "lw_1d_246": r2[c_1d].to_numpy(dtype=np.float64)[:246],
        "lw_5d_330": r2[[f"risk_t5__{s}" for s in STRATEGIES_8]].to_numpy(dtype=np.float64)[:330],
        "lw_cr_all": r5.to_numpy(dtype=np.float64),
    }
    nb = run_nb_units({k: {"fn": "_ledoit_wolf_cov", "arrays": {"X": v}} for k, v in inputs.items()}, workdir=tmp_path)
    for k, X in inputs.items():
        assert_bitexact(pr.ledoit_wolf_cov_nb(_npz_roundtrip(X)), nb[k]["out"], k)


def _layout(a: np.ndarray) -> tuple[bool, bool]:
    return a.flags.c_contiguous, a.flags.f_contiguous


def test_consolidate_nb_on_ctx(ctx):
    """pr.consolidate_nb = _consolidate, bits and memory layout (it is zeros_like the pool's first book; Task 9 found
    `co.consolidate_positions` equal in value only, notes-p5 §6.2): the dual-paradigm book and the two R6 ensembles,
    whose pool starts with REF_G5."""
    pool = {k: ctx.book("cr_pool", k) for k in ctx.maps["cr_pool"]}
    r6 = {k: ctx.book("r6_ports", k) for k in ctx.maps["r6_ports"]}
    for sched, w_pool, book in (("s_hier", pool, "W_hier_dp"), ("sch_core4", r6, "W_core4_erc"),
                                ("sch_dual", r6, "W_dual_erc")):  # fmt: skip
        W = pr.consolidate_nb(ctx.frame(sched), w_pool)
        assert_bitexact(W, ctx.books[book], book)
        assert _layout(W) == _layout(ctx.books[book]) == _layout(next(iter(w_pool.values()))), book


def test_reuse_signals(ctx, signals):
    """cr.xs_zscore, cr.causal_ema_panel and cr.causal_kalman_panel(adaptive_phi=True) = _xs_z, _causal_ema and
    _causal_kalman (always adaptive)."""
    for name in ("z_raw", "z_r1", "z_r5", "z_ew3", "z_all3_ema3", "z_all3_kal", "z_r5r1_ema3", "z_kal3_f", "z_r1r5_f"):
        pd.testing.assert_frame_equal(signals[name], ctx.frame(name), check_exact=True, obj=name)
    for ours, theirs in (("z_raw", "z_raw_f"), ("z_r1", "z_r1_f"), ("z_r5", "z_r5_f"), ("z_ew3", "z_ew3_f")):
        pd.testing.assert_frame_equal(signals[ours], ctx.frame(theirs), check_exact=True, obj=theirs)


def test_reuse_neutralize_beta_and_buffer(ctx):
    inp = ctx.inp
    rk3 = sum(inp.scores[e].rank(axis=1, pct=True) - 0.5 for e in NB_ROLES) / 3.0
    pd.testing.assert_frame_equal(rk3, ctx.frame("rk3"), check_exact=True, obj="rk3")
    inv_vol = (1.0 / inp.sigma_prev).where(rk3.notna()).fillna(0.0)
    W_b5 = co.strat_top10_buf(co.neutralize_beta(rk3, inp.beta_prev), inv_vol).to_numpy(dtype=np.float64)
    assert_bitexact(W_b5, ctx.books["W_b5"], "W_b5")


def test_reuse_statistics(ctx):
    """pf.sharpe, pf.lo_hac_sharpe, pf.newey_west_ols and pf.ledoit_wolf_sharpe_test = the inline Sharpe,
    _lo_hac_sharpe, _newey_west_ols and _ledoit_wolf_test: through metrics_row_nb (the two metric tables) and the
    unrounded significance table."""
    sl = slice(pr.WARMUP_DAYS, None)
    nb = pd.read_parquet(ctx.out / "tables_unrounded" / "df_sig.parquet")
    net = {}
    for tag in ("BTS2", "BTS5"):
        net[tag] = {n: ctx.frame(f"{tag}__{n}")["net"].iloc[sl].to_numpy() for n in ctx.maps["final_portfolios"]}
    g5_2, g5_5 = net["BTS2"]["v27_G_HierBest_G5"], net["BTS5"]["v27_G_HierBest_G5"]
    r5b = net["BTS5"]["v27_risk_t5_BetaNeu_Buf"]
    rows = []
    for n in ctx.maps["final_portfolios"]:
        d2, z2, p2 = pf.ledoit_wolf_sharpe_test(net["BTS2"][n], g5_2)
        d5, z5, p5 = pf.ledoit_wolf_sharpe_test(net["BTS5"][n], g5_5)
        dr5, zr5, pr5 = pf.ledoit_wolf_sharpe_test(net["BTS5"][n], r5b)
        rows.append({"Strategy": n, "dN2_vs_G5": d2, "z_N2_vs_G5": z2, "p_N2_vs_G5": p2, "dN5_vs_G5": d5,
                     "z_N5_vs_G5": z5, "p_N5_vs_G5": p5, "dN5_vs_r5Buf": dr5, "z_N5_vs_r5Buf": zr5,
                     "p_N5_vs_r5Buf": pr5})  # fmt: skip
    pd.testing.assert_frame_equal(pd.DataFrame(rows), nb, check_exact=True)


# --- the ports on the notebook's CTX --------------------------------------------------------------------------------


def test_metrics_row_nb_tables(ctx):
    """df_24 and df_ens (before the LW column), rounded and unrounded, and BTS2 / BTS5 from metrics_row_nb."""
    sl = slice(pr.WARMUP_DAYS, None)
    X_ff, rf_oos = ctx.arrays["X_ff"], ctx.arrays["rf_oos"]
    ff_oos = ctx.inp.ff6.iloc[sl]
    assert_bitexact(pf.ff6_design(ff_oos), X_ff, "X_ff")  # reused
    kw = {"r1_np": ctx.r1, "dates": ctx.dates, "adv_np": ctx.adv, "sig_np": ctx.sig, "rf_np": ctx.rf, "X_ff": X_ff,
          "rf_oos": rf_oos, "sl_oos": sl}  # fmt: skip
    for kind, rnd in (("tables_rounded", round), ("tables_unrounded", cr.keep)):
        rows = [pr.metrics_row_nb(cid, "Base_24", W, rnd=rnd, **kw)[0] for cid, W in ctx.w24().items()]
        df_24 = pd.DataFrame(rows).sort_values("Net2_Sh", ascending=False).reset_index(drop=True)
        pd.testing.assert_frame_equal(df_24, pd.read_parquet(ctx.out / kind / "df_24.parquet"), check_exact=True)
        rows, bts = [], {}
        for name, entry in ctx.maps["final_portfolios"].items():
            row, bt2, bt5 = pr.metrics_row_nb(name, entry["group"], ctx.books[entry["book"]], rnd=rnd, **kw)
            rows.append(row)
            bts[name] = (bt2, bt5)
        nb = pd.read_parquet(ctx.out / kind / "df_ens.parquet").drop(columns=["LW_p_N5_vs_G5"])
        pd.testing.assert_frame_equal(pd.DataFrame(rows), nb, check_exact=True)
    for name, (bt2, bt5) in bts.items():
        for tag, bt in (("BTS2", bt2), ("BTS5", bt5)):
            nb = ctx.frame(f"{tag}__{name}")
            for col in BT_COLUMNS:
                _assert_series_values(bt[col], nb[col], f"{tag}[{name}].{col}")


def test_apply_constraints_pit_on_ctx(ctx):
    w24 = ctx.w24()
    clip = {"max_single_w": 0.05, "max_gross": None, "max_abs_beta": None, "max_sector_net": None, "max_adv_frac": None}
    assert_bitexact(pr.apply_constraints_pit(sum(w24.values()) / len(w24), **clip), ctx.books["W_ew24"], "W_ew24")
    W_f4 = pr.apply_constraints_pit(pr.consolidate_nb(ctx.frame("sch_f4"), w24), **clip)
    assert_bitexact(W_f4, ctx.books["W_f4"], "W_f4")
    assert _layout(W_f4) == _layout(ctx.books["W_f4"]), "W_f4 layout"
    for src, dst, gross in (("W_hier_dp", "W_ret150", 2.40), ("W_core4_erc", "W_core4_150x", 2.80)):
        W = pr.apply_constraints_pit(1.50 * ctx.books[src], max_single_w=0.030, max_gross=gross, max_abs_beta=None,
                                     max_sector_net=None, adv_np=ctx.adv, r1d_np=ctx.r1, max_adv_frac=0.05)  # fmt: skip
        assert_bitexact(W, ctx.books[dst], dst)


def test_method_g_overlay_pit_on_ctx(ctx):
    args = (ctx.r1, ctx.adv, ctx.bet)
    W_f4 = ctx.books["W_f4"]
    assert_bitexact(pr.method_g_overlay_pit(W_f4, ctx.sec, *args), ctx.books["W_g5_base"], "W_g5_base")
    W = pr.method_g_overlay_pit(W_f4, ctx.sec, *args, smooth_deadband=0.10, smooth_ema=0.30, post_ntb=0.0008)
    assert_bitexact(W, ctx.books["W_f4_ntb8"], "W_f4_ntb8")
    W = pr.method_g_overlay_pit(ctx.books["W_b5"], ctx.sec, *args, full_constraints=False)
    assert_bitexact(W, ctx.books["W_g1_score"], "W_g1_score")


def test_admms_on_ctx(ctx, signals):
    args = (ctx.sig, ctx.bet, ctx.sec, ctx.r1, ctx.adv)
    for book, sig, kw in (
        ("W_admm_kal3", "z_all3_kal", {"l1_cost_bps": 4.0}),
        ("W_admm_all3", "z_all3_ema3", {"l1_cost_bps": 3.0}),
        ("W_admm_r5", "z_r5", {"l1_cost_bps": 5.0}),
        ("W_admm_ew3", "z_ew3", {"l1_cost_bps": 4.0}),
        ("W_admm_r5r1", "z_r5r1_ema3", {"l1_cost_bps": 4.0}),
        ("W_admm_dz0", "z_all3_ema3", {"tail_deadzone": 0.0, "l1_cost_bps": 4.0}),
    ):
        assert_bitexact(pr.solve_admm_l1_pit(signals[sig], *args, **kw), ctx.books[book], book)
    W_tar = ctx.books["W_f4"] * ctx.arrays["sc_sm"][:, None]
    W = pr.solve_admm_proj_pit(W_tar, ctx.bet, ctx.sec, ctx.r1, ctx.adv, l1_weight=0.0015)
    assert_bitexact(W, ctx.books["W_f4_proj15"], "W_f4_proj15")


def test_causal_erc_schedules_on_ctx(ctx):
    w24 = ctx.w24()
    R2 = _nb_frame_like({k: pr.backtest_nb(W, ctx.r1, ctx.dates, cost_bps=2.0)["net"] for k, W in w24.items()},
                        ctx.dates)  # fmt: skip
    c_1d = [f"{e}__{s}" for e in ("raw_t1", "risk_t1") for s in STRATEGIES_8]
    c_5d = [f"risk_t5__{s}" for s in STRATEGIES_8]
    f4 = {"w_max": 0.45, "ema_alpha": 0.50, "hyst_tau": 0.0}
    sch_1d = pr.causal_erc_schedule_nb(R2[c_1d], ctx.dates, **f4)
    sch_5d = pr.causal_erc_schedule_nb(R2[c_5d], ctx.dates, **f4)
    grp = _nb_frame_like({"H1d": (R2[c_1d].to_numpy() * sch_1d.to_numpy()).sum(axis=1),
                          "H5d": (R2[c_5d].to_numpy() * sch_5d.to_numpy()).sum(axis=1)}, ctx.dates)  # fmt: skip
    sch_l1 = pr.causal_erc_schedule_nb(grp, ctx.dates, w_max=0.60, ema_alpha=0.50, hyst_tau=0.0)
    pool = {k: ctx.book("cr_pool", k) for k in ctx.maps["cr_pool"]}
    R5 = _nb_frame_like({k: pr.backtest_nb(W, ctx.r1, ctx.dates, cost_bps=5.0)["net"] for k, W in pool.items()},
                        ctx.dates)  # fmt: skip
    l2_admm = ["P3A_ADMM_Kal3_L1_4bp", "P3A_ADMM_All3Sm_L1_3bp", "P3A_SLV_r5_L1_5bp", "P3A_ADMM_EW3_L1_4bp"]
    l2_f4 = ["P3B_F4_G5_Sm_NTB8bp", "P3B_F4_ADMM_Proj_L1_15"]
    s_admm = pr.causal_erc_schedule_nb(R5[l2_admm], ctx.dates, w_max=0.45)
    s_f4 = pr.causal_erc_schedule_nb(R5[l2_f4], ctx.dates, w_max=0.65)
    grp_dp = _nb_frame_like({"ADMM_Core": (R5[l2_admm].to_numpy() * s_admm.to_numpy()).sum(axis=1),
                             "F4_CostRes": (R5[l2_f4].to_numpy() * s_f4.to_numpy()).sum(axis=1)},
                            ctx.dates)  # fmt: skip
    s_l1 = pr.causal_erc_schedule_nb(grp_dp, ctx.dates, w_max=0.65)
    r6 = {k: ctx.book("r6_ports", k) for k in ctx.maps["r6_ports"]}
    r6_r5 = _nb_frame_like({k: pr.backtest_nb(W, ctx.r1, ctx.dates, cost_bps=5.0)["net"] for k, W in r6.items()
                            if not k.startswith("R6_")}, ctx.dates)  # fmt: skip
    pd.testing.assert_frame_equal(r6_r5, ctx.frame("r6_r5_pool"), check_exact=True, obj="r6_r5_pool")
    core4 = ["R2_DZ0_Kal3_InVT4_L1_5bp", "R3_DZ0_Kal3+Sz_InVT4_L1_5bp", "R4_SPCA30_Kal3+Sz_InVT4_L1_5bp",
             "R5_PCA40_Kal3+Sz_InVT4_L1_4.5bp"]  # fmt: skip
    dual = ["R3_DZ0_Kal3+Sz_InVT4_L1_5bp", "R4_SPCA30_Kal3+Sz_InVT4_L1_5bp", "R5_PCA40_Kal3+Sz_InVT4_L1_5bp",
            "FAST_PCA40_r1r5+Sz_InVT4_L1_2bp"]  # fmt: skip
    r6_kw = {"w_max": 0.45, "ema_alpha": 0.40, "hyst_tau": 0.02}
    for ours, theirs in (
        (sch_1d, "sch_1d"),
        (sch_5d, "sch_5d"),
        (grp, "grp_f4"),
        (sch_l1, "sch_f4_l1"),
        (s_admm, "s_admm"),
        (s_f4, "s_f4"),
        (grp_dp, "grp_dp"),
        (s_l1, "s_l1"),
        (pr.causal_erc_schedule_nb(r6_r5[core4], ctx.dates, **r6_kw), "sch_core4"),
        (pr.causal_erc_schedule_nb(r6_r5[dual], ctx.dates, **r6_kw), "sch_dual"),
    ):
        pd.testing.assert_frame_equal(ours, ctx.frame(theirs), check_exact=True, obj=theirs)


def test_pca_cache_on_ctx(ctx):
    V_list, lam_list = pr.precompute_causal_ewma_pca(ctx.r1, n_pca=40, window=252, rebal=21, halflife=126.0)
    nb = load_npz(ctx.out / "pca.npz")
    source = nb["source"]
    assert len(V_list) == len(source) == len(ctx.dates) and (source >= 0).any()
    for t, s in enumerate(source):
        if s < 0:
            assert V_list[t] is None and lam_list[t] is None, t
        else:
            assert_bitexact(V_list[t], nb[f"V_{s}"], f"V[{t}]")
            assert_bitexact(lam_list[t], nb[f"lam_{s}"], f"lam[{t}]")


def test_frontier_solvers_on_ctx(ctx, signals):
    cache = pr.precompute_causal_ewma_pca(ctx.r1, n_pca=40, window=252, rebal=21, halflife=126.0)
    ldv = np.log1p(np.maximum(np.nan_to_num(ctx.adv, nan=50e6), 1e6))
    assert_bitexact(ldv, ctx.arrays["ldv_np"], "ldv_np")
    base = (ctx.sig, ctx.bet, ctx.sec, ctx.r1)
    pca40 = {"pca_cache": cache, "n_pca": 40, "pca_risk_mult": 1.0, "idio_var_frac": 0.35, "extra_neutral_mats": [ldv],
             "vol_target_ann": 0.04}  # fmt: skip
    cases = {
        "CEIL_PCA40_EW3_L1_0bp": ("cf", "z_ew3", {"pca_cache": cache, "n_pca": 40, "l2_mult": 0.0}),
        "CF_L2_GP_PCA40_Kal3_m8": ("cf", "z_kal3_f", {"pca_cache": cache, "n_pca": 40, "l2_mult": 8.0}),
        "R1_DZ0_Kal3_L1_5bp": ("f", "z_kal3_f", {"l1_cost_bps": 5.0}),
        "R2_DZ0_Kal3_InVT4_L1_5bp": ("f", "z_kal3_f", {"l1_cost_bps": 5.0, "vol_target_ann": 0.04}),
        "R3_DZ0_Kal3+Sz_InVT4_L1_5bp": ("f", "z_kal3_f", {"extra_neutral_mats": [ldv], "l1_cost_bps": 5.0,
                                                          "vol_target_ann": 0.04}),
        "R4_SPCA30_Kal3+Sz_InVT4_L1_5bp": ("f", "z_kal3_f", {"pca_cache": cache, "n_pca": 30, "pca_risk_mult": 0.25,
                                                             "idio_var_frac": 0.75, "extra_neutral_mats": [ldv],
                                                             "l1_cost_bps": 5.0, "vol_target_ann": 0.04}),
        "R5_PCA40_Kal3+Sz_InVT4_L1_4.5bp": ("f", "z_kal3_f", {**pca40, "l1_cost_bps": 4.5}),
        "R5_PCA40_Kal3+Sz_InVT4_L1_5bp": ("f", "z_kal3_f", {**pca40, "l1_cost_bps": 5.0}),
        "FAST_PCA40_r1r5+Sz_InVT4_L1_3bp": ("f", "z_r1r5_f", {**pca40, "l1_cost_bps": 3.0}),
        "FAST_PCA40_r1r5+Sz_InVT4_L1_2bp": ("f", "z_r1r5_f", {**pca40, "l1_cost_bps": 2.0}),
    }  # fmt: skip
    for name, (kind, sig, kw) in cases.items():
        if kind == "cf":
            W = pr.solve_closed_form_l2_pca(signals[sig], *base, **kw)
        else:
            W = pr.solve_factor_risk_admm(signals[sig], *base, adv_mat=ctx.adv, **kw)
        assert_bitexact(W, ctx.book("r6_ports", name), name)

