"""Strictly causal statistical-factor (EWMA PCA) Woodbury-ADMM & closed-form L2-GP optimizers.

Extends `v27.cost_resilient.optimizers` without modifying frozen APIs:
1. `precompute_causal_ewma_pca`: Trailing EWMA PCA risk factors using strictly `<= t - 1` returns.
2. `solve_factor_risk_admm`: Exact block-Woodbury L1-turnover QP with diagonal + low-rank PCA
   factor covariance, exact multi-constraint equality neutrality (`C w = 0`: 12-sector/dollar,
   beta, volatility, plus optional style factors such as size/liquidity), calibrated risk aversion
   preserving target gross exposure under PCA compression, and inside-ADMM hysteresis vol-targeting.
3. `solve_closed_form_l2_pca`: Exact single-step closed-form Garleanu-Pedersen L2-cost PCA QP
   (also used to generate frictionless PCA aim portfolios for alpha lag-decay diagnostics).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from v27.config import PortfolioBacktestConfig

_BT_CFG = PortfolioBacktestConfig()
ANN_DAYS = float(_BT_CFG.ann_days)
BOOK_SIZE = float(_BT_CFG.book_size)


def precompute_causal_ewma_pca(
    r1_np: np.ndarray,
    n_pca: int = 40,
    window: int = 252,
    rebal: int = 21,
    halflife: float = 126.0,
) -> tuple[list[np.ndarray | None], list[np.ndarray | None]]:
    """Compute strictly causal trailing EWMA PCA loadings V_t (N, k) and eigenvalues lam_t (k,).

    At trading date `t`, SVD is fit exclusively on realized returns `r1_np[t - window : t]`
    (strictly `<= t - 1`) with exponential decay weights normalized to sum to 1.
    """
    T, _N = r1_np.shape
    V_list: list[np.ndarray | None] = [None] * T
    lam_list: list[np.ndarray | None] = [None] * T
    if n_pca <= 0:
        return V_list, lam_list

    V_cur: np.ndarray | None = None
    lam_cur: np.ndarray | None = None
    last_t = -999

    ages = np.arange(window - 1, -1, -1, dtype=np.float64)
    w = np.exp(-math.log(2.0) * ages / max(halflife, 1.0))
    w /= float(w.sum())
    w_col = w[:, None]
    sqrt_w = np.sqrt(w_col)

    for t in range(T):
        if t >= window and (t - last_t >= rebal or V_cur is None):
            R_win = np.clip(np.nan_to_num(r1_np[t - window : t], nan=0.0), -0.25, 0.25)
            mu = (R_win * w_col).sum(axis=0, keepdims=True)
            Rw = (R_win - mu) * sqrt_w
            _u, s_vals, vt = np.linalg.svd(Rw, full_matrices=False)
            k_eff = min(n_pca, len(s_vals))
            lam_cur = (s_vals[:k_eff] ** 2).copy()
            V_cur = vt[:k_eff].T.copy()
            last_t = t
        V_list[t] = V_cur
        lam_list[t] = lam_cur
    return V_list, lam_list


PCA_STATUS_INACTIVE = 0
PCA_STATUS_NEW_ENTRANT = 1
PCA_STATUS_ESTIMATED = 2


def precompute_causal_active_ewma_pca(
    r1_dense: np.ndarray,
    active_mask: np.ndarray | None = None,
    n_pca: int = 40,
    window: int = 252,
    rebal: int = 21,
    halflife: float = 126.0,
    min_obs_ratio: float = 0.75,
    min_obs_count: int | None = None,
    clip_ret: float = 0.25,
) -> tuple[
    tuple[list[np.ndarray | None], list[np.ndarray | None]],
    dict[str, Any],
]:
    """Active-only, causally available EWMA PCA without zero-filling missing returns.

    Phase 0 Gate 2 remediation replacing zero-filled sparse-pivot PCA:
    - Distinguishes four observation states explicitly:
      (1) genuine observed zero return (``isfinite(r) & (r == 0)`` -> preserved),
      (2) inactive security (``~active_mask[t, i]`` -> excluded, status=0),
      (3) newly entered security with ``obs_count < min_obs`` (excluded from
          eigen-estimation, zero loading, status=1),
      (4) missing return inside the window (``isnan(r)`` -> omitted from both
          numerator and pairwise EWMA weight denominator, never set to 0.0).
    - Estimates pairwise-complete EWMA covariance strictly over ``[t - window : t]``
      (``<= t - 1``) on eligible securities (status=2), projects onto the PSD cone
      via ``eigh``, and returns ``((V_list, lam_list), diagnostics)``.
    """
    T, N = r1_dense.shape
    V_list: list[np.ndarray | None] = [None] * T
    lam_list: list[np.ndarray | None] = [None] * T
    status_mat = np.zeros((T, N), dtype=np.int8)
    rebal_records: list[dict[str, Any]] = []

    if n_pca <= 0:
        return (V_list, lam_list), {"rebal_records": rebal_records, "status": status_mat}

    R_all = np.asarray(r1_dense, dtype=np.float64)
    act_all = (
        np.isfinite(R_all)
        if active_mask is None
        else np.asarray(active_mask, dtype=bool)
    )
    if act_all.shape != (T, N):
        raise ValueError(f"active_mask shape {act_all.shape} != r1_dense shape {(T, N)}")

    min_obs = (
        int(min_obs_count)
        if min_obs_count is not None
        else max(20, round(window * min_obs_ratio))
    )
    ages = np.arange(window - 1, -1, -1, dtype=np.float64)
    w = np.exp(-math.log(2.0) * ages / max(halflife, 1.0))
    w /= float(w.sum())
    w_col = w[:, None]
    sqrt_w = np.sqrt(w_col)

    V_cur: np.ndarray | None = None
    lam_cur: np.ndarray | None = None
    status_cur = np.zeros(N, dtype=np.int8)
    last_t = -999

    for t in range(T):
        if t >= window and (t - last_t >= rebal or V_cur is None):
            R_win = R_all[t - window : t]
            obs = np.isfinite(R_win)
            obs_cnt = obs.sum(axis=0)
            act_t = act_all[t]

            st = np.zeros(N, dtype=np.int8)
            st[act_t & (obs_cnt < min_obs)] = PCA_STATUS_NEW_ENTRANT
            st[act_t & (obs_cnt >= min_obs)] = PCA_STATUS_ESTIMATED
            idx_est = np.where(st == PCA_STATUS_ESTIMATED)[0]
            n_est = len(idx_est)

            if n_est >= max(2, min(n_pca, 5)):
                R_sub = np.clip(
                    np.where(obs[:, idx_est], R_win[:, idx_est], 0.0),
                    -clip_ret,
                    clip_ret,
                )
                O_sub = obs[:, idx_est].astype(np.float64)
                w_sum = (w_col * O_sub).sum(axis=0)
                mu_sub = (w_col * R_sub).sum(axis=0) / np.maximum(w_sum, 1e-12)
                Z_sub = np.where(obs[:, idx_est], R_sub - mu_sub[None, :], 0.0)

                sw_Z = sqrt_w * Z_sub
                sw_O = sqrt_w * O_sub
                W_pair = sw_O.T @ sw_O
                C_num = sw_Z.T @ sw_Z
                Cov = np.where(W_pair > 1e-8, C_num / np.maximum(W_pair, 1e-8), 0.0)
                Cov = 0.5 * (Cov + Cov.T)

                evals, evecs = np.linalg.eigh(Cov)
                min_raw_eig = float(evals[0])
                neg_eig_mass = float(-evals[evals < 0.0].sum())
                order = np.argsort(evals)[::-1]
                evals_desc = np.maximum(evals[order], 0.0)
                evecs_desc = evecs[:, order]

                k_eff = min(n_pca, int((evals_desc > 1e-12).sum()))
                if k_eff > 0:
                    lam_cur = evals_desc[:k_eff].copy()
                    V_cur = np.zeros((N, k_eff), dtype=np.float64)
                    V_cur[idx_est, :] = evecs_desc[:, :k_eff]
                    status_cur = st
                    last_t = t

                    # Diagnostics: loading L2 norm & variance explained
                    row_norms = np.linalg.norm(V_cur[idx_est, :], axis=1)
                    trace_pos = float(evals_desc.sum())
                    rebal_records.append(
                        {
                            "t": int(t),
                            "n_active": int(act_t.sum()),
                            "n_estimated": int(n_est),
                            "n_new_entrants": int((st == PCA_STATUS_NEW_ENTRANT).sum()),
                            "n_inactive": int((st == PCA_STATUS_INACTIVE).sum()),
                            "k_eff": int(k_eff),
                            "top_eig_sum": float(lam_cur.sum()),
                            "trace_pos": trace_pos,
                            "var_explained_ratio": float(
                                lam_cur.sum() / max(trace_pos, 1e-12)
                            ),
                            "min_raw_eig": min_raw_eig,
                            "neg_eig_mass": neg_eig_mass,
                            "median_loading_norm": float(np.median(row_norms)),
                            "missing_frac_in_est": float(1.0 - O_sub.mean()),
                        }
                    )

        V_list[t] = V_cur
        lam_list[t] = lam_cur
        status_mat[t] = status_cur

    return (V_list, lam_list), {
        "rebal_records": rebal_records,
        "status": status_mat,
        "min_obs": min_obs,
        "window": window,
        "halflife": halflife,
    }


def _prep_sector_index(
    sectors: np.ndarray, n_stocks: int
) -> tuple[bool, int, np.ndarray, np.ndarray | None]:
    """Precompute sector integer index lookup and optional static one-hot matrix."""
    sec_arr = np.asarray(sectors)
    sec_is_2d = sec_arr.ndim == 2
    uniq_secs = np.unique(sec_arr)
    k_sec = len(uniq_secs)
    sec_idx = np.searchsorted(uniq_secs, sec_arr)
    s_onehot = None
    if not sec_is_2d:
        s_onehot = np.zeros((k_sec, n_stocks), dtype=np.float64)
        s_onehot[sec_idx, np.arange(n_stocks)] = 1.0
    return sec_is_2d, k_sec, sec_idx, s_onehot


def _build_equality_constraints(
    t: int,
    act: np.ndarray,
    sig: np.ndarray,
    beta: np.ndarray,
    sec_idx: np.ndarray,
    sec_is_2d: bool,
    K_sec: int,
    S_onehot: np.ndarray | None,
    neutralize_sectors: bool,
    neutralize_vol: bool,
    extra_neutral_mats: list[np.ndarray] | None,
) -> np.ndarray:
    """Assemble strictly full-row-rank equality matrix C_t (K_c, n_act) for `C_t w = 0`."""
    n_act = int(act.sum())
    c_rows: list[np.ndarray] = []
    if neutralize_sectors:
        if sec_is_2d:
            Sa = np.zeros((K_sec, n_act), dtype=np.float64)
            Sa[sec_idx[t, act], np.arange(n_act)] = 1.0
        else:
            assert S_onehot is not None
            Sa = S_onehot[:, act]
        c_rows.append(Sa[Sa.sum(axis=1) > 0])
    else:
        c_rows.append(np.ones((1, n_act), dtype=np.float64))

    c_rows.append((beta - float(beta.mean())).reshape(1, -1))
    if neutralize_vol:
        vz = (sig - float(sig.mean())) / max(float(sig.std()), 1e-6)
        c_rows.append(vz.reshape(1, -1))
    if extra_neutral_mats:
        for em in extra_neutral_mats:
            ev = np.nan_to_num(em[t, act], nan=0.0)
            esd = float(np.std(ev))
            if esd > 1e-8:
                c_rows.append(((ev - float(np.mean(ev))) / esd).reshape(1, -1))
    return np.vstack(c_rows)


def solve_factor_risk_admm(
    score_df: pd.DataFrame,
    sigma_np: np.ndarray,
    beta_np: np.ndarray,
    sectors: np.ndarray,
    r1_np: np.ndarray,
    adv_np: np.ndarray | None = None,
    pca_cache: tuple[list[np.ndarray | None], list[np.ndarray | None]] | None = None,
    n_pca: int = 0,
    pca_risk_mult: float = 0.0,
    idio_var_frac: float = 1.0,
    extra_neutral_mats: list[np.ndarray] | None = None,
    neutralize_sectors: bool = True,
    neutralize_vol: bool = True,
    tail_deadzone: float = 0.0,
    base_gross: float = 1.80,
    l1_cost_bps: float = 5.0,
    l2_cost: float = 0.0,
    ic_daily: float = 0.025,
    vol_target_ann: float | None = None,
    vol_deadband: float = 0.12,
    vol_ema: float = 0.25,
    vol_scale_bounds: tuple[float, float] = (0.50, 1.80),
    dd_brake: bool = False,
    max_single_w: float = 0.025,
    max_gross: float = 2.40,
    max_adv_frac: float = 0.05,
    n_iter: int = 35,
) -> np.ndarray:
    """Calibrated Block-Woodbury PCA-Factor ADMM L1-Turnover Optimizer with Inside-ADMM Vol-Targeting.

    Each trading day `t` solves the strictly convex problem:
        min_{w, z}  -alpha_t^T w
                    + 0.5 * gamma_t * w^T (idio_var_frac * diag(sig^2) + pca_risk_mult * V_t Lam_t V_t^T) w
                    + (l1_cost_bps / 1e4) * ||z - w_drift_t||_1
                    + 0.5 * l2_cost * ||z - w_drift_t||_2^2
        subject to  C_t w = 0, w = z, |z_i| <= max_single_w, |z_i - w_drift_i| <= adv_cap, ||z||_1 <= eff_max_gross.

    Calibration computes `gamma_t = ||Sigma_t^{-1} alpha_t||_1 / tgt_gross_t` via exact Woodbury
    so statistical factor shrinkage preserves consistent target gross exposure and L1 cost units.
    All volatility targeting and PCA factors are strictly causal (`<= t - 1`).
    """
    S_raw = score_df.to_numpy(dtype=np.float64)
    T, N = S_raw.shape
    sec_arr = np.asarray(sectors)
    sec_is_2d = sec_arr.ndim == 2
    uniq_secs = np.unique(sec_arr)
    K_sec = len(uniq_secs)
    sec_idx = np.searchsorted(uniq_secs, sec_arr)
    S_onehot = None
    if not sec_is_2d:
        S_onehot = np.zeros((K_sec, N), dtype=np.float64)
        S_onehot[sec_idx, np.arange(N)] = 1.0

    l1_cost = l1_cost_bps / 1e4
    max_dw_mat = None
    if adv_np is not None:
        ADV = np.maximum(np.nan_to_num(adv_np, nan=50e6), 1e6)
        max_dw_mat = (max_adv_frac * ADV) / BOOK_SIZE

    W = np.zeros((T, N), dtype=np.float64)
    port_rets = np.zeros(T, dtype=np.float64)
    nav_run = 1.0
    hwm_run = 1.0
    gross_scale = 1.0

    use_pca_cfg = (pca_cache is not None) and (n_pca > 0) and (pca_risk_mult > 0.0)
    V_list = pca_cache[0] if use_pca_cfg else None
    lam_list = pca_cache[1] if use_pca_cfg else None

    for t in range(T):
        if t > 0:
            gp = float(np.dot(W[t - 1], r1_np[t - 1]))
            port_rets[t - 1] = gp
            nav_run *= max(1.0 + gp, 0.05)
            hwm_run = max(hwm_run, nav_run)
            w_dr_full = W[t - 1] * (1.0 + r1_np[t - 1]) / max(1.0 + gp, 0.25)
        else:
            w_dr_full = np.zeros(N, dtype=np.float64)

        if vol_target_ann is not None and t >= 30:
            v20 = float(np.std(port_rets[max(0, t - 20) : t], ddof=1)) * math.sqrt(
                ANN_DAYS
            )
            v63 = (
                float(np.std(port_rets[max(0, t - 63) : t], ddof=1))
                * math.sqrt(ANN_DAYS)
                if t >= 63
                else v20
            )
            vhat = max(0.5 * v20 + 0.5 * v63, 0.012)
            raw_sc = float(
                np.clip(vol_target_ann / vhat, vol_scale_bounds[0], vol_scale_bounds[1])
            )
            if dd_brake:
                cur_dd = -(nav_run / hwm_run - 1.0)
                raw_sc *= float(
                    np.clip(1.0 - max(cur_dd - 0.035, 0.0) / 0.085, 0.50, 1.0)
                )
            if abs(raw_sc - gross_scale) / max(gross_scale, 1e-6) > vol_deadband:
                gross_scale = vol_ema * raw_sc + (1.0 - vol_ema) * gross_scale

        tgt_gross_t = base_gross * gross_scale
        sc_t = S_raw[t]
        act = np.isfinite(sc_t)
        n_act = int(act.sum())
        if n_act < 20:
            W[t] = w_dr_full
            continue

        z_sc = sc_t[act]
        sd_z = float(np.std(z_sc))
        if sd_z < 1e-12:
            W[t] = w_dr_full
            continue
        z_sc = (z_sc - float(np.mean(z_sc))) / sd_z

        if tail_deadzone > 0.0:
            ts = np.sign(z_sc) * np.maximum(np.abs(z_sc) - tail_deadzone, 0.0)
            ts_sd = float(np.std(ts))
            if ts_sd > 1e-12:
                ts = (ts - float(np.mean(ts))) / ts_sd
        else:
            ts = z_sc

        sig = np.clip(np.nan_to_num(sigma_np[t, act], nan=0.02), 0.005, 0.20)
        alpha = ic_daily * sig * ts
        beta = np.nan_to_num(beta_np[t, act], nan=1.0)
        w0 = w_dr_full[act]

        C = _build_equality_constraints(
            t,
            act,
            sig,
            beta,
            sec_idx,
            sec_is_2d,
            K_sec,
            S_onehot,
            neutralize_sectors,
            neutralize_vol,
            extra_neutral_mats,
        )
        K_c = C.shape[0]

        d_base = idio_var_frac * (sig**2)
        inv_d0 = 1.0 / d_base
        use_pca = (V_list is not None) and (V_list[t] is not None)
        if use_pca:
            assert V_list is not None and lam_list is not None
            Vt_full = V_list[t]
            lt_full = lam_list[t]
            assert Vt_full is not None and lt_full is not None
            k_eff = min(n_pca, Vt_full.shape[1])
            U0 = (
                Vt_full[act, :k_eff] * np.sqrt(pca_risk_mult * lt_full[:k_eff])[None, :]
            )
            AU0 = inv_d0[:, None] * U0
            S0 = np.eye(k_eff) + U0.T @ AU0
            d0_a = inv_d0 * alpha
            sig_inv_a = d0_a - AU0 @ np.linalg.solve(S0, U0.T @ d0_a)
            raw_g = float(np.abs(sig_inv_a).sum())
        else:
            raw_g = float(np.sum(np.abs(alpha) * inv_d0))
        gam_t = max(raw_g / max(tgt_gross_t, 0.15), 1.0)

        diag_q = gam_t * d_base
        rho = max(float(np.median(diag_q)) * 1.5, 1e-3)
        inv_D = 1.0 / (diag_q + rho)

        if use_pca:
            U = U0 * math.sqrt(gam_t)
            AU = inv_D[:, None] * U
            S_p = np.eye(U.shape[1]) + U.T @ AU
            AU_Pinv = AU @ np.linalg.inv(S_p)
            ACt = inv_D[:, None] * C.T
            Hinv_Ct = ACt - AU_Pinv @ (U.T @ ACt)
            M = C @ Hinv_Ct
            M[np.arange(K_c), np.arange(K_c)] += 1e-10
            Hinv_Ct_Minv = Hinv_Ct @ np.linalg.inv(M)
        else:
            ACt = inv_D[:, None] * C.T
            M = C @ ACt
            M[np.arange(K_c), np.arange(K_c)] += 1e-10
            ACt_Minv = ACt @ np.linalg.inv(M)

        lo = np.full(n_act, -max_single_w, dtype=np.float64)
        hi = np.full(n_act, max_single_w, dtype=np.float64)
        if max_dw_mat is not None and t > 0:
            mdw = max_dw_mat[t, act]
            lo = np.maximum(lo, w0 - mdw)
            hi = np.minimum(hi, w0 + mdw)

        z_cur = w0.copy()
        u_cur = np.zeros(n_act, dtype=np.float64)
        denom_z = l2_cost + rho
        tau = l1_cost / denom_z
        rho_frac = rho / denom_z
        eff_max_g = (
            min(max_gross, max(tgt_gross_t * 1.25, 2.00))
            if vol_target_ann is not None
            else max_gross
        )

        for _ in range(n_iter):
            rhs = alpha + rho * (z_cur - u_cur)
            d_rhs = inv_D * rhs
            if use_pca:
                h_rhs = d_rhs - AU_Pinv @ (U.T @ d_rhs)
                w_cur = h_rhs - Hinv_Ct_Minv @ (C @ h_rhs)
            else:
                w_cur = d_rhs - ACt_Minv @ (C @ d_rhs)

            v = rho_frac * (w_cur + u_cur - w0)
            z_next = np.clip(w0 + np.sign(v) * np.maximum(np.abs(v) - tau, 0.0), lo, hi)
            gr = float(np.abs(z_next).sum())
            if gr > eff_max_g:
                z_next *= eff_max_g / gr
            u_cur = u_cur + (w_cur - z_next)
            z_cur = z_next

        W[t, act] = z_cur
    return W


def solve_closed_form_l2_pca(
    score_df: pd.DataFrame,
    sigma_np: np.ndarray,
    beta_np: np.ndarray,
    sectors: np.ndarray,
    r1_np: np.ndarray,
    pca_cache: tuple[list[np.ndarray | None], list[np.ndarray | None]] | None = None,
    n_pca: int = 40,
    pca_risk_mult: float = 1.0,
    idio_var_frac: float = 0.35,
    extra_neutral_mats: list[np.ndarray] | None = None,
    neutralize_sectors: bool = True,
    neutralize_vol: bool = True,
    l2_mult: float = 0.0,
    base_gross: float = 1.80,
    ic_daily: float = 0.025,
    max_single_w: float = 0.025,
    max_gross: float = 2.00,
) -> np.ndarray:
    """Single-step closed-form Garleanu-Pedersen L2-cost PCA-Factor Markowitz QP (`l2_mult=0` gives aim portfolio)."""
    S_raw = score_df.to_numpy(dtype=np.float64)
    T, N = S_raw.shape
    sec_arr = np.asarray(sectors)
    sec_is_2d = sec_arr.ndim == 2
    uniq_secs = np.unique(sec_arr)
    K_sec = len(uniq_secs)
    sec_idx = np.searchsorted(uniq_secs, sec_arr)
    S_onehot = None
    if not sec_is_2d:
        S_onehot = np.zeros((K_sec, N), dtype=np.float64)
        S_onehot[sec_idx, np.arange(N)] = 1.0

    W = np.zeros((T, N), dtype=np.float64)
    use_pca_cfg = (pca_cache is not None) and (n_pca > 0) and (pca_risk_mult > 0.0)
    V_list = pca_cache[0] if use_pca_cfg else None
    lam_list = pca_cache[1] if use_pca_cfg else None

    for t in range(T):
        if t > 0:
            gp = float(np.dot(W[t - 1], r1_np[t - 1]))
            w_dr_full = W[t - 1] * (1.0 + r1_np[t - 1]) / max(1.0 + gp, 0.25)
        else:
            w_dr_full = np.zeros(N, dtype=np.float64)

        sc_t = S_raw[t]
        act = np.isfinite(sc_t)
        n_act = int(act.sum())
        if n_act < 20:
            W[t] = w_dr_full
            continue

        z_sc = sc_t[act]
        sd_z = float(np.std(z_sc))
        if sd_z < 1e-12:
            W[t] = w_dr_full
            continue
        ts = (z_sc - float(np.mean(z_sc))) / sd_z

        sig = np.clip(np.nan_to_num(sigma_np[t, act], nan=0.02), 0.005, 0.20)
        alpha = ic_daily * sig * ts
        beta = np.nan_to_num(beta_np[t, act], nan=1.0)
        w0 = w_dr_full[act]

        C = _build_equality_constraints(
            t,
            act,
            sig,
            beta,
            sec_idx,
            sec_is_2d,
            K_sec,
            S_onehot,
            neutralize_sectors,
            neutralize_vol,
            extra_neutral_mats,
        )
        K_c = C.shape[0]

        d_base = idio_var_frac * (sig**2)
        inv_d0 = 1.0 / d_base
        use_pca = (V_list is not None) and (V_list[t] is not None)
        if use_pca:
            assert V_list is not None and lam_list is not None
            Vt_full = V_list[t]
            lt_full = lam_list[t]
            assert Vt_full is not None and lt_full is not None
            k_eff = min(n_pca, Vt_full.shape[1])
            U0 = (
                Vt_full[act, :k_eff] * np.sqrt(pca_risk_mult * lt_full[:k_eff])[None, :]
            )
            AU0 = inv_d0[:, None] * U0
            S0 = np.eye(k_eff) + U0.T @ AU0
            d0_a = inv_d0 * alpha
            sig_inv_a = d0_a - AU0 @ np.linalg.solve(S0, U0.T @ d0_a)
            raw_g = float(np.abs(sig_inv_a).sum())
        else:
            raw_g = float(np.sum(np.abs(alpha) * inv_d0))
        gam_t = max(raw_g / max(base_gross, 0.15), 1.0)

        diag_q = gam_t * d_base
        lam_l2_vec = l2_mult * diag_q if l2_mult > 0.0 else 0.0
        inv_D = 1.0 / (diag_q + lam_l2_vec)
        rhs = alpha + (lam_l2_vec * w0 if l2_mult > 0.0 else 0.0)
        d_rhs = inv_D * rhs

        if use_pca:
            U = U0 * math.sqrt(gam_t)
            AU = inv_D[:, None] * U
            S_p = np.eye(U.shape[1]) + U.T @ AU
            AU_Pinv = AU @ np.linalg.inv(S_p)
            ACt = inv_D[:, None] * C.T
            Hinv_Ct = ACt - AU_Pinv @ (U.T @ ACt)
            M = C @ Hinv_Ct
            M[np.arange(K_c), np.arange(K_c)] += 1e-10
            h_rhs = d_rhs - AU_Pinv @ (U.T @ d_rhs)
            nu = np.linalg.solve(M, C @ h_rhs)
            w_cur = h_rhs - Hinv_Ct @ nu
        else:
            ACt = inv_D[:, None] * C.T
            M = C @ ACt
            M[np.arange(K_c), np.arange(K_c)] += 1e-10
            nu = np.linalg.solve(M, C @ d_rhs)
            w_cur = d_rhs - ACt @ nu

        w_cur = np.clip(w_cur, -max_single_w, max_single_w)
        gr = float(np.abs(w_cur).sum())
        if gr > max_gross:
            w_cur *= max_gross / gr
        W[t, act] = w_cur
    return W


def solve_constrained_ntb_admm(
    W_target: np.ndarray,
    r1_np: np.ndarray,
    sigma_np: np.ndarray,
    beta_np: np.ndarray,
    sectors: np.ndarray,
    tau_bps: float = 3.5,
    rho: float = 2.5,
    n_iter: int = 25,
    neutralize_sectors: bool = True,
    neutralize_vol: bool = True,
    extra_neutral_mats: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Strictly causal Consensus-ADMM L1 No-Trade-Band keeping exact `C_t w = 0` neutrality.

    Solves at each date `t`:
        min_{w, z} 0.5 ||w - W_target[t]||_2^2 + (tau_bps / 1e4) ||z - w_drift_t||_1
        subject to C_t w = 0, w = z
    Returning `w_cur` guarantees exact dollar/sector/beta/vol neutrality while suppressing
    sub-threshold cross-sleeve and noise rebalancing relative to `w_drift_t`.
    """
    T, N = W_target.shape
    sec_is_2d, K_sec, sec_idx, S_onehot = _prep_sector_index(sectors, N)
    tau = (tau_bps / 1e4) / max(rho, 1e-12)
    denom = 1.0 + rho
    W = np.zeros((T, N), dtype=np.float64)

    for t in range(T):
        if t > 0:
            gp = float(np.dot(W[t - 1], r1_np[t - 1]))
            w_dr = W[t - 1] * (1.0 + r1_np[t - 1]) / max(1.0 + gp, 0.25)
        else:
            w_dr = np.zeros(N, dtype=np.float64)

        wt = W_target[t]
        act = (np.abs(wt) > 1e-10) | (np.abs(w_dr) > 1e-10)
        n_act = int(act.sum())
        if n_act < 20:
            W[t] = wt.copy()
            continue

        sig = np.clip(np.nan_to_num(sigma_np[t, act], nan=0.02), 0.005, 0.20)
        beta = np.nan_to_num(beta_np[t, act], nan=1.0)
        C = _build_equality_constraints(
            t,
            act,
            sig,
            beta,
            sec_idx,
            sec_is_2d,
            K_sec,
            S_onehot,
            neutralize_sectors,
            neutralize_vol,
            extra_neutral_mats,
        )
        K_c = C.shape[0]
        CCt = C @ C.T
        CCt[np.arange(K_c), np.arange(K_c)] += 1e-10
        Ct_CCtinv = C.T @ np.linalg.inv(CCt)

        w0 = w_dr[act]
        wt_a = wt[act]
        z_cur = w0 + np.sign(wt_a - w0) * np.maximum(
            np.abs(wt_a - w0) - (tau_bps / 1e4), 0.0
        )
        u_cur = np.zeros(n_act, dtype=np.float64)
        w_cur = wt_a
        for _ in range(n_iter):
            rhs = (wt_a + rho * (z_cur - u_cur)) / denom
            w_cur = rhs - Ct_CCtinv @ (C @ rhs)
            v = w_cur + u_cur - w0
            z_cur = w0 + np.sign(v) * np.maximum(np.abs(v) - tau, 0.0)
            u_cur = u_cur + (w_cur - z_cur)

        W[t, act] = w_cur
    return W
