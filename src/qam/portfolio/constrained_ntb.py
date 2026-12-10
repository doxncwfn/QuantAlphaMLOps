"""Strictly causal cross-sectional conditioning, PIT-masked EWMA PCA, and Constrained ADMM-NTB.

Reusable portfolio-layer helpers (sibling to `allocation.py` and `construction.py`):
- `xs_rankgauss`: Per-date cross-sectional RankGauss transform on finite entries.
- `precompute_pit_masked_ewma_pca`: Trailing EWMA PCA fit strictly on stocks active at `t - 1`
  using returns `r1_mat[t - window : t]` (eliminates future-entrant SVD contamination).
- `solve_constrained_ntb_admm`: Strictly causal Consensus-ADMM L1 No-Trade-Band relative to
  drifted previous weights `w_drift_t` while enforcing exact `C_t w = 0` neutrality
  (2-D PIT sectors, dollar, centered beta, standardized volatility, plus optional style factors).
- `check_neutrality_bounds`: Max absolute dollar, sector, beta, and vol-z exposure audit.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.special import erfinv
from scipy.stats import rankdata

DRIFT_FLOOR = 0.25
SIGMA_FALLBACK = 0.02
SIGMA_CLIP = (0.005, 0.20)
BETA_FALLBACK = 1.0
ACTIVE_EPS = 1e-10
MIN_NAMES = 20
VZ_SD_MIN = 1e-6
EXTRA_SD_MIN = 1e-8
RIDGE = 1e-10


def xs_rankgauss(score_df: pd.DataFrame, min_names: int = 10) -> pd.DataFrame:
    """Apply per-date cross-sectional RankGauss transform strictly within each date."""
    arr = score_df.to_numpy(dtype=np.float64)
    out = np.full_like(arr, np.nan)
    for t in range(arr.shape[0]):
        m = np.isfinite(arr[t])
        n = int(m.sum())
        if n < min_names:
            continue
        rk = rankdata(arr[t, m]).astype(np.float64)
        u = np.clip((rk - 0.5) / n, 0.5 / n, 1.0 - 0.5 / n)
        out[t, m] = math.sqrt(2.0) * erfinv(2.0 * u - 1.0)
    return pd.DataFrame(out, index=score_df.index, columns=score_df.columns)


def precompute_pit_masked_ewma_pca(
    r1_mat: np.ndarray,
    active_mask: np.ndarray,
    n_pca: int = 40,
    window: int = 252,
    rebal: int = 21,
    halflife: float = 126.0,
) -> tuple[list[np.ndarray | None], list[np.ndarray | None]]:
    """Compute strictly PIT-masked trailing EWMA PCA loadings V_t (N, k) and eigenvalues lam_t (k,).

    At trading date `t`, SVD is fit exclusively on realized returns `r1_mat[t - window : t]`
    (strictly `<= t - 1`) restricted to columns where `active_mask[t - 1]` is True.
    Inactive stocks receive zero loading, preventing future universe entrants from entering SVD.
    """
    T, N = r1_mat.shape
    if active_mask.shape != (T, N):
        raise ValueError(
            f"active_mask shape {active_mask.shape} != r1_mat shape {(T, N)}"
        )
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
            act_cols = np.flatnonzero(active_mask[t - 1])
            if len(act_cols) >= n_pca + 5:
                R_win = np.clip(
                    np.nan_to_num(r1_mat[t - window : t][:, act_cols], nan=0.0),
                    -0.25,
                    0.25,
                )
                mu = (R_win * w_col).sum(axis=0, keepdims=True)
                Rw = (R_win - mu) * sqrt_w
                _u, s_vals, vt = np.linalg.svd(Rw, full_matrices=False)
                k_eff = min(n_pca, len(s_vals))
                lam_cur = (s_vals[:k_eff] ** 2).copy()
                V_full = np.zeros((N, k_eff), dtype=np.float64)
                V_full[act_cols, :] = vt[:k_eff].T
                V_cur = V_full
                last_t = t
        V_list[t] = V_cur
        lam_list[t] = lam_cur
    return V_list, lam_list


def _build_pit_equality_matrix(
    t: int,
    act: np.ndarray,
    sig: np.ndarray,
    beta: np.ndarray,
    sec_idx: np.ndarray,
    k_sec: int,
    neutralize_sectors: bool,
    neutralize_vol: bool,
    extra_neutral_mats: list[np.ndarray] | None,
) -> np.ndarray:
    """Assemble full-row-rank equality constraint matrix C_t (K_c, n_act) for C_t w = 0."""
    n_act = int(act.sum())
    rows: list[np.ndarray] = []
    if neutralize_sectors:
        Sa = np.zeros((k_sec, n_act), dtype=np.float64)
        Sa[sec_idx[t, act], np.arange(n_act)] = 1.0
        rows.append(Sa[Sa.sum(axis=1) > 0])
    else:
        rows.append(np.ones((1, n_act), dtype=np.float64))

    rows.append((beta - float(beta.mean())).reshape(1, -1))
    if neutralize_vol:
        vz = (sig - float(sig.mean())) / max(float(sig.std()), VZ_SD_MIN)
        rows.append(vz.reshape(1, -1))
    if extra_neutral_mats:
        for em in extra_neutral_mats:
            ev = np.nan_to_num(em[t, act], nan=0.0)
            esd = float(np.std(ev))
            if esd > EXTRA_SD_MIN:
                rows.append(((ev - float(np.mean(ev))) / esd).reshape(1, -1))
    return np.vstack(rows)


def solve_constrained_ntb_admm(
    W_target: np.ndarray,
    r1_np: np.ndarray,
    sigma_np: np.ndarray,
    beta_np: np.ndarray,
    sectors_2d: np.ndarray,
    tau_bps: float = 3.5,
    rho: float = 2.5,
    n_iter: int = 25,
    neutralize_sectors: bool = True,
    neutralize_vol: bool = True,
    extra_neutral_mats: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Strictly causal Consensus-ADMM L1 No-Trade-Band enforcing exact `C_t w = 0` neutrality.

    Solves at each date `t`:
        min_{w, z} 0.5 ||w - W_target[t]||_2^2 + (tau_bps / 1e4) ||z - w_drift_t||_1
        subject to C_t w = 0, w = z
    where `sectors_2d` MUST be a 2-D `[T, N]` point-in-time sector matrix.
    Returning `w_cur` guarantees exact dollar, sector, beta, and volatility neutrality while
    suppressing sub-threshold cross-sleeve rebalancing relative to `w_drift_t`.
    """
    sec_arr = np.asarray(sectors_2d)
    if sec_arr.ndim != 2 or sec_arr.shape != W_target.shape:
        raise ValueError(
            f"sectors_2d must be 2-D PIT matrix matching W_target {W_target.shape}, got {sec_arr.shape}"
        )

    T, N = W_target.shape
    uniq_secs = np.unique(sec_arr)
    k_sec = len(uniq_secs)
    sec_idx = np.searchsorted(uniq_secs, sec_arr)

    tau_raw = tau_bps / 1e4
    tau = tau_raw / max(rho, 1e-12)
    denom = 1.0 + rho
    W = np.zeros((T, N), dtype=np.float64)

    for t in range(T):
        if t > 0:
            gp = float(np.dot(W[t - 1], r1_np[t - 1]))
            w_dr = W[t - 1] * (1.0 + r1_np[t - 1]) / max(1.0 + gp, DRIFT_FLOOR)
        else:
            w_dr = np.zeros(N, dtype=np.float64)

        wt = W_target[t]
        act = (np.abs(wt) > ACTIVE_EPS) | (np.abs(w_dr) > ACTIVE_EPS)
        n_act = int(act.sum())
        if n_act < MIN_NAMES:
            W[t] = wt.copy()
            continue

        sig = np.clip(
            np.nan_to_num(sigma_np[t, act], nan=SIGMA_FALLBACK),
            SIGMA_CLIP[0],
            SIGMA_CLIP[1],
        )
        beta = np.nan_to_num(beta_np[t, act], nan=BETA_FALLBACK)
        C = _build_pit_equality_matrix(
            t,
            act,
            sig,
            beta,
            sec_idx,
            k_sec,
            neutralize_sectors,
            neutralize_vol,
            extra_neutral_mats,
        )
        k_c = C.shape[0]
        CCt = C @ C.T
        CCt[np.arange(k_c), np.arange(k_c)] += RIDGE
        Ct_CCtinv = C.T @ np.linalg.inv(CCt)

        w0 = w_dr[act]
        wt_a = wt[act]
        z_cur = w0 + np.sign(wt_a - w0) * np.maximum(np.abs(wt_a - w0) - tau_raw, 0.0)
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


def check_neutrality_bounds(
    W: np.ndarray,
    sectors_2d: np.ndarray,
    beta_np: np.ndarray,
    sigma_np: np.ndarray,
    start_idx: int = 252,
) -> dict[str, float]:
    """Audit max absolute dollar, sector, centered-beta, and vol-z exposures over `[start_idx:]`."""
    sl = slice(start_idx, None)
    Ws = W[sl]
    sec_s = np.asarray(sectors_2d)[sl]
    max_net = float(np.max(np.abs(Ws.sum(axis=1)))) * 100.0
    max_sec = 0.0
    for s_id in np.unique(sec_s):
        se = float(np.max(np.abs(np.where(sec_s == s_id, Ws, 0.0).sum(axis=1))))
        max_sec = max(max_sec, se)

    max_beta = 0.0
    max_volz = 0.0
    for ti in range(Ws.shape[0]):
        w = Ws[ti]
        act = np.abs(w) > ACTIVE_EPS
        if int(act.sum()) < MIN_NAMES:
            continue
        b = np.nan_to_num(beta_np[start_idx + ti, act], nan=BETA_FALLBACK)
        bc = b - float(b.mean())
        max_beta = max(max_beta, float(abs(np.dot(w[act], bc))))
        sg = np.clip(
            np.nan_to_num(sigma_np[start_idx + ti, act], nan=SIGMA_FALLBACK),
            SIGMA_CLIP[0],
            SIGMA_CLIP[1],
        )
        vz = (sg - float(sg.mean())) / max(float(sg.std()), VZ_SD_MIN)
        max_volz = max(max_volz, float(abs(np.dot(w[act], vz))))

    return {
        "MaxNet(%)": round(max_net, 4),
        "MaxSec(%)": round(max_sec * 100.0, 4),
        "MaxBetaC(%)": round(max_beta * 100.0, 4),
        "MaxVolZ(%)": round(max_volz * 100.0, 4),
    }
