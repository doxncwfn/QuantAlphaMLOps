"""Target & zero-leakage (t-1) risk matrix construction for raw_1d, risk_1d, raw_5d, risk_5d."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from v27.backtest.execution import compute_execution_panels_from_arrays
from v27.config import DataConfig
from v27.features.market_context import build_market_features
from v27.features.normalizer import cs_normalize, cs_normalize_with_validity

OPEN_TO_OPEN_TARGET_POLICY = (
    "execution_aligned_open_to_open: for a signal generated after Close[t-1] using "
    "strictly <= Close[t-1] features, entry is Open[t] and horizon-h exit is Open[t+h] "
    "(no pre-entry Close[t-1]->Open[t] overnight return). Corporate actions and dividends "
    "use CRSP regular ret[s] / (close[s]/open[s]) overnight decomposition; terminal "
    "delisting returns dlret[s] attach strictly after Close[s] and settle into cash "
    "(0% post-settlement) for remaining horizon sessions. Labels crossing an invalid "
    "security-history boundary (disallowed SHRCD or non-eligible status) inside [t..t+h] "
    "are masked to NaN and tracked in boundary_invalid_flags."
)


@dataclass
class PreparedAlphaDataset:
    """Host- or device-staged normalized features, targets, and lagged risk arrays."""

    calendar: np.ndarray
    active_ids: np.ndarray
    features: Sequence[str]
    slots: np.ndarray
    decision_indices: np.ndarray
    D: int
    N: int
    n_feat: int
    m_dim: int
    Xn_g: torch.Tensor
    Y_map: dict[str, torch.Tensor]
    sigma_prev: np.ndarray
    beta_prev: np.ndarray
    mom60_prev: np.ndarray
    slots_g: torch.Tensor
    bad_cs_g: torch.Tensor
    M_g: torch.Tensor
    look_off: torch.Tensor
    target_convention: str = "close_to_close_legacy"
    schema_manifests: dict[str, Any] | None = None


DELISTING_SETTLEMENT_POLICY = (
    "cash_zero_post_settlement: incorporate recorded delisting settlement return "
    "(ret_total including dlret) on delist_date, terminate equity path at settlement, "
    "hold cash (0% return) for remaining horizon sessions without fabricating "
    "post-delisting returns; ordinary missing returns remain NaN."
)


def build_delisting_safe_forward_returns(
    ret_total: np.ndarray,
    delist_mask: np.ndarray | None = None,
    horizons: Sequence[int] = (1, 5, 10),
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Build h-day compounded forward returns preserving terminal delisting outcomes.

    Parameters
    ----------
    ret_total : (D, N) array
        Daily total returns (including CRSP ``dlret`` on ``delist_date``).
    delist_mask : (D, N) bool array | None
        True on a security's terminal delisting trading day. If ``None``, all
        missing subsequent returns are treated as ordinary missing data (``NaN``).
    horizons : sequence of int
        Forward horizons ``h >= 1`` (e.g., 1, 5, 10 trading sessions).

    Returns
    -------
    returns_by_h : dict[int, (D, N) float32]
        Compounded forward returns over ``h`` sessions.
    terminal_delist_flags : dict[int, (D, N) bool]
        True iff the forward horizon terminated early due to a recorded
        delisting settlement (allowing callers to separate terminal outcomes
        from complete paths and from ordinary missing data).
    realized_sessions : dict[int, (D, N) int8]
        Number of active trading sessions realized before exit/settlement
        (``1..h`` for valid entries; ``0`` for invalid/ordinary-missing entries).
    """
    R = np.asarray(ret_total, dtype=np.float64)
    D_, N_ = R.shape
    dl = (
        np.zeros((D_, N_), dtype=bool)
        if delist_mask is None
        else np.asarray(delist_mask, dtype=bool)
    )
    if dl.shape != (D_, N_):
        raise ValueError(f"delist_mask shape {dl.shape} != ret_total shape {R.shape}")

    returns_by_h: dict[int, np.ndarray] = {}
    terminal_flags: dict[int, np.ndarray] = {}
    realized_sessions: dict[int, np.ndarray] = {}

    for h in horizons:
        if h < 1:
            raise ValueError(f"Horizon must be >= 1, got {h}")
        out = np.full((D_, N_), np.nan, dtype=np.float32)
        tflag = np.zeros((D_, N_), dtype=bool)
        sess = np.zeros((D_, N_), dtype=np.int8)

        ok0 = np.isfinite(R)
        gross = np.where(ok0, 1.0 + R, np.nan)
        settled = ok0 & dl
        broken = ~ok0
        n_sess = np.where(ok0, 1, 0).astype(np.int8)

        for k in range(1, h):
            rk = np.full((D_, N_), np.nan, dtype=np.float64)
            dlk = np.zeros((D_, N_), dtype=bool)
            if k < D_:
                rk[: D_ - k] = R[k:]
                dlk[: D_ - k] = dl[k:]
            active = (~settled) & (~broken)
            has_r = active & np.isfinite(rk)
            miss_r = active & (~np.isfinite(rk))
            gross = np.where(has_r, gross * (1.0 + rk), gross)
            n_sess = np.where(has_r, n_sess + 1, n_sess)
            broken = broken | miss_r
            settled = settled | (has_r & dlk)

        valid = (~broken) & np.isfinite(gross)
        out[valid] = (gross[valid] - 1.0).astype(np.float32)
        tflag[valid] = settled[valid]
        sess[valid] = n_sess[valid]

        returns_by_h[int(h)] = out
        terminal_flags[int(h)] = tflag
        realized_sessions[int(h)] = sess

    return returns_by_h, terminal_flags, realized_sessions


def build_open_to_open_targets(
    full_dates: np.ndarray,
    security_ids: np.ndarray,
    open_mat: np.ndarray,
    close_mat: np.ndarray,
    ret_mat: np.ndarray,
    ret_total_mat: np.ndarray,
    dlret_mat: np.ndarray,
    delist_mask: np.ndarray,
    valid_security_mask: np.ndarray | None = None,
    horizons: Sequence[int] = (1, 5),
) -> dict[str, Any]:
    """Construct verified execution-aligned Open[t] -> Open[t+h] training targets.

    Reuses ``compute_execution_panels_from_arrays`` for exact CRSP corporate-
    action, dividend, and post-close delisting settlement math, then additionally
    enforces security-history validity boundaries across ``[t .. exit_day]`` so
    no label crosses an invalid share-code or provenance transition.

    Parameters
    ----------
    full_dates : (D,) datetime64[D] or DatetimeIndex
        Trading calendar aligned with row axis of all matrices.
    security_ids : (N,) int64
        Permanent security identifiers (CRSP PERMNO).
    open_mat, close_mat, ret_mat, ret_total_mat, dlret_mat : (D, N) float arrays
        Raw daily OHLC/return/delisting arrays from ``silver.v_prices`` and
        ``silver.delisting``.
    delist_mask : (D, N) bool array
        True on a security's recorded terminal ``delist_date``.
    valid_security_mask : (D, N) bool array | None
        Optional per-(date, security) mask of valid security-history intervals
        (e.g. eligible SHRCD and non-quarantined provenance). If provided, any
        label whose active holding sessions ``[t .. settle_or_exit]`` cross an
        invalid security-history date is masked to ``NaN`` and flagged in
        ``boundary_invalid_flags``.
    horizons : sequence of int
        Target holding horizons in trading sessions (default ``(1, 5)`` for
        Stage 1 ``raw_t1``/``risk_t1`` and ``risk_t5``).
    """
    import pandas as pd

    dt_idx = pd.DatetimeIndex(full_dates)
    dl_m = np.asarray(delist_mask, dtype=bool)
    D_, N_ = dl_m.shape
    h_tuple = tuple(int(h) for h in horizons)

    panels = compute_execution_panels_from_arrays(
        full_dates=dt_idx,
        security_ids=np.asarray(security_ids, dtype=np.int64),
        open_mat=open_mat,
        close_mat=close_mat,
        ret_mat=ret_mat,
        ret_total_mat=ret_total_mat,
        dlret_mat=dlret_mat,
        delist_mask=dl_m,
        target_dates=None,
        horizons=h_tuple,
    )

    sec_ok = (
        np.ones((D_, N_), dtype=bool)
        if valid_security_mask is None
        else np.asarray(valid_security_mask, dtype=bool)
    )
    if sec_ok.shape != (D_, N_):
        raise ValueError(
            f"valid_security_mask shape {sec_ok.shape} != expected {(D_, N_)}"
        )

    raw_by_h: dict[int, np.ndarray] = {}
    term_flags: dict[int, np.ndarray] = {}
    boundary_flags: dict[int, np.ndarray] = {}
    realized_sessions: dict[int, np.ndarray] = {}

    for h in h_tuple:
        r_h = panels.ret_next_open_h[h].copy()
        tf_h = panels.delist_terminal_flags_h["next_open"][h].copy()
        bnd_bad = np.zeros((D_, N_), dtype=bool)
        sess = np.zeros((D_, N_), dtype=np.int8)

        # Track whether every active session before terminal delisting (plus exit open
        # on t+h for non-delisted securities) lies within valid security_history.
        settled = dl_m.copy()
        invalid_entry = ~sec_ok
        bnd_bad |= invalid_entry
        active_sess = np.where(np.isfinite(r_h), 1, 0).astype(np.int8)

        for k in range(1, h + 1):
            next_ok = np.zeros((D_, N_), dtype=bool)
            next_dl = np.zeros((D_, N_), dtype=bool)
            if k < D_:
                next_ok[: D_ - k] = sec_ok[k:]
                next_dl[: D_ - k] = dl_m[k:]
            still_open = ~settled
            # On k == h, non-delisted stock exits at Open[t+h], so day t+h must be valid.
            crosses_bad = still_open & (~next_ok)
            bnd_bad |= crosses_bad
            if k < h:
                active_sess = np.where(
                    still_open & np.isfinite(r_h), active_sess + 1, active_sess
                )
                settled = settled | next_dl

        # Mask labels that crossed invalid security-history boundaries
        mask_drop = np.isfinite(r_h) & bnd_bad
        r_h[mask_drop] = np.nan
        tf_h[mask_drop] = False
        sess[np.isfinite(r_h)] = active_sess[np.isfinite(r_h)]

        raw_by_h[h] = r_h.astype(np.float32)
        term_flags[h] = tf_h
        boundary_flags[h] = mask_drop
        realized_sessions[h] = sess

    return {
        "policy": OPEN_TO_OPEN_TARGET_POLICY,
        "raw_by_h": raw_by_h,
        "terminal_delist_flags": term_flags,
        "boundary_invalid_flags": boundary_flags,
        "realized_sessions": realized_sessions,
        "ret_intraday_1d": panels.ret_intraday_1d.astype(np.float32),
        "ret_overnight_1d": panels.ret_overnight_1d.astype(np.float32),
        "ret_delayed_1d": panels.ret_delayed_1d.astype(np.float32),
        "ret_moc_1d": panels.ret_moc_1d.astype(np.float32),
        "audit": {
            "n_dates": D_,
            "n_securities": N_,
            "valid_obs_by_h": {
                str(h): int(np.isfinite(arr).sum()) for h, arr in raw_by_h.items()
            },
            "terminal_delist_obs_by_h": {
                str(h): int(arr.sum()) for h, arr in term_flags.items()
            },
            "boundary_masked_obs_by_h": {
                str(h): int(arr.sum()) for h, arr in boundary_flags.items()
            },
        },
    }


def build_open_to_open_risk_targets(
    X: np.ndarray,
    raw_o2o_by_h: dict[int, np.ndarray],
    features: Sequence[str],
    vol_floor: float = 0.005,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Construct Stage 1 execution-aligned raw & vol-scaled Open-to-Open targets.

    Strictly uses lagged ``Close[t-1]`` volatility ``sigma_prev[t]`` to normalize
    ``Open[t] -> Open[t+1]`` (``risk_1d``) and ``Open[t] -> Open[t+5]``
    (``risk_5d``). Zero ``Open[t]`` or future information enters ``sigma_prev``.
    """
    _D, N_, _ = X.shape
    fi = {n: i for i, n in enumerate(features)}
    nan_row = np.full((1, N_), np.nan, dtype=np.float32)

    sigma_raw = np.fmax(X[:, :, fi["vol_20"]], X[:, :, fi["vol_60"]])
    sigma_prev = np.vstack([nan_row, sigma_raw[:-1]])
    sigma_prev = np.where(
        np.isnan(sigma_prev), np.nan, np.maximum(sigma_prev, vol_floor)
    ).astype(np.float32)
    beta_prev = np.vstack([nan_row, X[:-1, :, fi["beta_60"]]]).astype(np.float32)
    mom60_prev = np.vstack([nan_row, X[:-1, :, fi["mom_60"]]]).astype(np.float32)

    y_raw_1d = np.asarray(raw_o2o_by_h[1], dtype=np.float32)
    y_raw_5d = np.asarray(raw_o2o_by_h[5], dtype=np.float32)

    y_risk_1d = np.where(
        np.isfinite(y_raw_1d) & np.isfinite(sigma_prev), y_raw_1d / sigma_prev, np.nan
    ).astype(np.float32)
    y_risk_5d = np.where(
        np.isfinite(y_raw_5d) & np.isfinite(sigma_prev),
        y_raw_5d / (sigma_prev * math.sqrt(5.0)),
        np.nan,
    ).astype(np.float32)

    targets = {
        "raw_1d": y_raw_1d,
        "risk_1d": y_risk_1d,
        "raw_5d": y_raw_5d,
        "risk_5d": y_risk_5d,
    }
    return targets, sigma_prev, beta_prev, mom60_prev


def build_targets_and_lagged_risk(
    X: np.ndarray,
    Y: np.ndarray,
    features: Sequence[str],
    vol_floor: float = 0.005,
    delist_mask: np.ndarray | None = None,
    horizons: Sequence[int] = (1, 5, 10),
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Construct raw/risk-adjusted multi-day targets using strictly lagged (t-1) volatility."""
    D_, N_, _ = X.shape
    fi = {n: i for i, n in enumerate(features)}
    nan_row = np.full((1, N_), np.nan, dtype=np.float32)

    sigma_raw = np.fmax(X[:, :, fi["vol_20"]], X[:, :, fi["vol_60"]])
    sigma_prev = np.vstack([nan_row, sigma_raw[:-1]])
    sigma_prev = np.where(
        np.isnan(sigma_prev), np.nan, np.maximum(sigma_prev, vol_floor)
    ).astype(np.float32)
    beta_prev = np.vstack([nan_row, X[:-1, :, fi["beta_60"]]]).astype(np.float32)
    mom60_prev = np.vstack([nan_row, X[:-1, :, fi["mom_60"]]]).astype(np.float32)

    if delist_mask is not None:
        fwd_map, _, _ = build_delisting_safe_forward_returns(
            Y, delist_mask=delist_mask, horizons=horizons
        )
        y_raw_1d = fwd_map[1]
        y_raw_5d = fwd_map.get(5, np.full((D_, N_), np.nan, dtype=np.float32))
        y_raw_10d = fwd_map.get(10, np.full((D_, N_), np.nan, dtype=np.float32))
    else:
        y_raw_1d = Y.astype(np.float32, copy=False)
        one_p = 1.0 + Y.astype(np.float64)
        y_raw_5d = np.full((D_, N_), np.nan, dtype=np.float32)
        if D_ > 5:
            y_raw_5d[:-4] = (
                one_p[:-4] * one_p[1:-3] * one_p[2:-2] * one_p[3:-1] * one_p[4:] - 1.0
            ).astype(np.float32)
        y_raw_10d = np.full((D_, N_), np.nan, dtype=np.float32)
        if D_ > 10:
            prod10 = one_p[:-9].copy()
            for k in range(1, 10):
                prod10 = prod10 * one_p[k : D_ - 9 + k]
            y_raw_10d[:-9] = (prod10 - 1.0).astype(np.float32)

    y_risk_1d = np.where(
        np.isfinite(y_raw_1d) & np.isfinite(sigma_prev), y_raw_1d / sigma_prev, np.nan
    ).astype(np.float32)
    y_risk_5d = np.where(
        np.isfinite(y_raw_5d) & np.isfinite(sigma_prev),
        y_raw_5d / (sigma_prev * math.sqrt(5.0)),
        np.nan,
    ).astype(np.float32)
    y_risk_10d = np.where(
        np.isfinite(y_raw_10d) & np.isfinite(sigma_prev),
        y_raw_10d / (sigma_prev * math.sqrt(10.0)),
        np.nan,
    ).astype(np.float32)

    targets = {
        "raw_1d": y_raw_1d,
        "risk_1d": y_risk_1d,
        "raw_5d": y_raw_5d,
        "risk_5d": y_risk_5d,
        "raw_10d": y_raw_10d,
        "risk_10d": y_risk_10d,
    }
    return targets, sigma_prev, beta_prev, mom60_prev


def prepare_stage1_phase0_dataset(
    cache: dict[str, Any],
    data_cfg: DataConfig | None = None,
    storage_device: torch.device | str = "cpu",
    min_cs_valid: int = 20,
) -> PreparedAlphaDataset:
    """Assemble Stage 1 Phase 0 Open-to-Open dataset staged on host CPU memory by default.

    Key Phase 0 invariants enforced here:
    - Requires Open-to-Open targets (``Y_o2o_1d`` and ``Y_o2o_5d``) in ``cache``;
      fails loudly rather than silently substituting close-to-close labels.
    - Uses ``cs_normalize_with_validity`` so empty/under-populated cross-sections
      are flagged in ``bad_cs`` rather than silently filled with constant ``0.0``.
    - Stages full tensors on ``storage_device`` (default ``"cpu"``) so Colab GPU
      memory is consumed only by active mini-batches.
    """
    for req_key in ("Y_o2o_1d", "Y_o2o_5d", "X_dense", "slots", "FEATURES"):
        if req_key not in cache:
            raise KeyError(
                f"Stage 1 Phase 0 cache missing required key {req_key!r}. "
                "Do not fall back to legacy close-to-close caches."
            )
    data_cfg = data_cfg or DataConfig()
    dev = torch.device(storage_device)
    X = cache["X_dense"]
    slots = cache["slots"]
    features = cache["FEATURES"]
    D_, N_, NF_ = X.shape

    mem = np.zeros((D_, N_), dtype=bool)
    rr = np.repeat(np.arange(D_), slots.shape[1])
    cc = slots.reshape(-1)
    ok = cc >= 0
    mem[rr[ok], cc[ok]] = True

    targets_np, sigma_prev, beta_prev, mom60_prev = build_open_to_open_risk_targets(
        X=X,
        raw_o2o_by_h={1: cache["Y_o2o_1d"], 5: cache["Y_o2o_5d"]},
        features=features,
        vol_floor=data_cfg.vol_floor,
    )
    M = build_market_features(X, mem, features, mkt_windows=data_cfg.mkt_windows)
    Xn_f32, valid_cs_mask = cs_normalize_with_validity(
        X,
        mem,
        mode=data_cfg.feature_norm,
        feature_clip=data_cfg.feature_clip,
        min_cs_valid=min_cs_valid,
        invalid_fill=float("nan"),
    )

    # Mark any date where cross-sectional normalization had < min_cs_valid members as bad_day
    # so iter_batches can never sample an invalid burn-in cross-section.
    bad_day = np.isnan(X).any(axis=2) | (~valid_cs_mask.all(axis=1))[:, None]
    bad_cs = np.vstack(
        [np.zeros((1, N_), dtype=np.int32), np.cumsum(bad_day.astype(np.int32), axis=0)]
    )
    Xn_clean = torch.nan_to_num(Xn_f32, nan=0.0).half()

    return PreparedAlphaDataset(
        calendar=cache["calendar"],
        active_ids=cache["active_ids"],
        features=features,
        slots=slots,
        decision_indices=cache["decision_indices"],
        D=D_,
        N=N_,
        n_feat=NF_,
        m_dim=M.shape[1],
        Xn_g=Xn_clean.to(dev),
        Y_map={k: torch.from_numpy(v).to(dev) for k, v in targets_np.items()},
        sigma_prev=sigma_prev,
        beta_prev=beta_prev,
        mom60_prev=mom60_prev,
        slots_g=torch.from_numpy(slots).long().to(dev),
        bad_cs_g=torch.from_numpy(bad_cs).to(dev),
        M_g=torch.from_numpy(M).to(dev),
        look_off=torch.arange(-data_cfg.lookback, 0, device=dev),
        target_convention="open_to_open",
        schema_manifests=cache.get("schema_manifests"),
    )


def prepare_alpha_dataset(
    cache: dict[str, Any],
    data_cfg: DataConfig | None = None,
    device: torch.device | None = None,
) -> PreparedAlphaDataset:
    """Assemble normalized cross-sectional features, macro context, targets, and indexers."""
    data_cfg = data_cfg or DataConfig()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, Y, slots, features = (
        cache["X_dense"],
        cache["Y_dense"],
        cache["slots"],
        cache["FEATURES"],
    )
    D_, N_, NF_ = X.shape

    mem = np.zeros((D_, N_), dtype=bool)
    rr = np.repeat(np.arange(D_), slots.shape[1])
    cc = slots.reshape(-1)
    ok = cc >= 0
    mem[rr[ok], cc[ok]] = True

    targets_np, sigma_prev, beta_prev, mom60_prev = build_targets_and_lagged_risk(
        X,
        Y,
        features,
        vol_floor=data_cfg.vol_floor,
        delist_mask=cache.get("delist_mask"),
    )
    M = build_market_features(X, mem, features, mkt_windows=data_cfg.mkt_windows)
    Xn = cs_normalize(
        X, mem, mode=data_cfg.feature_norm, feature_clip=data_cfg.feature_clip
    )

    return PreparedAlphaDataset(
        calendar=cache["calendar"],
        active_ids=cache["active_ids"],
        features=features,
        slots=slots,
        decision_indices=cache["decision_indices"],
        D=D_,
        N=N_,
        n_feat=NF_,
        m_dim=M.shape[1],
        Xn_g=Xn.to(dev),
        Y_map={k: torch.from_numpy(v).to(dev) for k, v in targets_np.items()},
        sigma_prev=sigma_prev,
        beta_prev=beta_prev,
        mom60_prev=mom60_prev,
        slots_g=torch.from_numpy(slots).long().to(dev),
        bad_cs_g=torch.from_numpy(cache["bad_cs"]).to(dev),
        M_g=torch.from_numpy(M).to(dev),
        look_off=torch.arange(-data_cfg.lookback, 0, device=dev),
    )
