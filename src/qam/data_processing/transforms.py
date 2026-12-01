"""Panel transforms: rolling window primitives over calendar rows, and the cross-sectional normalizers.

Verbatim ports of v27's `gpu_rolling_*` (features/stock_features.py:11-113). Inputs are [D, N] f32
tensors with rows on the panel calendar; outputs are [D, N] f32 with the first n-1 rows NaN.

Parity rules that look odd but are load-bearing:
- Sums come from f64 cumsums that start at panel row 0, so a window's rounding depends on where the
  panel starts; callers must pass exactly v27's panel (notes §2.2).
- A window is valid only when all n of its calendar rows are finite (a missing row is NaN, not skipped).
- Moments use the closed forms below (sum of squares minus squared sum), with v27's eps and clamps.
  A numerically nicer formula (Welford, two-pass) changes the low bits and breaks parity.

`rankgauss` and `robust` port v27's cs_normalize (features/normalizer.py:12-53, notes §5); see
`_rankgauss_chunk` for why the sort must see v27's exact row. `rankgauss_mid` ports the "v27 fixed" notebook's
cs_normalize in rankgauss mode (oracles/nb_v27_fixed_298035e, NB:592-619).
`bad_row_counts` is v27's `bad_cs` (warehouse_loader.py:156-159), the per-id count of rows with a NaN feature.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as TF
from torch import Tensor

# parity: v27's eps and clamps (stock_features.py:89-91, 111).
_CORR_EPS = 1e-12
_BETA_EPS = 1e-12
_BETA_CLAMP = 5.0
_SKEW_EPS = 1e-12
_SKEW_CLAMP = 10.0
_POOL_FILL = -1e30  # parity: NaN fill for max_pool1d; NaN-window results are masked out anyway
_RET_FLOOR = -0.9999  # parity: v27's floor before log1p (stock_features.py:131)


def log_return(ret_total: Tensor) -> Tensor:
    """log(1 + r) with r floored at -0.9999 (v27's `log_ret_raw`), [D, N] f32.

    Shared by the feature set and the targets (sigma), so the targets table does not depend on a feature-set file.
    """
    return torch.log1p(ret_total.clamp(min=_RET_FLOOR))


def _nan_pad(n: int, n_cols: int, device: torch.device) -> Tensor:
    return torch.full((n - 1, n_cols), float("nan"), dtype=torch.float32, device=device)


def _cumsum0(v: Tensor) -> Tensor:
    """Cumsum along rows with a leading zero row, so window sums are cs[n:] - cs[:-n]."""
    z0 = torch.zeros((1, v.shape[1]), dtype=v.dtype, device=v.device)
    return torch.cat([z0, v.cumsum(dim=0)], dim=0)


def _count0(valid: Tensor) -> Tensor:
    """Int32 running count of valid cells with a leading zero row: [D+1, N]."""
    return _cumsum0(valid.to(torch.int32))


def rolling_stats(
    x: Tensor, windows: Sequence[int]
) -> tuple[dict[int, Tensor], dict[int, Tensor], Tensor]:
    """Rolling mean and sample std (ddof=1) for each window n, and the finite-count cumsum.

    Returns ({n: mean}, {n: std}, cnt) where cnt is the int32 [D+1, N] running count of finite cells,
    reused by `rolling_extrema`. Windows with any non-finite cell are NaN.
    """
    n_cols = x.shape[1]
    valid = torch.isfinite(x)
    # where() runs in f32 before the f64 cast, as in v27.
    z = torch.where(valid, x, 0.0).to(torch.float64)
    cs1 = _cumsum0(z)
    cs2 = _cumsum0(z * z)
    cnt = _count0(valid)
    means, stds = {}, {}
    for n in windows:
        pad = _nan_pad(n, n_cols, x.device)
        s1 = cs1[n:] - cs1[:-n]
        s2 = cs2[n:] - cs2[:-n]
        ok = (cnt[n:] - cnt[:-n]) == n
        m = torch.where(ok, s1 / n, float("nan")).to(torch.float32)
        var = ((s2 - (s1 * s1) / n) / max(1, n - 1)).clamp(min=0.0)
        sd = torch.where(ok, var.sqrt(), float("nan")).to(torch.float32)
        means[n] = torch.cat([pad, m], dim=0)
        stds[n] = torch.cat([pad, sd], dim=0)
    return means, stds, cnt


def rolling_extrema(x: Tensor, cnt: Tensor, n: int) -> tuple[Tensor, Tensor]:
    """Rolling max and min over n rows; NaN unless all n cells are finite (per `cnt` from rolling_stats)."""
    n_cols = x.shape[1]
    pad = _nan_pad(n, n_cols, x.device)
    ok = (cnt[n:] - cnt[:-n]) == n
    x_t = x.T.unsqueeze(1)  # [N, 1, D] for max_pool1d
    rmax = TF.max_pool1d(torch.nan_to_num(x_t, nan=_POOL_FILL), kernel_size=n, stride=1).squeeze(1).T
    rmin = (-TF.max_pool1d(torch.nan_to_num(-x_t, nan=_POOL_FILL), kernel_size=n, stride=1)).squeeze(1).T
    return (
        torch.cat([pad, torch.where(ok, rmax, float("nan"))], dim=0),
        torch.cat([pad, torch.where(ok, rmin, float("nan"))], dim=0),
    )


def _rolling_xy_moments(x: Tensor, y: Tensor, n: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Shared part of v27's gpu_rolling_corr_or_beta: (ok, cov, var_x, var_y), population moments in f64.

    Cells are kept only where x and y are both finite; a window is ok when all n rows are.
    """
    valid = torch.isfinite(x) & torch.isfinite(y)
    xv = torch.where(valid, x, 0.0).to(torch.float64)
    yv = torch.where(valid, y, 0.0).to(torch.float64)
    cs_x = _cumsum0(xv)
    cs_y = _cumsum0(yv)
    cs_xx = _cumsum0(xv * xv)
    cs_yy = _cumsum0(yv * yv)
    cs_xy = _cumsum0(xv * yv)
    cnt = _count0(valid)
    ok = (cnt[n:] - cnt[:-n]) == n
    mx = (cs_x[n:] - cs_x[:-n]) / n
    my = (cs_y[n:] - cs_y[:-n]) / n
    cov = (cs_xy[n:] - cs_xy[:-n]) / n - mx * my
    vx = ((cs_xx[n:] - cs_xx[:-n]) / n - mx * mx).clamp(min=0.0)
    vy = ((cs_yy[n:] - cs_yy[:-n]) / n - my * my).clamp(min=0.0)
    return ok, cov, vx, vy


def _finish(ok: Tensor, val: Tensor, n: int, n_cols: int, device: torch.device) -> Tensor:
    pad = _nan_pad(n, n_cols, device)
    return torch.cat([pad, torch.where(ok, val, float("nan")).to(torch.float32)], dim=0)


def rolling_corr(x: Tensor, y: Tensor, n: int) -> Tensor:
    """Rolling Pearson correlation of x and y over n rows, clamped to [-1, 1]."""
    ok, cov, vx, vy = _rolling_xy_moments(x, y, n)
    val = (cov / (vx.sqrt() * vy.sqrt() + _CORR_EPS)).clamp(-1.0, 1.0)
    return _finish(ok, val, n, x.shape[1], x.device)


def rolling_beta(x: Tensor, y: Tensor, n: int) -> Tensor:
    """Rolling OLS slope of x on y over n rows (cov / var_y), clamped to [-5, 5]."""
    ok, cov, _, vy = _rolling_xy_moments(x, y, n)
    val = (cov / (vy + _BETA_EPS)).clamp(-_BETA_CLAMP, _BETA_CLAMP)
    return _finish(ok, val, n, x.shape[1], x.device)


def rolling_skew(x: Tensor, n: int) -> Tensor:
    """Rolling population skewness over n rows, m3 / var^1.5, clamped to [-10, 10]."""
    valid = torch.isfinite(x)
    z = torch.where(valid, x, 0.0).to(torch.float64)
    cs1 = _cumsum0(z)
    cs2 = _cumsum0(z * z)
    cs3 = _cumsum0(z * z * z)
    cnt = _count0(valid)
    ok = (cnt[n:] - cnt[:-n]) == n
    mu = (cs1[n:] - cs1[:-n]) / n
    e2 = (cs2[n:] - cs2[:-n]) / n
    e3 = (cs3[n:] - cs3[:-n]) / n
    var = (e2 - mu * mu).clamp(min=0.0)
    m3 = e3 - 3.0 * mu * e2 + 2.0 * (mu * mu * mu)
    sk = (m3 / (var.pow(1.5) + _SKEW_EPS)).clamp(-_SKEW_CLAMP, _SKEW_CLAMP)
    return _finish(ok, sk, n, x.shape[1], x.device)


# ---- Cross-sectional normalizers: verbatim ports of v27's cs_normalize (features/normalizer.py:12-53) ----

CHUNK = 128  # parity: v27's date chunk (the output does not depend on it, but the code path is v27's)
FEATURE_CLIP = 3.0  # parity: v27's feature_clip; robust only
_SENTINEL = 1e30  # parity: invalid cells sort last (ascending) / first (descending) in RankGauss
_MAD_SCALE = 1.4826  # parity
_MAD_FLOOR = 1e-8  # parity
_MID_MIN_REF = 2.0  # parity: the notebook's n_ref floor in rankgauss_mid (NB:604); the source of D2


@torch.no_grad()
def _cs_normalize(x: np.ndarray, membership: np.ndarray, mode: str) -> np.ndarray:
    """v27's cs_normalize on CPU: each (date, feature) cross-section over the members with finite values.

    Cells that are not valid (non-member or non-finite) come out 0. Output is float16.
    """
    n_dates, n_ids, n_feat = x.shape
    out = torch.empty((n_dates, n_ids, n_feat), dtype=torch.float16)
    for s in range(0, n_dates, CHUNK):
        e = min(n_dates, s + CHUNK)
        xc = torch.from_numpy(x[s:e]).float()
        m = torch.from_numpy(membership[s:e]).unsqueeze(-1).expand_as(xc)
        valid = torch.isfinite(xc) & m
        # v27's fallback for a chunk with no member; a no-op on the output, since z is zeroed where not valid.
        use = valid if valid.any() else torch.isfinite(xc)
        if mode == "rankgauss":
            z = _rankgauss_chunk(xc, use, n_ids)
        else:
            z = _robust_chunk(xc, use)
        z = torch.where(valid, z, torch.zeros_like(z))
        out[s:e] = z.half()
    return out.numpy()


def _rankgauss_chunk(x: Tensor, use: Tensor, n_ids: int) -> Tensor:
    """Gaussian of the asymmetric rank u = 0.5*(lo_c + hi_c)/n, clamped to [0.5/n, 1 - 0.5/n].

    The sort runs over the whole [N] row in the [chunk, F, N] permuted layout, with +-1e30 for the
    cells not in `use`, by torch's unstable CPU argsort: tied values get v27's tie order only when the
    row, its sentinels and its layout are exactly v27's (notes §5). Do not sort members only.
    """
    xt = x.permute(0, 2, 1)
    ut = use.permute(0, 2, 1)
    big = torch.tensor(_SENTINEL, dtype=torch.float32)
    v_hi = torch.where(ut, xt, big)
    v_lo = torch.where(ut, xt, -big)
    idx_hi = v_hi.argsort(dim=-1, descending=False)
    cnt_valid = ut.float().sum(dim=-1, keepdim=True)
    n_ref = cnt_valid.clamp(min=1.0)
    pos = torch.arange(n_ids, dtype=torch.float32).view(1, 1, n_ids).expand_as(xt)
    hi_c = torch.empty_like(xt).scatter_(-1, idx_hi, pos)
    idx_lo = v_lo.argsort(dim=-1, descending=True)
    pos_desc = cnt_valid - 1.0 - pos
    lo_c = torch.empty_like(xt).scatter_(-1, idx_lo, pos_desc)
    u = 0.5 * (lo_c + hi_c) / n_ref
    lo_b = 0.5 / n_ref
    u = torch.minimum(torch.maximum(u, lo_b), 1.0 - lo_b)
    return (math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)).permute(0, 2, 1)


def _robust_chunk(x: Tensor, use: Tensor) -> Tensor:
    """(x - median) / (1.4826 * MAD), clipped to +-3; torch.nanmedian takes the lower median for an even count."""
    xm = x.masked_fill(~use, float("nan"))
    med = torch.nanmedian(xm, dim=1, keepdim=True).values
    mad = torch.nanmedian((xm - med).abs(), dim=1, keepdim=True).values * _MAD_SCALE
    return ((x - med) / mad.clamp(min=_MAD_FLOOR)).clamp(-FEATURE_CLIP, FEATURE_CLIP)


def rankgauss(x: np.ndarray, membership: np.ndarray) -> np.ndarray:
    """RankGauss over members, per (date, feature): x [D, N, F] f32, membership [D, N] bool -> [D, N, F] f16."""
    return _cs_normalize(x, membership, "rankgauss")


def robust(x: np.ndarray, membership: np.ndarray) -> np.ndarray:
    """Median/MAD z-score over members, clipped to +-3: x [D, N, F] f32, membership [D, N] bool -> [D, N, F] f16."""
    return _cs_normalize(x, membership, "robust")


@torch.no_grad()
def rankgauss_mid(x: np.ndarray, membership: np.ndarray) -> np.ndarray:
    """Midrank RankGauss of the "v27 fixed" notebook: x [D, N, F] f32, membership [D, N] bool -> [D, N, F] f16.

    A verbatim port of its cs_normalize in rankgauss mode (NB:592-619, notes-p5 §3.1-3.3). Against v27's rankgauss:
    - ranks come from searchsorted against the sorted member values (+inf fill), so tied values share one midrank
      whatever the sort order: the output is append-stable;
    - every non-NaN cell is ranked against the members, non-members included; z is zeroed only where x is NaN
      (+-inf cells are "valid", as in the notebook);
    - n_ref = max(count, 2) (D2): a row with no member, or one member, maps each finite cell at or below the members
      to sqrt(2) erfinv(-0.5) = -0.674, not 0. The rows from the cut to the first decision date have no member
      (notes-p5 §3.2), and they reach training.
    Chunks of 128 rows run from panel row 0; each row is independent, so the chunk origin does not matter.
    """
    n_dates, n_ids, n_feat = x.shape
    out = torch.empty((n_dates, n_ids, n_feat), dtype=torch.float16)
    for s in range(0, n_dates, CHUNK):
        e = min(n_dates, s + CHUNK)
        xc = torch.from_numpy(x[s:e])
        valid = ~torch.isnan(xc)
        m = torch.from_numpy(membership[s:e])
        use = valid & m[:, :, None]
        ref = torch.sort(xc.masked_fill(~use, float("inf")), dim=1).values.permute(0, 2, 1).contiguous()
        n_ref = use.sum(dim=1).float().clamp(min=_MID_MIN_REF)[:, :, None]
        vals = torch.nan_to_num(xc, nan=0.0).permute(0, 2, 1).contiguous()
        lo_c = torch.searchsorted(ref, vals, right=False).float()
        hi_c = torch.searchsorted(ref, vals, right=True).float()
        u = 0.5 * (lo_c + hi_c) / n_ref
        lo_b = 0.5 / n_ref
        u = torch.minimum(torch.maximum(u, lo_b), 1.0 - lo_b)
        z = (math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)).permute(0, 2, 1)
        z = torch.where(valid, z, torch.zeros_like(z))
        out[s:e] = z.half()
    return out.numpy()


NORMALIZERS: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "rankgauss": rankgauss,
    "robust": robust,
    "rankgauss_mid": rankgauss_mid,
}


def bad_row_counts(raw: np.ndarray) -> np.ndarray:
    """[0; cumsum over rows of (any feature NaN)] for raw [D, N, F] -> [D + 1, N] int64 (v27 WL:156-159).

    bad[t] counts the rows before t with a NaN feature, so bad[t] - bad[t - L] counts them in a window of L rows.
    Counted from panel row 0, not from v27's cut: the values differ by a constant, window differences do not.
    """
    bad_day = np.isnan(raw).any(axis=2).astype(np.int32)
    # v27's int32 cumsum widens to int64 (numpy's default accumulator); the vstack keeps int64.
    return np.vstack([np.zeros((1, bad_day.shape[1]), dtype=np.int32), np.cumsum(bad_day, axis=0)])
