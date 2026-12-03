"""Cross-sectional normalization for dense feature tensors."""

from __future__ import annotations

import math

import numpy as np
import torch


@torch.no_grad()
def cs_normalize_with_validity(
    X: np.ndarray,
    mem: np.ndarray,
    mode: str = "rankgauss",
    feature_clip: float = 3.0,
    chunk: int = 128,
    min_cs_valid: int = 20,
    invalid_fill: float = float("nan"),
) -> tuple[torch.Tensor, np.ndarray]:
    """Normalize each (date, feature) cross-section across active universe members.

    Phase 0 Gate 2 burn-in / empty-universe repair:
    - Evaluates valid cross-sectional population strictly **per (date, feature)**
      (never chunk-wide ``valid.any()``).
    - Cross-sections with fewer than ``min_cs_valid`` active finite members are
      marked invalid in ``valid_cs_mask`` (``shape (D, NF)``) and filled with
      ``invalid_fill`` (default ``NaN``) instead of artificial constant ``0.0``
      RankGauss values.
    """
    D_, N_, NF_ = X.shape
    out_dtype = torch.float32 if math.isnan(invalid_fill) else torch.float16
    out = torch.empty((D_, N_, NF_), dtype=out_dtype)
    valid_cs_mask = np.zeros((D_, NF_), dtype=bool)

    for s in range(0, D_, chunk):
        e = min(D_, s + chunk)
        x = torch.from_numpy(X[s:e]).float()
        m = torch.from_numpy(mem[s:e]).unsqueeze(-1).expand_as(x)
        valid = torch.isfinite(x) & m
        cnt_df = valid.sum(dim=1)  # (chunk_len, NF)
        cs_ok = cnt_df >= min_cs_valid
        valid_cs_mask[s:e] = cs_ok.cpu().numpy()

        if mode == "rankgauss":
            xt = x.permute(0, 2, 1)  # (chunk, NF, N)
            ut = valid.permute(0, 2, 1)
            big = torch.tensor(1e30, dtype=torch.float32)
            v_hi = torch.where(ut, xt, big)
            v_lo = torch.where(ut, xt, -big)
            idx_hi = v_hi.argsort(dim=-1, descending=False)
            cnt_valid = ut.float().sum(dim=-1, keepdim=True)
            n_ref = cnt_valid.clamp(min=1.0)
            pos = torch.arange(N_, dtype=torch.float32).view(1, 1, N_).expand_as(xt)
            hi_c = torch.empty_like(xt).scatter_(-1, idx_hi, pos)
            idx_lo = v_lo.argsort(dim=-1, descending=True)
            pos_desc = cnt_valid - 1.0 - pos
            lo_c = torch.empty_like(xt).scatter_(-1, idx_lo, pos_desc)
            u = 0.5 * (lo_c + hi_c) / n_ref
            lo_b = 0.5 / n_ref
            u = torch.minimum(torch.maximum(u, lo_b), 1.0 - lo_b)
            z = (math.sqrt(2.0) * torch.erfinv(2.0 * u - 1.0)).permute(0, 2, 1)
        else:
            xm = x.masked_fill(~valid, float("nan"))
            med = torch.nanmedian(xm, dim=1, keepdim=True).values
            mad = torch.nanmedian((xm - med).abs(), dim=1, keepdim=True).values * 1.4826
            z = ((x - med) / mad.clamp(min=1e-8)).clamp(-feature_clip, feature_clip)

        cs_ok_3d = cs_ok.unsqueeze(1).expand_as(x)
        # Valid entries on valid cross-sections keep z; non-members on valid cross-sections
        # get 0.0; any date/feature with insufficient reference population gets invalid_fill.
        z_clean = torch.where(valid & cs_ok_3d, z, torch.zeros_like(z))
        if not cs_ok.all():
            fill_t = torch.full_like(z_clean, invalid_fill)
            z_clean = torch.where(cs_ok_3d, z_clean, fill_t)
        out[s:e] = z_clean.to(out_dtype).cpu()

    return out, valid_cs_mask


@torch.no_grad()
def cs_normalize(
    X: np.ndarray,
    mem: np.ndarray,
    mode: str = "rankgauss",
    feature_clip: float = 3.0,
    chunk: int = 128,
    min_cs_valid: int = 20,
    mark_invalid_nan: bool = False,
) -> torch.Tensor:
    """Normalize each (date, feature) cross-section across active universe members.

    When ``mark_invalid_nan=True``, empty or under-populated cross-sections
    (``< min_cs_valid`` active finite members) are returned as ``NaN`` rather
    than constant ``0.0`` RankGauss values.
    """
    invalid_fill = float("nan") if mark_invalid_nan else 0.0
    out, _ = cs_normalize_with_validity(
        X=X,
        mem=mem,
        mode=mode,
        feature_clip=feature_clip,
        chunk=chunk,
        min_cs_valid=min_cs_valid,
        invalid_fill=invalid_fill,
    )
    return out.half() if not mark_invalid_nan else out
