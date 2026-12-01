"""v27's 34 daily stock features: a port of `compute_34_stock_features` (v27 features/stock_features.py:117-249).

Bit-exact with v27 on CPU, so formulas, eps values, clamps and op order are copied as they are, quirks
included (notes-p1-v27-data-stage.md §4.1, §7). The 1-day target Y that v27 computes in the same function
lives in `targets.py`.

Parity rules that look odd but are load-bearing:
- Every rolling term runs on the full price panel (550 calendar days of warmup); the f64 cumsums start at
  panel row 0, so a different first row changes low bits (B9).
- `r_mkt` is `torch.nanmean` over the columns passed in, i.e. every universe id including future members
  and non-members (B2). Its per-row value also depends on the panel's row count, so the panel must be
  v27's exactly. `np.nanmean` rounds differently.
- `idio_vol_20` uses the beta of the residual's own row; `corr_pv_20` correlates the price level (B14).
"""
from __future__ import annotations

import math

import torch
from torch import Tensor

from qam.common.types import Prices, RawFeatures
from qam.data_processing.feature_sets.base import FeatureSet
from qam.data_processing.transforms import (
    log_return,
    rolling_beta,
    rolling_corr,
    rolling_extrema,
    rolling_skew,
    rolling_stats,
)

# parity: v27's clamps and eps values (stock_features.py:131-207).
_LOG_RET_CLAMP = (-0.2231, 0.1823)
_GAP_CLAMP = 0.5
_PRICE_EPS = 1e-8
_RSI_EPS = 1e-12
_VOLUME_EPS = 1e-9
_DV_FLOOR = 1.0
_DV_SCALE = 1e6
_LO_FLOOR = 1e-6


def market_return(log_ret: Tensor) -> Tensor:
    """Equal-weight market log return per row: torch.nanmean over every column given, [D] f32."""
    return torch.nanmean(log_ret, dim=1)


def _nan_rows(n: int, n_cols: int) -> Tensor:
    return torch.full((n, n_cols), float("nan"), dtype=torch.float32)


def _momentum(adj: Tensor, n: int) -> Tensor:
    """adj[t] / adj[t-n] - 1 over panel rows; the first n rows are NaN."""
    return torch.cat([_nan_rows(n, adj.shape[1]), adj[n:] / adj[:-n] - 1.0], dim=0)


def _skip_momentum(adj: Tensor, long: int, skip: int) -> Tensor:
    """adj[t-skip] / adj[t-long] - 1; the first `long` rows are NaN."""
    return torch.cat([_nan_rows(long, adj.shape[1]), adj[long - skip : -skip] / adj[:-long] - 1.0], dim=0)


class V27F34(FeatureSet):
    name = "v27_f34"
    WARMUP_CALENDAR_DAYS = 550  # parity: v27 hard-codes INTERVAL 550 DAY
    MIN_PANEL_ROWS = 252  # parity: mom_252_20 reads adj[t - 252], the longest look-back (_skip_momentum)
    NAMES = (
        "log_ret",
        "mom_5",
        "mom_10",
        "mom_20",
        "mom_60",
        "vol_5",
        "vol_20",
        "vol_60",
        "dist_sma_5",
        "dist_sma_10",
        "dist_sma_20",
        "dist_sma_60",
        "dist_high_20",
        "dist_low_20",
        "hl_range",
        "close_open",
        "gap",
        "rsi_14",
        "vol_ratio_20",
        "log_dollar_volume_20",
        "amihud_20",
        "corr_pv_20",
        "clv",
        "cmf_20",
        "mom_120_20",
        "mom_252_20",
        "sharpe_60",
        "vol_ratio_5_60",
        "beta_60",
        "idio_vol_20",
        "max_ret_20",
        "skew_20",
        "parkinson_vol_20",
        "overnight_vs_intraday_20",
    )

    def build(self, prices: Prices) -> RawFeatures:
        return self._build(prices)

    @torch.no_grad()
    def _build(self, prices: Prices, r_mkt: Tensor | None = None) -> RawFeatures:
        """The 34 features of `prices`; `r_mkt` [D] f32 replaces v27's market_return over the columns of `prices`.

        Only beta_60 and idio_vol_20 read `r_mkt`. v27_f34_pit passes its point-in-time series here.
        """
        f = {k: torch.from_numpy(v) for k, v in prices.fields.items()}
        op, hi, lo, cl, vo = f["open"], f["high"], f["low"], f["close"], f["volume"]
        adj, rt = f["adj_close"], f["ret_total"]
        n_cols = adj.shape[1]

        lr = log_return(rt)
        log_ret = lr.clamp(*_LOG_RET_CLAMP)
        sma_means, _, adj_cnt = rolling_stats(adj, (5, 10, 20, 60))
        ret_means, vol_stds, ret_cnt = rolling_stats(lr, (5, 20, 60))
        rmax_20, rmin_20 = rolling_extrema(adj, adj_cnt, 20)

        prev_cl = torch.cat([_nan_rows(1, n_cols), cl[:-1]], dim=0)
        close_open = cl / (op + _PRICE_EPS) - 1.0
        gap = (op / (prev_cl + _PRICE_EPS) - 1.0).clamp(-_GAP_CLAMP, _GAP_CLAMP)

        diff = torch.cat([_nan_rows(1, n_cols), adj[1:] - adj[:-1]], dim=0)
        up_m, _, _ = rolling_stats(diff.clamp(min=0.0), (14,))
        dn_m, _, _ = rolling_stats((-diff).clamp(min=0.0), (14,))

        vo_means, _, _ = rolling_stats(vo, (20,))
        dv_raw = cl * vo
        dv_means, _, _ = rolling_stats(dv_raw, (20,))
        dv_safe = torch.where(torch.isfinite(dv_raw), dv_raw.clamp(min=_DV_FLOOR), float("nan"))
        amihud_m, _, _ = rolling_stats(lr.abs() / (dv_safe / _DV_SCALE), (20,))
        log_vol = torch.where(torch.isfinite(vo), torch.log1p(vo.clamp(min=0.0)), float("nan"))
        clv = ((cl - lo) - (hi - cl)) / (hi - lo + _PRICE_EPS)
        clv_vo_m, _, _ = rolling_stats(clv * vo, (20,))

        # v27 expands r_mkt over the columns before the rolling beta; expand() is a view, so the values match.
        mkt = (market_return(lr) if r_mkt is None else r_mkt).unsqueeze(1).expand_as(lr)
        beta_60 = rolling_beta(lr, mkt, 60)
        _, idio_stds, _ = rolling_stats(lr - beta_60 * mkt, (20,))

        max_ret_20, _ = rolling_extrema(lr, ret_cnt, 20)
        hl_log_sq = torch.where(
            torch.isfinite(hi) & torch.isfinite(lo) & (lo > 0),
            torch.log((hi / lo.clamp(min=_LO_FLOOR)).clamp(min=1.0)).pow(2),
            float("nan"),
        )
        pk_m, _, _ = rolling_stats(hl_log_sq, (20,))
        gap_m, _, _ = rolling_stats(gap, (20,))
        co_m, _, _ = rolling_stats(close_open, (20,))

        feats = {
            "log_ret": log_ret,
            "mom_5": _momentum(adj, 5),
            "mom_10": _momentum(adj, 10),
            "mom_20": _momentum(adj, 20),
            "mom_60": _momentum(adj, 60),
            "vol_5": vol_stds[5],
            "vol_20": vol_stds[20],
            "vol_60": vol_stds[60],
            "dist_sma_5": adj / sma_means[5] - 1.0,
            "dist_sma_10": adj / sma_means[10] - 1.0,
            "dist_sma_20": adj / sma_means[20] - 1.0,
            "dist_sma_60": adj / sma_means[60] - 1.0,
            "dist_high_20": adj / rmax_20 - 1.0,
            "dist_low_20": adj / rmin_20 - 1.0,
            "hl_range": (hi - lo) / (cl + _PRICE_EPS),
            "close_open": close_open,
            "gap": gap,
            "rsi_14": 100.0 * up_m[14] / (up_m[14] + dn_m[14] + _RSI_EPS),
            "vol_ratio_20": vo / (vo_means[20] + _VOLUME_EPS),
            "log_dollar_volume_20": torch.log1p(dv_means[20].clamp(min=0.0)),
            "amihud_20": torch.log1p(amihud_m[20].clamp(min=0.0)),
            "corr_pv_20": rolling_corr(adj, log_vol, 20),
            "clv": clv,
            "cmf_20": (clv_vo_m[20] / (vo_means[20] + _PRICE_EPS)).clamp(-1.0, 1.0),
            "mom_120_20": _skip_momentum(adj, 120, 20),
            "mom_252_20": _skip_momentum(adj, 252, 20),
            "sharpe_60": ret_means[60] / (vol_stds[60] + _PRICE_EPS),
            "vol_ratio_5_60": vol_stds[5] / (vol_stds[60] + _PRICE_EPS),
            "beta_60": beta_60,
            "idio_vol_20": idio_stds[20],
            "max_ret_20": max_ret_20,
            "skew_20": rolling_skew(log_ret, 20),
            "parkinson_vol_20": (pk_m[20] / (4.0 * math.log(2.0))).clamp(min=0.0).sqrt(),
            "overnight_vs_intraday_20": gap_m[20] - co_m[20],
        }
        x = torch.stack([feats[n] for n in self.NAMES], dim=-1)
        x = torch.where(torch.isinf(x), float("nan"), x)
        return RawFeatures(names=self.NAMES, values=x.numpy())
