"""Execution-realistic return panels and backtest engine (Next-Open canonical).

Implements strictly timestamp-aligned equity return streams and daily/multi-day
portfolio accounting under four explicit execution conventions:

1. ``next_open`` (Canonical benchmark):
   Signal finalized after ``Close[t-1]`` -> Order enters at ``Open[t]``.
   - Daily MTM interval: ``Open[t] -> Open[t+1]`` (exact CRSP corporate-action
     and delisting-settlement decomposition; ZERO pre-entry overnight return).
   - Multi-day ``h``-session holding interval: ``Open[t] -> Open[t+h]``.
2. ``next_open_to_close`` (Explicit alternative):
   Signal finalized after ``Close[t-1]`` -> Entry at ``Open[t]`` -> Exit at
   ``Close[t+h-1]`` (strictly distinct from ``Open[t] -> Open[t+h]``).
3. ``delayed_close`` (Mandatory execution-delay stress test):
   Signal finalized after ``Close[t-1]`` -> Entry at ``Close[t]`` ->
   Daily MTM ``Close[t] -> Close[t+1]``, multi-day ``Close[t] -> Close[t+h]``.
4. ``moc_theoretical`` (Theoretical upper bound ONLY; non-executable with
   close-dependent features): Entry ``Close[t-1]`` -> Daily MTM
   ``Close[t-1] -> Close[t]``, multi-day ``Close[t-1] -> Close[t+h-1]``.

Delisting settlement invariant
------------------------------
In CRSP / ``silver.v_prices``, on delisting date ``t``:
``1 + ret_total[t] = (1 + ret[t]) * (1 + dlret[t])``
where ``ret[t]`` covers ``Close[t-1] -> Close[t]`` (including ordinary cash
dividends going ex-dividend on ``t``) and ``dlret[t]`` is realized AFTER
``Close[t]`` at delisting settlement. Therefore:
- Overnight before ``Open[t]`` uses ``ret[t]`` (never ``ret_total[t]``):
  ``1 + r_on[t] = (1 + ret[t]) / (close[t] / open[t])``.
- Intraday through terminal settlement on delisting day ``t``:
  ``1 + r_id_settle[t] = (close[t] / open[t]) * (1 + dlret[t])``.
- On non-delisting days, ``dlret[t] = 0`` so ``(1 + r_on[t]) * (1 + r_id[t]) =
  1 + ret_total[t]`` identically.
- After delisting settlement, the security path terminates in cash (0%
  post-settlement return for remaining multi-day horizon sessions); post-
  delisting security returns are never fabricated and terminal delisting
  outcomes are never dropped as NaN.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

ExecutionConvention = Literal[
    "next_open",
    "next_open_to_close",
    "delayed_close",
    "moc_theoretical",
]

CONVENTION_SPECS: dict[str, dict[str, str]] = {
    "next_open": {
        "role": "canonical_daily_and_multiday_benchmark",
        "signal_cutoff": "Close[t-1]",
        "entry": "Open[t]",
        "daily_mtm_exit": "Open[t+1]",
        "multiday_exit_template": "Open[t+h]",
        "executable_with_close_features": "yes",
    },
    "next_open_to_close": {
        "role": "explicit_alternative_intraday_to_close",
        "signal_cutoff": "Close[t-1]",
        "entry": "Open[t]",
        "daily_mtm_exit": "Close[t]",
        "multiday_exit_template": "Close[t+h-1]",
        "executable_with_close_features": "yes",
    },
    "delayed_close": {
        "role": "mandatory_execution_delay_stress_test",
        "signal_cutoff": "Close[t-1]",
        "entry": "Close[t]",
        "daily_mtm_exit": "Close[t+1]",
        "multiday_exit_template": "Close[t+h]",
        "executable_with_close_features": "yes",
    },
    "moc_theoretical": {
        "role": "theoretical_upper_bound_only",
        "signal_cutoff": "Close[t-1]",
        "entry": "Close[t-1]",
        "daily_mtm_exit": "Close[t]",
        "multiday_exit_template": "Close[t+h-1]",
        "executable_with_close_features": "no_impossible_same_close_fill",
    },
}


@dataclass
class ExecutionReturnPanels:
    """Date-and-security-keyed return matrices across all execution conventions."""

    dates: pd.DatetimeIndex
    security_ids: np.ndarray
    ret_moc_1d: np.ndarray
    ret_intraday_1d: np.ndarray
    ret_overnight_1d: np.ndarray
    ret_next_open_1d: np.ndarray
    ret_delayed_1d: np.ndarray
    delist_mask: np.ndarray
    ret_next_open_h: dict[int, np.ndarray] = field(default_factory=dict)
    ret_open_to_close_h: dict[int, np.ndarray] = field(default_factory=dict)
    ret_delayed_h: dict[int, np.ndarray] = field(default_factory=dict)
    ret_moc_h: dict[int, np.ndarray] = field(default_factory=dict)
    delist_terminal_flags_h: dict[str, dict[int, np.ndarray]] = field(
        default_factory=dict
    )
    interval_bounds: dict[str, dict[str, Any]] = field(default_factory=dict)
    coverage_audit: dict[str, Any] = field(default_factory=dict)

    def daily_matrix(self, convention: ExecutionConvention) -> np.ndarray:
        """Return the daily (T, N) return matrix for the requested convention."""
        if convention == "next_open":
            return self.ret_next_open_1d
        if convention == "next_open_to_close":
            return self.ret_intraday_1d
        if convention == "delayed_close":
            return self.ret_delayed_1d
        if convention == "moc_theoretical":
            return self.ret_moc_1d
        raise ValueError(f"Unknown execution convention: {convention!r}")

    def multiday_matrix(
        self, convention: ExecutionConvention, horizon: int
    ) -> np.ndarray:
        """Return the h-session holding-period (T, N) matrix for a convention."""
        if convention == "next_open":
            return self.ret_next_open_h[horizon]
        if convention == "next_open_to_close":
            return self.ret_open_to_close_h[horizon]
        if convention == "delayed_close":
            return self.ret_delayed_h[horizon]
        if convention == "moc_theoretical":
            return self.ret_moc_h[horizon]
        raise ValueError(f"Unknown execution convention: {convention!r}")


def _compound_with_delist_settlement(
    first_step: np.ndarray,
    step_rets: np.ndarray,
    delist_mask: np.ndarray,
    horizon: int,
    step_offset: int,
    delist_on_first_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compound h-session forward returns terminating cleanly at delisting settlement.

    Parameters
    ----------
    first_step : (D, N) float64
        Return realized on the entry session (session k = 0).
    step_rets : (D, N) float64
        Subsequent daily return stream indexed at ``t + step_offset + k`` for
        ``k = 1 .. horizon - 1``.
    delist_mask : (D, N) bool
        True on a security's terminal delisting trading day.
    horizon : int
        Number of trading sessions ``h >= 1``.
    step_offset : int
        Day offset between decision row ``t`` and the calendar day where step
        ``k`` occurs (``0`` for MOC / Open-to-Close, ``0`` for Next-Open daily
        stream, ``1`` for Delayed Close).
    delist_on_first_mask : (D, N) bool | None
        Optional mask indicating terminal settlement already completed on
        session ``k = 0``.

    Returns
    -------
    out_ret : (D, N) float64
        Compounded return over ``horizon`` sessions; ``NaN`` if entry is not
        tradable or an ordinary (non-delisting) missing return interrupts the
        horizon.
    term_flag : (D, N) bool
        True iff the return terminated early in cash due to a recorded
        delisting settlement inside the ``h``-session window.
    """
    D, N = first_step.shape
    out = np.full((D, N), np.nan, dtype=np.float64)
    term_flag = np.zeros((D, N), dtype=bool)

    if horizon == 1:
        ok = np.isfinite(first_step)
        out[ok] = first_step[ok]
        if delist_on_first_mask is not None:
            term_flag = ok & delist_on_first_mask
        return out, term_flag

    gross = np.where(np.isfinite(first_step), 1.0 + first_step, np.nan)
    settled = (
        (np.isfinite(first_step) & delist_on_first_mask)
        if delist_on_first_mask is not None
        else np.zeros((D, N), dtype=bool)
    )
    broken = ~np.isfinite(first_step)

    for k in range(1, horizon):
        shift = k + step_offset
        r_k = np.full((D, N), np.nan, dtype=np.float64)
        dl_k = np.zeros((D, N), dtype=bool)
        if shift < D:
            r_k[: D - shift] = step_rets[shift:]
            dl_k[: D - shift] = delist_mask[shift:]
        active = (~settled) & (~broken)
        has_r = active & np.isfinite(r_k)
        miss_r = active & (~np.isfinite(r_k))
        gross = np.where(has_r, gross * (1.0 + r_k), gross)
        broken = broken | miss_r
        settled = settled | (has_r & dl_k)

    valid = (~broken) & np.isfinite(gross)
    out[valid] = gross[valid] - 1.0
    term_flag = valid & settled
    return out, term_flag


def compute_execution_panels_from_arrays(
    full_dates: pd.DatetimeIndex,
    security_ids: np.ndarray,
    open_mat: np.ndarray,
    close_mat: np.ndarray,
    ret_mat: np.ndarray,
    ret_total_mat: np.ndarray,
    dlret_mat: np.ndarray,
    delist_mask: np.ndarray,
    target_dates: pd.DatetimeIndex | None = None,
    horizons: tuple[int, ...] = (1, 5, 10),
) -> ExecutionReturnPanels:
    """Compute exact execution-convention return matrices from aligned raw arrays.

    ``full_dates`` should include trailing post-window dates (e.g., +15 trading
    days beyond ``target_dates[-1]`` if available in the warehouse) so multi-day
    forward horizons at the end of ``target_dates`` are computed accurately.
    """
    D, N = close_mat.shape
    op = open_mat.astype(np.float64, copy=False)
    cl = close_mat.astype(np.float64, copy=False)
    ret_reg = ret_mat.astype(np.float64, copy=False)
    ret_tot = ret_total_mat.astype(np.float64, copy=False)
    dlret = dlret_mat.astype(np.float64, copy=False)
    dl_mask = delist_mask.astype(bool, copy=False)

    valid_oc = np.isfinite(op) & np.isfinite(cl) & (op > 0.0) & (cl > 0.0)
    gross_id_raw = np.where(valid_oc, cl / op, np.nan)
    # Intraday Open[t] -> Close[t] (plus terminal dlret[t] if delisted on day t)
    dl_factor = np.where(dl_mask & np.isfinite(dlret), 1.0 + dlret, 1.0)
    gross_id_settle = np.where(valid_oc, gross_id_raw * dl_factor, np.nan)
    ret_intraday_1d = gross_id_settle - 1.0

    # Regular overnight Close[t-1] -> Open[t] using regular CRSP ret[t]
    # (excludes post-close dlret[t] so delisting settlement stays after Close[t]).
    base_ret_for_on = np.where(np.isfinite(ret_reg), ret_reg, ret_tot)
    valid_on = valid_oc & np.isfinite(base_ret_for_on) & (gross_id_raw > 1e-12)
    gross_on = np.where(valid_on, (1.0 + base_ret_for_on) / gross_id_raw, np.nan)
    ret_overnight_1d = gross_on - 1.0

    # Canonical Next-Open daily MTM: Open[t] -> Open[t+1]
    # - Continuing stock: (close[t] / open[t]) * (1 + r_on[t+1]) - 1
    # - Delisted on day t: (close[t] / open[t]) * (1 + dlret[t]) - 1
    ret_next_open_1d = np.full((D, N), np.nan, dtype=np.float64)
    if D > 1:
        cont_ok = (~dl_mask[:-1]) & valid_oc[:-1] & valid_on[1:]
        ret_next_open_1d[:-1] = np.where(
            cont_ok, gross_id_raw[:-1] * gross_on[1:] - 1.0, np.nan
        )
    # Terminal delisting on day t (applies to all t including D-1)
    dl_entry_ok = dl_mask & valid_oc
    ret_next_open_1d = np.where(dl_entry_ok, ret_intraday_1d, ret_next_open_1d)

    # Mandatory Delayed Close daily MTM: Close[t] -> Close[t+1]
    # Cannot enter at Close[t] if stock already delisted at end of day t.
    ret_delayed_1d = np.full((D, N), np.nan, dtype=np.float64)
    if D > 1:
        can_enter_close = (~dl_mask[:-1]) & np.isfinite(cl[:-1]) & (cl[:-1] > 0.0)
        ret_delayed_1d[:-1] = np.where(
            can_enter_close & np.isfinite(ret_tot[1:]), ret_tot[1:], np.nan
        )

    # Theoretical MOC daily: Close[t-1] -> Close[t]
    ret_moc_1d = ret_tot.copy()

    # Multi-day horizons (strictly separating Open[t]->Open[t+h] vs Open[t]->Close[t+h-1])
    next_open_h: dict[int, np.ndarray] = {}
    open_to_close_h: dict[int, np.ndarray] = {}
    delayed_h: dict[int, np.ndarray] = {}
    moc_h: dict[int, np.ndarray] = {}
    term_flags: dict[str, dict[int, np.ndarray]] = {
        "next_open": {},
        "next_open_to_close": {},
        "delayed_close": {},
        "moc_theoretical": {},
    }

    for h in horizons:
        r_no, f_no = _compound_with_delist_settlement(
            first_step=ret_next_open_1d,
            step_rets=ret_next_open_1d,
            delist_mask=dl_mask,
            horizon=h,
            step_offset=0,
            delist_on_first_mask=dl_mask,
        )
        next_open_h[h] = r_no
        term_flags["next_open"][h] = f_no

        r_o2c, f_o2c = _compound_with_delist_settlement(
            first_step=ret_intraday_1d,
            step_rets=ret_tot,
            delist_mask=dl_mask,
            horizon=h,
            step_offset=0,
            delist_on_first_mask=dl_mask,
        )
        open_to_close_h[h] = r_o2c
        term_flags["next_open_to_close"][h] = f_o2c

        # Delayed Close h-session: Close[t] -> Close[t+h]
        # k = 0 uses ret_delayed_1d[t] = ret_total[t+1] (delisting occurs on t+1)
        dl_next = np.zeros((D, N), dtype=bool)
        if D > 1:
            dl_next[:-1] = dl_mask[1:]
        r_del, f_del = _compound_with_delist_settlement(
            first_step=ret_delayed_1d,
            step_rets=ret_tot,
            delist_mask=dl_mask,
            horizon=h,
            step_offset=1,
            delist_on_first_mask=dl_next,
        )
        delayed_h[h] = r_del
        term_flags["delayed_close"][h] = f_del

        r_moc, f_moc = _compound_with_delist_settlement(
            first_step=ret_moc_1d,
            step_rets=ret_tot,
            delist_mask=dl_mask,
            horizon=h,
            step_offset=0,
            delist_on_first_mask=dl_mask,
        )
        moc_h[h] = r_moc
        term_flags["moc_theoretical"][h] = f_moc

    # Slice to target_dates if provided
    if target_dates is not None:
        full_ns = full_dates.to_numpy(dtype="datetime64[D]")
        tgt_ns = target_dates.to_numpy(dtype="datetime64[D]")
        pos = np.searchsorted(full_ns, tgt_ns)
        if np.any(pos >= len(full_ns)) or np.any(full_ns[pos] != tgt_ns):
            missing_d = tgt_ns[(pos >= len(full_ns)) | (full_ns[np.minimum(pos, len(full_ns) - 1)] != tgt_ns)]
            raise KeyError(
                f"Target dates missing from warehouse calendar: {missing_d[:5]}"
            )
        sl = pos
        out_dates = target_dates
    else:
        sl = np.arange(D)
        out_dates = full_dates

    def _sub(arr: np.ndarray) -> np.ndarray:
        return arr[sl]

    sub_moc = _sub(ret_moc_1d)
    sub_id = _sub(ret_intraday_1d)
    sub_on = _sub(ret_overnight_1d)
    sub_no = _sub(ret_next_open_1d)
    sub_del = _sub(ret_delayed_1d)
    sub_dl = _sub(dl_mask)

    sub_no_h = {h: _sub(a) for h, a in next_open_h.items()}
    sub_o2c_h = {h: _sub(a) for h, a in open_to_close_h.items()}
    sub_del_h = {h: _sub(a) for h, a in delayed_h.items()}
    sub_moc_h = {h: _sub(a) for h, a in moc_h.items()}
    sub_tf = {
        conv: {h: _sub(a) for h, a in hmap.items()}
        for conv, hmap in term_flags.items()
    }

    def _bounds(mat: np.ndarray, conv: str) -> dict[str, Any]:
        has_any = np.isfinite(mat).any(axis=1)
        idx = np.where(has_any)[0]
        return {
            "convention": conv,
            **CONVENTION_SPECS[conv],
            "first_valid_signal_date": (
                str(out_dates[idx[0]].date()) if len(idx) else None
            ),
            "last_valid_signal_date": (
                str(out_dates[idx[-1]].date()) if len(idx) else None
            ),
            "n_valid_days": len(idx),
            "n_total_days": len(out_dates),
            "n_valid_obs": int(np.isfinite(mat).sum()),
        }

    interval_bounds = {
        "next_open": _bounds(sub_no, "next_open"),
        "next_open_to_close": _bounds(sub_id, "next_open_to_close"),
        "delayed_close": _bounds(sub_del, "delayed_close"),
        "moc_theoretical": _bounds(sub_moc, "moc_theoretical"),
    }

    coverage_audit = {
        "n_dates": len(out_dates),
        "n_securities": len(security_ids),
        "n_moc_valid_obs": int(np.isfinite(sub_moc).sum()),
        "n_next_open_valid_obs": int(np.isfinite(sub_no).sum()),
        "n_intraday_valid_obs": int(np.isfinite(sub_id).sum()),
        "n_delayed_valid_obs": int(np.isfinite(sub_del).sum()),
        "n_delisting_events_in_window": int(sub_dl.sum()),
        "terminal_delisting_counts_by_horizon": {
            conv: {str(h): int(m.sum()) for h, m in hmap.items()}
            for conv, hmap in sub_tf.items()
        },
    }

    return ExecutionReturnPanels(
        dates=out_dates,
        security_ids=np.asarray(security_ids, dtype=np.int64),
        ret_moc_1d=sub_moc,
        ret_intraday_1d=sub_id,
        ret_overnight_1d=sub_on,
        ret_next_open_1d=sub_no,
        ret_delayed_1d=sub_del,
        delist_mask=sub_dl,
        ret_next_open_h=sub_no_h,
        ret_open_to_close_h=sub_o2c_h,
        ret_delayed_h=sub_del_h,
        ret_moc_h=sub_moc_h,
        delist_terminal_flags_h=sub_tf,
        interval_bounds=interval_bounds,
        coverage_audit=coverage_audit,
    )


def build_execution_return_panels(
    warehouse_path: Path,
    dates: pd.DatetimeIndex,
    security_ids: np.ndarray,
    horizons: tuple[int, ...] = (1, 5, 10),
    lookahead_calendar_days: int = 25,
) -> ExecutionReturnPanels:
    """Query DuckDB read-only to construct date-and-security-keyed execution panels."""
    import duckdb

    sec_arr = np.sort(np.unique(np.asarray(security_ids, dtype=np.int64)))
    d_min = (dates[0] - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    d_max = (dates[-1] + pd.Timedelta(days=lookahead_calendar_days)).strftime(
        "%Y-%m-%d"
    )

    con = duckdb.connect(str(warehouse_path), read_only=True)
    try:
        con.register("_req_sids", pd.DataFrame({"security_id": sec_arr}))
        df_px = con.sql(
            f"""
            SELECT p.security_id::BIGINT AS security_id,
                   p.date::DATE AS date,
                   p.open::DOUBLE AS open,
                   p.close::DOUBLE AS close,
                   p.ret::DOUBLE AS ret,
                   p.ret_total::DOUBLE AS ret_total,
                   d.dlret::DOUBLE AS dlret,
                   CASE WHEN d.delist_date IS NOT NULL THEN TRUE ELSE FALSE END AS is_delist
            FROM silver.v_prices p
            INNER JOIN _req_sids s ON p.security_id = s.security_id
            LEFT JOIN silver.delisting d
              ON p.security_id = d.security_id AND p.date = d.delist_date
            WHERE p.date BETWEEN DATE '{d_min}' AND DATE '{d_max}'
            ORDER BY p.date, p.security_id
            """
        ).pl()
    finally:
        con.close()

    px_dates = pd.DatetimeIndex(
        np.sort(df_px["date"].unique().to_numpy()).astype("datetime64[D]")
    )
    full_dates = px_dates.union(dates).sort_values()
    full_d = full_dates.to_numpy(dtype="datetime64[D]")

    r_idx = np.searchsorted(full_d, df_px["date"].to_numpy().astype("datetime64[D]"))
    c_idx = np.searchsorted(
        sec_arr, df_px["security_id"].to_numpy().astype(np.int64)
    )
    D, N = len(full_dates), len(sec_arr)

    def _scatter_f64(col: str) -> np.ndarray:
        arr = np.full((D, N), np.nan, dtype=np.float64)
        vals = df_px[col].fill_null(np.nan).to_numpy().astype(np.float64)
        arr[r_idx, c_idx] = vals
        return arr

    op_m = _scatter_f64("open")
    cl_m = _scatter_f64("close")
    ret_m = _scatter_f64("ret")
    rt_m = _scatter_f64("ret_total")
    dlr_m = _scatter_f64("dlret")
    dl_m = np.zeros((D, N), dtype=bool)
    dl_m[r_idx, c_idx] = df_px["is_delist"].to_numpy().astype(bool)

    return compute_execution_panels_from_arrays(
        full_dates=full_dates,
        security_ids=sec_arr,
        open_mat=op_m,
        close_mat=cl_m,
        ret_mat=ret_m,
        ret_total_mat=rt_m,
        dlret_mat=dlr_m,
        delist_mask=dl_m,
        target_dates=dates,
        horizons=horizons,
    )


def backtest_execution_convention(
    W: np.ndarray,
    ret_panel: np.ndarray,
    dates: pd.DatetimeIndex,
    convention: ExecutionConvention,
    cost_bps: float | np.ndarray = 5.0,
    adv20_np: np.ndarray | None = None,
    sigma_np: np.ndarray | None = None,
    rf_np: np.ndarray | None = None,
    book_size: float = 20_000_000.0,
    short_borrow_ann: float = 0.0050,
    impact_eta: float = 0.10,
    ann_days: float = 252.0,
    inception_zero_trade: bool = False,
    strict_no_missing_weights: bool = False,
    allow_terminal_boundary: bool = True,
    intraday_flat_at_close: bool | None = None,
) -> dict[str, Any]:
    """Run execution-timestamp-exact daily backtest with missing-return auditing.

    Notes
    -----
    - ``cost_bps`` may be a scalar (uniform linear cost per side) OR a ``(T, N)``
      causal stock-date per-side bps array (e.g., from CRSP quote scenarios).
    - Nonzero weights aligned to NaN returns are NEVER silently ignored: exact
      counts and notional exposure are recorded in ``audit`` and raise a
      ``ValueError`` when ``strict_no_missing_weights=True``.
    - For ``next_open_to_close`` daily evaluation, ``intraday_flat_at_close``
      defaults to ``True``: positions are entered at ``Open[t]`` and exited at
      ``Close[t]``, incurring both entry and exit traded notional
      (``2 * |W[t]|``) without overnight drift.
    """
    W_c = np.nan_to_num(W.astype(np.float64), nan=0.0)
    R_raw = ret_panel.astype(np.float64, copy=False)
    T, N = W_c.shape
    if R_raw.shape != (T, N):
        raise ValueError(f"Shape mismatch: W={W_c.shape} vs ret_panel={R_raw.shape}")

    if intraday_flat_at_close is None:
        intraday_flat_at_close = convention == "next_open_to_close"

    # Explicit missing-return audit (never silently zero missing labels!)
    nz_mask = np.abs(W_c) > 1e-12
    miss_mask = nz_mask & (~np.isfinite(R_raw))
    interior_miss_mask = miss_mask.copy()
    if allow_terminal_boundary and T > 0 and convention in ("next_open", "delayed_close"):
        interior_miss_mask[-1, :] = False

    n_miss_total = int(miss_mask.sum())
    n_miss_interior = int(interior_miss_mask.sum())
    miss_notional_total = float(np.abs(W_c[miss_mask]).sum())
    miss_notional_interior = float(np.abs(W_c[interior_miss_mask]).sum())
    total_notional = float(np.abs(W_c).sum())

    if strict_no_missing_weights and n_miss_interior > 0:
        bad_t = np.where(interior_miss_mask.any(axis=1))[0][:5]
        raise ValueError(
            f"[{convention}] Found {n_miss_interior} nonzero-weight positions aligned to "
            f"missing/NaN returns (notional={miss_notional_interior:.4f}) on date indices "
            f"{bad_t.tolist()}. Missing labels must not silently become zero returns."
        )

    # Zero out untradable positions (cannot enter a stock with no valid Open[t] / return)
    W_eff = np.where(np.isfinite(R_raw), W_c, 0.0)
    R_eff = np.where(np.isfinite(R_raw), R_raw, 0.0)

    # Identify days where the convention has NO valid market observations (e.g., terminal boundary)
    valid_day = np.isfinite(R_raw).any(axis=1)

    gross = np.einsum("ti,ti->t", W_eff, R_eff)
    if intraday_flat_at_close:
        # Enter at Open[t] and exit at Close[t]: two-way traded notional = 2 * |W_eff[t]|
        delta_w = 2.0 * np.abs(W_eff)
        if inception_zero_trade and T > 0:
            delta_w[0] = 0.0
    else:
        drifted = np.zeros_like(W_eff)
        drifted[1:] = (W_eff[:-1] * (1.0 + R_eff[:-1])) / np.maximum(
            1.0 + gross[:-1, None], 1e-6
        )
        delta_w = np.abs(W_eff - drifted)
        if inception_zero_trade and T > 0:
            delta_w[0] = 0.0
        # On terminal boundary day with no valid market return, do not fabricate liquidation TC
        delta_w[~valid_day] = 0.0

    traded = delta_w.sum(axis=1)
    long_exp = np.maximum(W_eff, 0.0).sum(axis=1)
    short_exp = np.maximum(-W_eff, 0.0).sum(axis=1)
    gross_exp = long_exp + short_exp
    net_exp = long_exp - short_exp

    if np.ndim(cost_bps) == 0:
        tc_linear = traded * (float(cost_bps) / 1e4)
    else:
        cost_mat = np.asarray(cost_bps, dtype=np.float64)
        if cost_mat.shape != (T, N):
            raise ValueError(
                f"cost_bps array shape {cost_mat.shape} != expected {(T, N)}"
            )
        tc_linear = (delta_w * (cost_mat / 1e4)).sum(axis=1)

    net_linear = gross - tc_linear

    # Short borrow applies overnight; intraday-flat carries 0 overnight borrow
    borrow = (
        np.zeros(T, dtype=np.float64)
        if intraday_flat_at_close
        else short_exp * (short_borrow_ann / ann_days)
    )
    rf_arr = (
        np.zeros(T, dtype=np.float64)
        if rf_np is None
        else np.nan_to_num(rf_np, nan=0.0)
    )
    fin = (
        np.zeros(T, dtype=np.float64)
        if intraday_flat_at_close
        else np.maximum(long_exp - 1.0, 0.0)
        * (np.maximum(rf_arr, 0.0) + 0.0050 / ann_days)
    )

    if adv20_np is not None and sigma_np is not None:
        ADV = np.maximum(np.nan_to_num(adv20_np, nan=50e6), 1e6)
        SIG = np.clip(np.nan_to_num(sigma_np, nan=0.02), 0.003, 0.25)
        part = np.minimum((delta_w * book_size) / ADV, 1.0)
        impact = (delta_w * impact_eta * SIG * np.sqrt(part)).sum(axis=1)
    else:
        impact = np.zeros(T, dtype=np.float64)

    net_allin = gross - tc_linear - borrow - fin - impact
    abs_w = np.abs(W_eff)
    norm_abs = abs_w / np.maximum(gross_exp[:, None], 1e-12)
    hhi = (norm_abs**2).sum(axis=1)
    eff_n = np.where(hhi > 1e-12, 1.0 / np.maximum(hhi, 1e-12), 0.0)

    # Mask non-valid boundary days as NaN in return series so Sharpe/CAGR do not include fake 0.0 days
    def _ser(arr: np.ndarray, mask_invalid: bool = True) -> pd.Series:
        out = arr.copy()
        if mask_invalid:
            out[~valid_day] = np.nan
        return pd.Series(out, index=dates)

    return {
        "convention": convention,
        "spec": CONVENTION_SPECS[convention],
        "gross": _ser(gross),
        "net": _ser(net_linear),
        "net_allin": _ser(net_allin),
        "traded": _ser(traded),
        "tc": _ser(tc_linear),
        "borrow": _ser(borrow),
        "fin": _ser(fin),
        "impact": _ser(impact),
        "long_exp": _ser(long_exp),
        "short_exp": _ser(short_exp),
        "gross_exp": _ser(gross_exp),
        "net_exp": _ser(net_exp),
        "eff_n": _ser(eff_n),
        "valid_day": pd.Series(valid_day, index=dates),
        "audit": {
            "convention": convention,
            "intraday_flat_at_close": intraday_flat_at_close,
            "missing_position_count_total": n_miss_total,
            "missing_position_count_interior": n_miss_interior,
            "missing_notional_total": miss_notional_total,
            "missing_notional_interior": miss_notional_interior,
            "missing_notional_frac_interior": (
                miss_notional_interior / max(total_notional, 1e-12)
            ),
            "n_valid_days": int(valid_day.sum()),
            "n_boundary_excluded_days": int((~valid_day).sum()),
            "borrow_assumption_status": "proxy_flat_annual_rate_unverified",
            "short_borrow_ann": float(short_borrow_ann),
            "book_size": float(book_size),
        },
    }


def evaluate_multiday_holding_period(
    W: np.ndarray,
    ret_h_panel: np.ndarray,
    dates: pd.DatetimeIndex,
    horizon: int,
    convention: ExecutionConvention,
    cost_bps_per_side: float = 5.0,
    ann_days: float = 252.0,
) -> dict[str, Any]:
    """Evaluate non-overlapping-tranche (overlapping 1/h sleeve) h-session holding returns.

    Each trading day ``t`` deploys ``1/h`` of portfolio weights ``W[t]`` for an
    explicit ``h``-session holding period defined by ``ret_h_panel[t]`` (either
    ``Open[t] -> Open[t+h]`` or ``Open[t] -> Close[t+h-1]`` or
    ``Close[t] -> Close[t+h]`` or ``Close[t-1] -> Close[t+h-1]``). This keeps
    model prediction horizon, daily MTM, and explicit ``h``-session holding
    returns cleanly separated.
    """
    W_c = np.nan_to_num(W.astype(np.float64), nan=0.0)
    R_h = ret_h_panel.astype(np.float64, copy=False)
    valid_pos = np.isfinite(R_h)
    W_eff = np.where(valid_pos, W_c, 0.0)
    R_eff = np.where(valid_pos, R_h, 0.0)

    valid_day = valid_pos.any(axis=1)
    tranche_gross_h = np.einsum("ti,ti->t", W_eff, R_eff)
    gross_exp = np.abs(W_eff).sum(axis=1)
    # Full round-trip TC for an isolated h-session tranche = 2 * gross_exp * cost_bps
    tranche_tc_h = 2.0 * gross_exp * (cost_bps_per_side / 1e4)
    tranche_net_h = tranche_gross_h - tranche_tc_h

    g_ser = pd.Series(np.where(valid_day, tranche_gross_h, np.nan), index=dates)
    n_ser = pd.Series(np.where(valid_day, tranche_net_h, np.nan), index=dates)
    g_valid = g_ser.dropna()
    n_valid = n_ser.dropna()

    # Non-overlapping h-day block mean & standard error (avoids overlap Sharpe inflation)
    non_overlap_g = g_valid.iloc[::horizon]
    non_overlap_n = n_valid.iloc[::horizon]
    ann_scale = np.sqrt(ann_days / float(horizon))

    def _sh(s: pd.Series) -> float:
        if len(s) < 5 or float(s.std(ddof=1)) < 1e-12:
            return 0.0
        return float(s.mean() / s.std(ddof=1) * ann_scale)

    spec = CONVENTION_SPECS[convention]
    interval_label = (
        f"{spec['entry']} -> "
        + spec["multiday_exit_template"]
        .replace("+h-1", f"+{horizon - 1}")
        .replace("+h", f"+{horizon}")
    )
    return {
        "convention": convention,
        "horizon_sessions": int(horizon),
        "return_interval": interval_label,
        "n_valid_tranches": len(g_valid),
        "mean_tranche_gross_bps": round(float(g_valid.mean() * 1e4), 2)
        if len(g_valid)
        else np.nan,
        "mean_tranche_net_bps": round(float(n_valid.mean() * 1e4), 2)
        if len(n_valid)
        else np.nan,
        "non_overlap_gross_sharpe": round(_sh(non_overlap_g), 3),
        "non_overlap_net_sharpe": round(_sh(non_overlap_n), 3),
        "tranche_gross_series": g_ser,
        "tranche_net_series": n_ser,
    }
