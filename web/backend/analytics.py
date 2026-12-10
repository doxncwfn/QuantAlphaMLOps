"""Vectorized quantitative analytics engine for the QuantAlphaMLOps web workbench.

Reuses `qam.portfolio.simulator._backtest` directly for exact cost/impact/financing physics,
and enforces strictly causal (lagged, expanding-quantile, zero-bfill) market regime labels.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from qam.portfolio.simulator import ANN_DAYS, _backtest
from web.backend.schemas import SandboxRequest
from web.backend.sources import DatasetSource
from web.backend.warehouse import WarehouseReader

# Exact thesis 5 economic clusters matching oracles/v27_a5ad0d9/config/v27.yaml
FEATURE_CLUSTERS: dict[str, list[str]] = {
    "Price/ShortMom": [
        "log_ret", "mom_5", "mom_10", "mom_20", "mom_60",
        "dist_sma_5", "dist_sma_10", "dist_sma_20", "dist_sma_60",
        "dist_high_20", "dist_low_20", "rsi_14",
    ],
    "Volatility": [
        "vol_5", "vol_20", "vol_60", "vol_ratio_5_60", "parkinson_vol_20",
    ],
    "Price-Volume": [
        "vol_ratio_20", "log_dollar_volume_20", "amihud_20",
        "corr_pv_20", "clv", "cmf_20",
    ],
    "SlowMom/Quality": [
        "mom_120_20", "mom_252_20", "sharpe_60",
    ],
    "Risk/Tail/Micro": [
        "beta_60", "idio_vol_20", "max_ret_20", "skew_20",
        "hl_range", "close_open", "gap", "overnight_vs_intraday_20",
    ],
}

# Thesis structural eras + named macro episodes
STRUCTURAL_ERAS: list[tuple[str, str, str]] = [
    ("Era_PreStall_10_15", "2010-01-01", "2015-12-31"),
    ("Era_Stall_16_19", "2016-01-01", "2019-12-31"),
    ("Era_PostCOVID_20_24", "2020-01-01", "2024-12-31"),
]

CRISIS_WINDOWS: list[tuple[str, str, str]] = [
    ("Euro_2011", "2011-05-01", "2011-12-31"),
    ("TaperTantrum_2013", "2013-05-22", "2013-09-30"),
    ("ChinaOil_15_16", "2015-08-01", "2016-03-31"),
    ("Volmageddon_2018", "2018-01-26", "2018-12-24"),
    ("COVID_2020", "2020-02-19", "2020-06-30"),
    ("StimulusBoom_20_21", "2020-07-01", "2021-12-31"),
    ("RateShock_2022", "2022-01-03", "2022-10-31"),
    ("AIRally_23_24", "2023-01-03", "2024-12-31"),
]

# In-memory caches keyed by (source.id, ...)
_IC_CACHE: dict[tuple[str, str], pd.DataFrame] = {}
_SLEEVE_PNL_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
_DENSE_PANEL_CACHE: dict[str, tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray]] = {}
_REGIME_CACHE: dict[str, pd.DataFrame] = {}
_TRANCHE_CACHE: dict[tuple[str, str], list[dict[str, Any]]] = {}


def _safe(v: Any) -> float | None:
    if v is None:
        return None
    f = float(v)
    return None if (math.isnan(f) or math.isinf(f)) else round(f, 6)


def _safe_list(arr: np.ndarray | pd.Series, decimals: int = 6) -> list[float | None]:
    vals = np.asarray(arr, dtype=np.float64)
    out: list[float | None] = []
    for x in vals:
        out.append(None if (math.isnan(x) or math.isinf(x)) else round(float(x), decimals))
    return out


# ---------------------------------------------------------------------------
# 1. Strictly Causal Market Regime Classifier (Zero Look-Ahead)
# ---------------------------------------------------------------------------

def classify_causal_regimes(
    ff6_df: pd.DataFrame,
    breadth_series: pd.Series | None = None,
    dispersion_series: pd.Series | None = None,
    min_expanding_days: int = 252,
) -> pd.DataFrame:
    """Point-in-time market regimes using strictly lagged (shift(1)) series and expanding quantiles.

    Every threshold at date t reads only observations strictly before t. Perturbing data at or
    after t0 leaves all regime classifications <= t0 bit-equal.
    """
    df = ff6_df.sort_values("date").drop_duplicates("date").set_index("date").copy()
    mkt = df["mktrf"].fillna(0.0)
    mom = df["umd"].fillna(0.0)

    mkt_nav = (1.0 + mkt).cumprod()
    nav_l = mkt_nav.shift(1)
    sma200_l = mkt_nav.rolling(200, min_periods=40).mean().shift(1)
    ret63_l = ((1.0 + mkt).rolling(63, min_periods=20).apply(np.prod, raw=True) - 1.0).shift(1)

    is_bear = (nav_l < sma200_l) & (ret63_l < 0.0)
    is_bull = nav_l.notna() & sma200_l.notna() & (~is_bear)

    vol20_l = mkt.rolling(20, min_periods=10).std().shift(1) * math.sqrt(ANN_DAYS)
    q33_vol = vol20_l.expanding(min_periods=min_expanding_days).quantile(1.0 / 3.0)
    q67_vol = vol20_l.expanding(min_periods=min_expanding_days).quantile(2.0 / 3.0)
    q90_vol = vol20_l.expanding(min_periods=min_expanding_days).quantile(0.90)
    vol_low = vol20_l <= q33_vol
    vol_high = vol20_l >= q67_vol
    vol_mid = vol20_l.notna() & q33_vol.notna() & (~vol_low) & (~vol_high)
    vol_extreme = vol20_l >= q90_vol

    mom63_l = mom.rolling(63, min_periods=20).sum().shift(1)
    mom20_l = mom.rolling(20, min_periods=10).sum().shift(1)
    q10_mom = mom20_l.expanding(min_periods=min_expanding_days).quantile(0.10)
    mom_pos = mom63_l > 0.0
    mom_neg = mom63_l <= 0.0
    mom_crash = mom20_l <= q10_mom

    if breadth_series is not None:
        br = breadth_series.reindex(df.index)
        br20_l = br.rolling(20, min_periods=10).mean().shift(1)
        q33_br = br20_l.expanding(min_periods=min_expanding_days).quantile(1.0 / 3.0)
        q67_br = br20_l.expanding(min_periods=min_expanding_days).quantile(2.0 / 3.0)
        breadth_low = br20_l <= q33_br
        breadth_high = br20_l >= q67_br
    else:
        br20_l = pd.Series(np.nan, index=df.index)
        breadth_low = pd.Series(False, index=df.index)
        breadth_high = pd.Series(False, index=df.index)

    if dispersion_series is not None:
        disp = dispersion_series.reindex(df.index)
        disp20_l = disp.rolling(20, min_periods=10).mean().shift(1)
        q33_disp = disp20_l.expanding(min_periods=min_expanding_days).quantile(1.0 / 3.0)
        q67_disp = disp20_l.expanding(min_periods=min_expanding_days).quantile(2.0 / 3.0)
        disp_low = disp20_l <= q33_disp
        disp_high = disp20_l >= q67_disp
    else:
        disp_low = pd.Series(False, index=df.index)
        disp_high = pd.Series(False, index=df.index)

    calm_bull = is_bull & vol_low
    stress_bear = is_bear & vol_high
    narrow_rally = is_bull & breadth_low

    out = pd.DataFrame(
        {
            "mkt_nav": mkt_nav,
            "vol20_ann": vol20_l,
            "breadth20": br20_l,
            "Bull": is_bull.fillna(False).astype(bool),
            "Bear": is_bear.fillna(False).astype(bool),
            "Calm_Bull": calm_bull.fillna(False).astype(bool),
            "Stress_Bear": stress_bear.fillna(False).astype(bool),
            "Narrow_Rally": narrow_rally.fillna(False).astype(bool),
            "Vol_Low": vol_low.fillna(False).astype(bool),
            "Vol_Mid": vol_mid.fillna(False).astype(bool),
            "Vol_High": vol_high.fillna(False).astype(bool),
            "Vol_Extreme_Top10": vol_extreme.fillna(False).astype(bool),
            "Breadth_Low": breadth_low.fillna(False).astype(bool),
            "Breadth_High": breadth_high.fillna(False).astype(bool),
            "Dispersion_High": disp_high.fillna(False).astype(bool),
            "Dispersion_Low": disp_low.fillna(False).astype(bool),
            "Mom_Pos": mom_pos.fillna(False).astype(bool),
            "Mom_Neg": mom_neg.fillna(False).astype(bool),
            "Mom_Crash": mom_crash.fillna(False).astype(bool),
        },
        index=df.index,
    )
    for cname, s_dt, e_dt in STRUCTURAL_ERAS + CRISIS_WINDOWS:
        out[cname] = (out.index >= pd.Timestamp(s_dt)) & (out.index <= pd.Timestamp(e_dt))

    labels = np.where(
        out["Bear"],
        np.where(out["Vol_High"], "BEAR · HIGH VOL", "BEAR"),
        np.where(out["Vol_High"], "BULL · HIGH VOL", np.where(out["Vol_Low"], "BULL · LOW VOL", "BULL · MID VOL")),
    )
    out["regime_label"] = labels
    return out


def get_cached_regimes(source: DatasetSource, warehouse: WarehouseReader) -> pd.DataFrame:
    cache_key = f"{warehouse.path}:{source.id}"
    if cache_key in _REGIME_CACHE:
        return _REGIME_CACHE[cache_key]
    ff6 = warehouse.get_market_factors()
    breadth = None
    dispersion = None
    if source.roles:
        pred = source.load_predictions(source.roles[0])
        b_df = (
            pred.filter(pl.col("label").is_not_null() & pl.col("label").is_not_nan())
            .group_by("date")
            .agg(
                (pl.col("label") > 0).mean().alias("breadth"),
                pl.col("label").std().alias("dispersion"),
            )
            .sort("date")
            .to_pandas()
        )
        if not b_df.empty:
            idx = pd.to_datetime(b_df["date"])
            breadth = pd.Series(b_df["breadth"].to_numpy(), index=idx)
            dispersion = pd.Series(b_df["dispersion"].to_numpy(), index=idx)
    regimes = classify_causal_regimes(ff6, breadth_series=breadth, dispersion_series=dispersion)
    _REGIME_CACHE[cache_key] = regimes
    return regimes


# ---------------------------------------------------------------------------
# 2. Daily Cross-Sectional Rank IC & Tail IC
# ---------------------------------------------------------------------------

def compute_daily_ic(source: DatasetSource, role: str, tail_q: float = 0.05) -> pd.DataFrame:
    key = (source.id, role)
    if key in _IC_CACHE:
        return _IC_CACHE[key]

    mpd = source.role_metrics_per_date.get(role)
    if mpd is not None and mpd.exists():
        df = pd.read_parquet(mpd)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
        if "ic" not in df.columns and "rank_ic" in df.columns:
            df["ic"] = df["rank_ic"]
        _IC_CACHE[key] = df
        return df

    pred = source.load_predictions(role)
    valid = pred.filter(
        pl.col("score").is_not_null()
        & pl.col("score").is_not_nan()
        & pl.col("label").is_not_null()
        & pl.col("label").is_not_nan()
    )
    ranked = valid.with_columns(
        pl.col("score").rank(method="average").over("date").alias("r_s"),
        pl.col("label").rank(method="average").over("date").alias("r_y"),
        pl.len().over("date").alias("n"),
    ).with_columns(((pl.col("r_s") - 0.5) / pl.col("n")).alias("pct_s"))

    daily = (
        ranked.filter(pl.col("n") >= 20)
        .group_by("date")
        .agg(
            pl.corr("r_s", "r_y").alias("ic"),
            pl.first("n").alias("n_stocks"),
            pl.first("fold").alias("fold"),
        )
        .sort("date")
    )
    tail = (
        ranked.filter((pl.col("n") >= 20) & ((pl.col("pct_s") <= tail_q) | (pl.col("pct_s") >= 1.0 - tail_q)))
        .with_columns(
            pl.col("score").rank(method="average").over("date").alias("tr_s"),
            pl.col("label").rank(method="average").over("date").alias("tr_y"),
            pl.len().over("date").alias("tn"),
        )
        .filter(pl.col("tn") >= 6)
        .group_by("date")
        .agg(pl.corr("tr_s", "tr_y").alias("tail_ic"))
    )
    merged = daily.join(tail, on="date", how="left").sort("date").to_pandas()
    merged["date"] = pd.to_datetime(merged["date"])
    merged["ic_roll21"] = merged["ic"].rolling(21, min_periods=5).mean()
    _IC_CACHE[key] = merged
    return merged


# ---------------------------------------------------------------------------
# 3. Sleeve Daily PnL, Rolling Sharpe, Drawdowns & Turnover (Tab 2)
# ---------------------------------------------------------------------------

def _get_dense_return_panel(source: DatasetSource, warehouse: WarehouseReader) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, np.ndarray]:
    if source.id in _DENSE_PANEL_CACHE:
        return _DENSE_PANEL_CACHE[source.id]

    base_role = "raw_t1" if "raw_t1" in source.role_predictions else source.roles[0]
    pred = source.load_predictions(base_role)
    pdf = pred.select(["date", "security_id", "label"]).to_pandas()
    pdf["date"] = pd.to_datetime(pdf["date"])
    piv = pdf.pivot(index="date", columns="security_id", values="label").sort_index()
    dates = pd.DatetimeIndex(piv.index)
    sec_ids = np.asarray(piv.columns, dtype=np.int64)
    ret_np = np.nan_to_num(piv.to_numpy(dtype=np.float64), nan=0.0)

    ff6 = warehouse.get_market_factors().set_index("date")
    rf_np = ff6["rf"].reindex(dates).fillna(0.0).to_numpy(dtype=np.float64)
    res = (dates, sec_ids, ret_np, rf_np)
    _DENSE_PANEL_CACHE[source.id] = res
    return res


def _weights_to_dense(w_df: pl.DataFrame, dates: pd.DatetimeIndex, sec_ids: np.ndarray) -> np.ndarray:
    T, N = len(dates), len(sec_ids)
    W = np.zeros((T, N), dtype=np.float64)
    if w_df.is_empty():
        return W
    d_arr = pd.to_datetime(w_df["date"].to_pandas()).to_numpy(dtype="datetime64[ns]")
    s_arr = w_df["security_id"].to_numpy().astype(np.int64)
    v_arr = w_df["weight"].to_numpy().astype(np.float64)

    date_idx = dates.to_numpy(dtype="datetime64[ns]")
    r = np.searchsorted(date_idx, d_arr)
    c = np.searchsorted(sec_ids, s_arr)
    ok = (r < T) & (c < N)
    ok[ok] = (date_idx[r[ok]] == d_arr[ok]) & (sec_ids[c[ok]] == s_arr[ok])
    W[r[ok], c[ok]] = v_arr[ok]
    return W


def _nav_and_dd(ret: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nav = np.cumprod(1.0 + np.nan_to_num(ret, nan=0.0))
    peak = np.maximum.accumulate(np.maximum(nav, 1e-12))
    dd = (nav / peak - 1.0) * 100.0
    return nav, dd


def _rolling_sharpe(ret: np.ndarray, window: int | str) -> np.ndarray:
    s = pd.Series(ret, dtype=np.float64)
    if window == "expanding":
        mu = s.expanding(min_periods=21).mean()
        sd = s.expanding(min_periods=21).std(ddof=1)
    else:
        w = int(window)
        mu = s.rolling(w, min_periods=max(10, w // 3)).mean()
        sd = s.rolling(w, min_periods=max(10, w // 3)).std(ddof=1)
    return np.where(sd > 1e-12, (mu / sd) * math.sqrt(ANN_DAYS), np.nan)


def _summary_kpis(ret_g: np.ndarray, ret_n2: np.ndarray, ret_n5: np.ndarray, ret_a5: np.ndarray, traded: np.ndarray) -> dict[str, float | None]:
    def _sh(r: np.ndarray) -> float:
        sd = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
        return float(np.mean(r) / (sd + 1e-12) * math.sqrt(ANN_DAYS))

    def _cagr(r: np.ndarray) -> float:
        n = len(r)
        if n == 0:
            return 0.0
        nav_end = float(np.prod(1.0 + r))
        return (nav_end ** (ANN_DAYS / n) - 1.0) * 100.0 if nav_end > 0 else -100.0

    def _mdd(r: np.ndarray) -> float:
        _, dd = _nav_and_dd(r)
        return float(abs(np.min(dd))) if len(dd) else 0.0

    sh_g = _sh(ret_g)
    sh_n5 = _sh(ret_n5)
    be_bps = (sh_g / ((sh_g - sh_n5) / 5.0)) if (sh_g > 0 and sh_g > sh_n5) else 0.0
    return {
        "gross_sharpe": _safe(sh_g),
        "net2_sharpe": _safe(_sh(ret_n2)),
        "net5_sharpe": _safe(sh_n5),
        "allin5_sharpe": _safe(_sh(ret_a5)),
        "cagr5_pct": _safe(_cagr(ret_n5)),
        "mdd5_pct": _safe(_mdd(ret_n5)),
        "daily_1way_pct": _safe(0.5 * float(np.mean(traded)) * 100.0),
        "breakeven_bps": _safe(be_bps),
    }


def compute_sleeve_series(
    source: DatasetSource,
    sleeve: str,
    warehouse: WarehouseReader,
) -> dict[str, Any]:
    key = (source.id, sleeve)
    if key in _SLEEVE_PNL_CACHE:
        return _SLEEVE_PNL_CACHE[key]

    pnl_tbl = source.load_pnl_table()
    if pnl_tbl is not None and sleeve in set(pnl_tbl["sleeve"].unique()):
        sub = pnl_tbl[pnl_tbl["sleeve"] == sleeve].sort_values("date").reset_index(drop=True)
        dates = pd.DatetimeIndex(sub["date"])
        gross = sub["gross"].to_numpy(dtype=np.float64)
        traded = sub["traded"].to_numpy(dtype=np.float64)
        net2 = gross - traded * (2.0 / 1e4)
        net5 = gross - traded * (5.0 / 1e4)
        borrow = sub["borrow"].to_numpy(dtype=np.float64)
        fin = sub["fin"].to_numpy(dtype=np.float64)
        impact = sub["impact"].to_numpy(dtype=np.float64)
        allin5 = net5 - borrow - fin - impact
        eff_n = sub["eff_n"].to_numpy(dtype=np.float64)
        gross_exp = sub["gross_exp"].to_numpy(dtype=np.float64)
        net_exp = sub["net_exp"].to_numpy(dtype=np.float64)
    else:
        w_df = source.load_sleeve_weights(sleeve)
        if w_df is None or w_df.is_empty():
            raise KeyError(f"Sleeve '{sleeve}' has no weights or PnL in source '{source.id}'")
        dates, sec_ids, ret_np, rf_np = _get_dense_return_panel(source, warehouse)
        W = _weights_to_dense(w_df, dates, sec_ids)
        active_mask = np.abs(W).sum(axis=1) > 1e-12
        first_active = int(np.argmax(active_mask)) if active_mask.any() else 0
        dates = dates[first_active:]
        W = W[first_active:]
        ret_s = ret_np[first_active:]
        rf_s = rf_np[first_active:]

        # shortcut: uses simulator ADV/sigma fallbacks on output weight files lacking P1 cached adv20/sigma tables;
        # upgrade to exact lagged adv20/sigma_prev once qam data/portfolio runs populate runs/
        bt2 = _backtest(
            W, ret_s, dates,
            cost_bps=2.0, adv20_np=None, sigma_np=None, rf_np=rf_s,
            book_size=20_000_000.0, short_borrow_ann=0.005, impact_eta=0.10,
            inception_zero_trade=False,
        )
        bt5 = _backtest(
            W, ret_s, dates,
            cost_bps=5.0, adv20_np=None, sigma_np=None, rf_np=rf_s,
            book_size=20_000_000.0, short_borrow_ann=0.005, impact_eta=0.10,
            inception_zero_trade=False,
        )
        gross = bt5["gross"].to_numpy(dtype=np.float64)
        net2 = bt2["net"].to_numpy(dtype=np.float64)
        net5 = bt5["net"].to_numpy(dtype=np.float64)
        allin5 = bt5["net_allin"].to_numpy(dtype=np.float64)
        traded = bt5["traded"].to_numpy(dtype=np.float64)
        eff_n = bt5["eff_n"].to_numpy(dtype=np.float64)
        gross_exp = bt5["gross_exp"].to_numpy(dtype=np.float64)
        net_exp = bt5["net_exp"].to_numpy(dtype=np.float64)

    nav_g, dd_g = _nav_and_dd(gross)
    nav_n2, _ = _nav_and_dd(net2)
    nav_n5, dd_n5 = _nav_and_dd(net5)
    nav_a5, _ = _nav_and_dd(allin5)
    turn_1way = 0.5 * traded * 100.0

    ff6 = warehouse.get_market_factors().set_index("date")
    mkt_ret = (ff6["mktrf"].reindex(dates).fillna(0.0) + ff6["rf"].reindex(dates).fillna(0.0)).to_numpy(dtype=np.float64)
    nav_mkt, _ = _nav_and_dd(mkt_ret)

    res = {
        "dates": dates,
        "gross": gross,
        "net2": net2,
        "net5": net5,
        "allin5": allin5,
        "traded": traded,
        "turn_1way": turn_1way,
        "eff_n": eff_n,
        "gross_exp": gross_exp,
        "net_exp": net_exp,
        "nav_gross": nav_g,
        "nav_net2": nav_n2,
        "nav_net5": nav_n5,
        "nav_allin5": nav_a5,
        "nav_mkt": nav_mkt,
        "dd_gross": dd_g,
        "dd_net5": dd_n5,
        "kpis": _summary_kpis(gross, net2, net5, allin5, traded),
    }
    _SLEEVE_PNL_CACHE[key] = res
    return res


def build_lab_timeseries(
    source: DatasetSource,
    sleeve: str,
    role: str,
    warehouse: WarehouseReader,
    window: int | str = 63,
) -> dict[str, Any]:
    pnl = compute_sleeve_series(source, sleeve, warehouse)
    dates = pnl["dates"]
    ic_df = compute_daily_ic(source, role).set_index("date").reindex(dates)
    regimes = get_cached_regimes(source, warehouse).reindex(dates)

    sh_g = _rolling_sharpe(pnl["gross"], window)
    sh_n5 = _rolling_sharpe(pnl["net5"], window)
    turn_roll21 = pd.Series(pnl["turn_1way"]).rolling(21, min_periods=5).mean().to_numpy()
    sl_info = source.sleeves.get(sleeve)

    return {
        "source": source.id,
        "sleeve": sleeve,
        "role": role,
        "window": str(window),
        "oos_selected": sl_info.oos_selected if sl_info else False,
        "oos_tuned": sl_info.oos_tuned if sl_info else False,
        "oos_reason": sl_info.oos_reason if sl_info else None,
        "kpis": pnl["kpis"],
        "dates": [d.strftime("%Y-%m-%d") for d in dates],
        "folds": [str(x) if pd.notna(x) else "" for x in ic_df["fold"]],
        "regimes": [str(x) if pd.notna(x) else "" for x in regimes["regime_label"]],
        "nav_gross": _safe_list(pnl["nav_gross"], 5),
        "nav_net2": _safe_list(pnl["nav_net2"], 5),
        "nav_net5": _safe_list(pnl["nav_net5"], 5),
        "nav_allin5": _safe_list(pnl["nav_allin5"], 5),
        "nav_mkt": _safe_list(pnl["nav_mkt"], 5),
        "sharpe_gross": _safe_list(sh_g, 3),
        "sharpe_net5": _safe_list(sh_n5, 3),
        "daily_gross_bps": _safe_list(pnl["gross"] * 1e4, 2),
        "daily_net5_bps": _safe_list(pnl["net5"] * 1e4, 2),
        "dd_gross": _safe_list(pnl["dd_gross"], 3),
        "dd_net5": _safe_list(pnl["dd_net5"], 3),
        "ic_daily": _safe_list(ic_df["ic"].to_numpy(dtype=np.float64), 4),
        "ic_roll21": _safe_list(ic_df["ic_roll21"].to_numpy(dtype=np.float64), 4),
        "tail_ic": _safe_list(ic_df["tail_ic"].to_numpy(dtype=np.float64), 4) if "tail_ic" in ic_df.columns else [],
        "turn_1way": _safe_list(pnl["turn_1way"], 3),
        "turn_roll21": _safe_list(turn_roll21, 3),
        "eff_n": _safe_list(pnl["eff_n"], 1),
        "gross_exp": _safe_list(pnl["gross_exp"], 3),
    }


def build_leaderboard(source: DatasetSource) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _norm_row(raw: dict[str, Any], name: str, group: str) -> dict[str, Any]:
        sl = source.sleeves.get(name)
        return {
            "strategy": name,
            "group": group,
            "has_weights": bool(sl and sl.has_weights),
            "oos_selected": bool(sl.oos_selected) if sl else bool(raw.get("oos_selected", False)),
            "oos_tuned": bool(sl.oos_tuned) if sl else bool(raw.get("oos_tuned", False)),
            "goal_pass": bool(raw.get("GoalPass", False)) if "GoalPass" in raw else None,
            "gross_sharpe": _safe(raw.get("Gross_Sharpe", raw.get("Gross_Sh", raw.get("Sharpe")))),
            "net2_sharpe": _safe(raw.get("Net2_Sharpe", raw.get("Net2_Sh", raw.get("Net_Sharpe", raw.get("NetSh@2bps"))))),
            "net5_sharpe": _safe(raw.get("Net5_Sharpe", raw.get("Net5_Sh", raw.get("NetSh@5bps")))),
            "allin5_sharpe": _safe(raw.get("AllIn5_Sharpe", raw.get("AllIn5_Sh", raw.get("AllIn_Sharpe")))),
            "hac5_sharpe": _safe(raw.get("HAC5_Sharpe", raw.get("HAC5_Sh", raw.get("HAC_Sharpe")))),
            "cagr5_pct": _safe(raw.get("CAGR5(%)", raw.get("CAGR2(%)", raw.get("CAGR(%)", raw.get("Returns(%)"))))),
            "mdd5_pct": _safe(raw.get("Comp_MaxDD5(%)", raw.get("MDD5(%)", raw.get("Comp_MaxDD(%)", raw.get("Drawdown(%)"))))),
            "daily_1way_pct": _safe(raw.get("Daily1Way(%)", raw.get("1Way(%/d)", raw.get("Turnover(%)")))),
            "breakeven_bps": _safe(raw.get("BreakEven_bps")),
            "ff6_alpha_t": _safe(raw.get("FF6_Alpha_t", raw.get("FF6_t"))),
        }

    if source.leaderboard_path is not None and source.leaderboard_path.exists():
        df = pd.read_parquet(source.leaderboard_path)
        name_col = "Strategy" if "Strategy" in df.columns else df.columns[0]
        for rec in df.to_dict(orient="records"):
            name = str(rec[name_col])
            seen.add(name)
            rows.append(_norm_row(rec, name, str(rec.get("Group", "Strategy"))))

    for fname in (
        "regime_forensics_frontier_leaderboard.csv",
        "v30_cost_resilient_leaderboard.csv",
        "tab02_master_leaderboard.csv",
        "tab08_master_leaderboard.csv",
        "grand_summary_v91.csv",
    ):
        fp = source.find_table(fname)
        if fp is None:
            continue
        df = pd.read_csv(fp)
        name_col = "Strategy" if "Strategy" in df.columns else ("portfolio" if "portfolio" in df.columns else df.columns[0])
        for rec in df.to_dict(orient="records"):
            name = str(rec[name_col])
            if name in seen:
                continue
            seen.add(name)
            grp = str(rec.get("Group", rec.get("signal", "Strategy")))
            rows.append(_norm_row(rec, name, grp))

    for sname, sinfo in source.sleeves.items():
        if sname not in seen:
            rows.append(_norm_row({}, sname, sinfo.group))

    rows.sort(
        key=lambda r: (
            1 if r["has_weights"] else 0,
            r["net5_sharpe"] if r["net5_sharpe"] is not None else -99.0,
        ),
        reverse=True,
    )
    return rows


# ---------------------------------------------------------------------------
# 4. Daily Ranking Path Inspector (Tab 3)
# ---------------------------------------------------------------------------

def compute_rank_paths(
    source: DatasetSource,
    role: str,
    sleeve: str | None,
    warehouse: WarehouseReader,
    start: str | None = None,
    end: str | None = None,
    days: int | None = None,
    mode: str = "top_bot",
    top_k: int = 6,
    bot_k: int = 6,
    ids: list[int] | None = None,
) -> dict[str, Any]:
    pred = source.load_predictions(role)
    all_dates = pred.select(pl.col("date").unique().sort())["date"].to_list()
    if not all_dates:
        return {"dates": [], "series": [], "date_min": None, "date_max": None}

    date_min_str = all_dates[0].isoformat()
    date_max_str = all_dates[-1].isoformat()

    end_d = all_dates[-1] if end is None else pd.Timestamp(end).date()
    if start is None:
        idx_end = min(len(all_dates) - 1, max(0, int(np.searchsorted(all_dates, end_d, side="right")) - 1))
        n = max(5, min(int(days or 63), 504))
        start_d = all_dates[max(0, idx_end - n + 1)]
        end_d = all_dates[idx_end]
    else:
        start_d = pd.Timestamp(start).date()

    win = pred.filter((pl.col("date") >= start_d) & (pl.col("date") <= end_d))
    if win.is_empty():
        return {"dates": [], "series": [], "date_min": date_min_str, "date_max": date_max_str}

    ranked = win.with_columns(
        pl.col("score").rank(method="average", descending=True).over("date").alias("pred_rank"),
        pl.col("label").rank(method="average", descending=True).over("date").alias("real_rank"),
        pl.len().over("date").alias("n_day"),
    ).with_columns(
        (100.0 * (1.0 - (pl.col("pred_rank") - 1.0) / pl.max_horizontal(pl.col("n_day") - 1, pl.lit(1)))).alias("pred_pct"),
        (100.0 * (1.0 - (pl.col("real_rank") - 1.0) / pl.max_horizontal(pl.col("n_day") - 1, pl.lit(1)))).alias("real_pct"),
    )

    win_dates = ranked.select(pl.col("date").unique().sort())["date"].to_list()
    anchor_date = win_dates[-1]

    selected_ids: list[int] = []
    if ids:
        selected_ids.extend(int(x) for x in ids)

    if mode == "custom" and selected_ids:
        pass
    elif mode == "movers":
        mov = (
            ranked.group_by("security_id")
            .agg(
                (pl.col("pred_rank").max() - pl.col("pred_rank").min()).alias("span"),
                pl.len().alias("cnt"),
            )
            .filter(pl.col("cnt") >= max(5, len(win_dates) // 2))
            .sort("span", descending=True)
            .head(top_k + bot_k)
        )
        for sid in mov["security_id"].to_list():
            if int(sid) not in selected_ids:
                selected_ids.append(int(sid))
    else:
        day_df = ranked.filter(pl.col("date") == anchor_date).sort("pred_rank")
        top_ids = day_df.head(top_k)["security_id"].to_list()
        bot_ids = day_df.tail(bot_k)["security_id"].to_list()
        for sid in top_ids + bot_ids:
            if int(sid) not in selected_ids:
                selected_ids.append(int(sid))

    sub = ranked.filter(pl.col("security_id").is_in(selected_ids))

    if sleeve:
        w_df = source.load_sleeve_weights(sleeve)
        if w_df is not None and not w_df.is_empty():
            w_sub = w_df.filter(
                (pl.col("date") >= start_d)
                & (pl.col("date") <= end_d)
                & pl.col("security_id").is_in(selected_ids)
            )
            sub = sub.join(w_sub, on=["date", "security_id"], how="left")
    if "weight" not in sub.columns:
        sub = sub.with_columns(pl.lit(None, dtype=pl.Float64).alias("weight"))

    sec_map = warehouse.get_security_map()
    date_strs = [d.isoformat() for d in win_dates]
    date_pos = {pd.Timestamp(d).date(): i for i, d in enumerate(win_dates)}
    n_by_day = ranked.group_by("date").agg(pl.first("n_day")).sort("date")["n_day"].to_list()

    series: list[dict[str, Any]] = []
    sub_pd = sub.to_pandas()
    for sid in selected_ids:
        sdf = sub_pd[sub_pd["security_id"] == sid]
        if sdf.empty:
            continue
        T = len(win_dates)
        pred_rank = [None] * T
        real_rank = [None] * T
        pred_pct = [None] * T
        real_pct = [None] * T
        scores = [None] * T
        ret1d = [None] * T
        weights = [None] * T
        for r in sdf.itertuples(index=False):
            i = date_pos.get(pd.Timestamp(r.date).date())
            if i is None:
                continue
            pred_rank[i] = _safe(r.pred_rank)
            real_rank[i] = _safe(r.real_rank)
            pred_pct[i] = _safe(r.pred_pct)
            real_pct[i] = _safe(r.real_pct)
            scores[i] = _safe(r.score)
            ret1d[i] = _safe(r.label * 100.0) if pd.notna(r.label) else None
            weights[i] = _safe(r.weight * 100.0) if pd.notna(r.weight) else None

        meta = sec_map.get(sid, {})
        last_pr = next((x for x in reversed(pred_rank) if x is not None), None)
        last_n = n_by_day[-1] if n_by_day else 1000
        leg = "long" if (last_pr is not None and last_pr <= last_n / 2) else "short"
        series.append(
            {
                "security_id": sid,
                "ticker": meta.get("ticker", str(sid)),
                "comnam": meta.get("comnam", ""),
                "sector": meta.get("sector", "Other_Services"),
                "leg": leg,
                "pred_rank": pred_rank,
                "real_rank": real_rank,
                "pred_pct": pred_pct,
                "real_pct": real_pct,
                "score": scores,
                "ret1d_pct": ret1d,
                "weight_pct": weights,
            }
        )

    return {
        "source": source.id,
        "role": role,
        "anchor_date": anchor_date.isoformat(),
        "date_min": date_min_str,
        "date_max": date_max_str,
        "dates": date_strs,
        "n_universe": n_by_day,
        "series": series,
    }


# ---------------------------------------------------------------------------
# 5. 3D Day Snapshot ("Chart Box", Tab 4)
# ---------------------------------------------------------------------------

def build_day_box_3d(
    source: DatasetSource,
    role: str,
    sleeve: str | None,
    warehouse: WarehouseReader,
    target_date: str | None = None,
    top_k: int = 10,
    bot_k: int = 10,
    lookback: int = 60,
    horizon: int = 5,
    pin_ids: list[int] | None = None,
    exclude_ids: list[int] | None = None,
    custom_only: bool = False,
) -> dict[str, Any]:
    pred = source.load_predictions(role)
    all_dates = pred.select(pl.col("date").unique().sort())["date"].to_list()
    if not all_dates:
        raise ValueError("No prediction dates available")

    if target_date is None:
        idx = max(0, len(all_dates) - 20)
    else:
        td = pd.Timestamp(target_date).date()
        idx = int(np.searchsorted(all_dates, td))
        idx = min(max(idx, 0), len(all_dates) - 1)

    resolved = all_dates[idx]
    prev_date = all_dates[idx - 1].isoformat() if idx > 0 else None
    next_date = all_dates[idx + 1].isoformat() if idx < len(all_dates) - 1 else None
    prev5_date = all_dates[max(0, idx - 5)].isoformat() if idx > 0 else None
    next5_date = all_dates[min(len(all_dates) - 1, idx + 5)].isoformat() if idx < len(all_dates) - 1 else None

    day_df = (
        pred.filter(pl.col("date") == resolved)
        .with_columns(
            pl.col("score").rank(method="average", descending=True).alias("pred_rank"),
            pl.col("label").rank(method="average", descending=True).alias("real_rank"),
            pl.len().alias("n_day"),
        )
        .sort("pred_rank")
    )
    n_day = int(day_df.height)
    excl = set(exclude_ids or [])

    ordered_ids: list[tuple[int, str]] = []
    seen_sids: set[int] = set()

    if custom_only and pin_ids:
        for sid in pin_ids:
            s = int(sid)
            if s not in seen_sids and s not in excl:
                ordered_ids.append((s, "pinned"))
                seen_sids.add(s)
    else:
        top_df = day_df.filter(~pl.col("security_id").is_in(list(excl))).head(top_k) if excl else day_df.head(top_k)
        bot_df = day_df.filter(~pl.col("security_id").is_in(list(excl))).tail(bot_k) if excl else day_df.tail(bot_k)
        for sid in top_df["security_id"].to_list():
            s = int(sid)
            if s not in seen_sids:
                ordered_ids.append((s, "long"))
                seen_sids.add(s)
        for sid in (pin_ids or []):
            s = int(sid)
            if s not in seen_sids and s not in excl:
                ordered_ids.append((s, "pinned"))
                seen_sids.add(s)
        for sid in bot_df["security_id"].to_list():
            s = int(sid)
            if s not in seen_sids:
                ordered_ids.append((s, "short"))
                seen_sids.add(s)

    day_lookup = {
        int(r["security_id"]): r
        for r in day_df.filter(pl.col("security_id").is_in([s for s, _ in ordered_ids])).to_dicts()
    }

    weight_map: dict[int, float] = {}
    if sleeve:
        w_df = source.load_sleeve_weights(sleeve)
        if w_df is not None and not w_df.is_empty():
            w_day = w_df.filter(
                (pl.col("date") == resolved) & pl.col("security_id").is_in([s for s, _ in ordered_ids])
            )
            for r in w_day.to_dicts():
                weight_map[int(r["security_id"])] = float(r["weight"])

    start_pad = (pd.Timestamp(resolved) - pd.Timedelta(days=int(lookback * 1.7) + 15)).strftime("%Y-%m-%d")
    end_pad = (pd.Timestamp(resolved) + pd.Timedelta(days=int(horizon * 2.0) + 15)).strftime("%Y-%m-%d")
    panel = warehouse.get_panel_ohlcv_window([s for s, _ in ordered_ids], start_pad, end_pad)

    all_panel_dates = sorted(panel["date"].unique()) if not panel.empty else []
    res_ts = pd.Timestamp(resolved)
    pos = int(np.searchsorted(all_panel_dates, res_ts))
    lo_i = max(0, pos - lookback)
    hi_i = min(len(all_panel_dates), pos + horizon + 1)
    box_dates = all_panel_dates[lo_i:hi_i]
    decision_x_index = pos - lo_i
    box_date_pos = {d: i for i, d in enumerate(box_dates)}
    base_date = box_dates[decision_x_index - 1] if decision_x_index > 0 else (box_dates[0] if box_dates else res_ts)

    sec_map = warehouse.get_security_map()
    slices: list[dict[str, Any]] = []
    y_min_all, y_max_all = 0.0, 0.0

    for z_idx, (sid, leg) in enumerate(ordered_ids):
        sdf = panel[panel["security_id"] == sid].copy()
        sdf = sdf[sdf["date"].isin(box_date_pos)]
        if sdf.empty:
            continue

        base_rows = sdf[sdf["date"] <= base_date]
        base_close = float(base_rows.iloc[-1]["close"]) if not base_rows.empty else float(sdf.iloc[0]["close"])
        if not np.isfinite(base_close) or base_close <= 0:
            continue

        candles: list[list[float]] = []
        post_ret_h: float | None = None
        for r in sdf.itertuples(index=False):
            xi = box_date_pos[r.date]
            o_p = (float(r.open) / base_close - 1.0) * 100.0
            h_p = (float(r.high) / base_close - 1.0) * 100.0
            l_p = (float(r.low) / base_close - 1.0) * 100.0
            c_p = (float(r.close) / base_close - 1.0) * 100.0
            if not all(math.isfinite(v) for v in (o_p, h_p, l_p, c_p)):
                continue
            y_min_all = min(y_min_all, l_p)
            y_max_all = max(y_max_all, h_p)
            candles.append([xi, round(o_p, 3), round(h_p, 3), round(l_p, 3), round(c_p, 3)])
            if xi == len(box_dates) - 1:
                post_ret_h = c_p

        drow = day_lookup.get(sid, {})
        ret1d_pct = _safe(drow["label"] * 100.0) if drow.get("label") is not None else None
        pred_rank = _safe(drow.get("pred_rank"))
        real_rank = _safe(drow.get("real_rank"))
        score = _safe(drow.get("score"))
        w_pct = _safe(weight_map[sid] * 100.0) if sid in weight_map else None

        hit: bool | None = None
        if ret1d_pct is not None and leg in ("long", "short"):
            hit = (ret1d_pct > 0) if leg == "long" else (ret1d_pct < 0)

        meta = sec_map.get(sid, {})
        slices.append(
            {
                "z_index": z_idx,
                "security_id": sid,
                "ticker": meta.get("ticker", str(sid)),
                "comnam": meta.get("comnam", ""),
                "sector": meta.get("sector", "Other_Services"),
                "leg": leg,
                "pred_rank": pred_rank,
                "real_rank": real_rank,
                "score": score,
                "ret1d_pct": ret1d_pct,
                "ret_horizon_pct": _safe(post_ret_h),
                "weight_pct": w_pct,
                "hit": hit,
                "base_close": round(base_close, 4),
                "candles": candles,
            }
        )

    for i, sl in enumerate(slices):
        sl["z_index"] = i

    regimes = get_cached_regimes(source, warehouse)
    reg_label = str(regimes.loc[res_ts, "regime_label"]) if res_ts in regimes.index else ""

    return {
        "source": source.id,
        "role": role,
        "resolved_date": resolved.isoformat(),
        "prev_date": prev_date,
        "next_date": next_date,
        "prev5_date": prev5_date,
        "next5_date": next5_date,
        "date_min": all_dates[0].isoformat(),
        "date_max": all_dates[-1].isoformat(),
        "date_index": idx,
        "n_dates_total": len(all_dates),
        "regime": reg_label,
        "n_universe": n_day,
        "lookback": lookback,
        "horizon": horizon,
        "decision_x_index": decision_x_index,
        "box_dates": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in box_dates],
        "y_bounds": [round(max(-60.0, y_min_all), 2), round(min(60.0, y_max_all), 2)],
        "slices": slices,
    }


# ---------------------------------------------------------------------------
# 6. Signal Quality & Gated Features Multiplier by Market Regime (Tab 5)
# ---------------------------------------------------------------------------

def compute_signal_diagnostics(source: DatasetSource, role: str) -> dict[str, Any]:
    deciles: list[dict[str, Any]] = []
    decay: list[dict[str, Any]] = []
    persistence: list[dict[str, Any]] = []

    dec_fp = source.find_table(f"sec3_decile_returns_{role}.csv")
    if dec_fp is not None:
        df = pd.read_csv(dec_fp)
        for r in df.to_dict(orient="records"):
            deciles.append(
                {
                    "decile": str(r.get("Decile", "")),
                    "ann_ret_pct": _safe(r.get("AnnRet(%)")),
                    "ann_vol_pct": _safe(r.get("AnnVol(%)")),
                    "sharpe": _safe(r.get("Sharpe")),
                }
            )
    else:
        # Compute directly from predictions.parquet (works cleanly for v30 and all qam runs)
        pred = source.load_predictions(role).filter(
            pl.col("score").is_not_null() & pl.col("label").is_not_null() & pl.col("label").is_not_nan()
        )
        qdf = pred.with_columns(
            ((pl.col("score").rank().over("date") - 1) * 10 // pl.len().over("date")).clip(0, 9).alias("d")
        ).group_by(["date", "d"]).agg(pl.col("label").mean().alias("ret")).to_pandas()
        for d_i in range(10):
            s = qdf[qdf["d"] == d_i]["ret"].to_numpy(dtype=np.float64)
            ann_r = float(np.mean(s) * ANN_DAYS * 100.0) if len(s) else 0.0
            ann_v = float(np.std(s, ddof=1) * math.sqrt(ANN_DAYS) * 100.0) if len(s) > 1 else 0.0
            deciles.append(
                {
                    "decile": f"D{d_i + 1}",
                    "ann_ret_pct": _safe(ann_r),
                    "ann_vol_pct": _safe(ann_v),
                    "sharpe": _safe(ann_r / ann_v if ann_v > 1e-9 else 0.0),
                }
            )

    ad_fp = source.find_table(f"sec3_alpha_decay_{role}.csv") or source.find_table(f"alpha_decay_{role}.csv")
    if ad_fp is not None:
        df = pd.read_csv(ad_fp)
        lag_col = df.columns[0]
        for r in df.to_dict(orient="records"):
            decay.append(
                {
                    "lag": int(r[lag_col]),
                    "rank_ic": _safe(r.get("Lag_RankIC")),
                    "gross_sharpe": _safe(r.get("GrossSharpe", r.get("GrossSh"))),
                    "net2_sharpe": _safe(r.get("NetSharpe@2bps", r.get("NetSh@2bps"))),
                    "turnover_pct": _safe(r.get("Turnover(%)")),
                }
            )

    pers_fp = source.find_table("tab01_signal_persistence_and_decay.csv")
    if pers_fp is not None:
        df = pd.read_csv(pers_fp)
        for r in df.to_dict(orient="records"):
            persistence.append({k: (_safe(v) if isinstance(v, (int, float, np.number)) else str(v)) for k, v in r.items()})

    ic_df = compute_daily_ic(source, role)
    ic_vals = ic_df["ic"].dropna().to_numpy(dtype=np.float64)
    mean_ic = float(np.mean(ic_vals)) if len(ic_vals) else 0.0
    std_ic = float(np.std(ic_vals, ddof=1)) if len(ic_vals) > 1 else 0.0
    ic_summary = {
        "mean_ic": _safe(mean_ic),
        "icir_daily": _safe(mean_ic / std_ic if std_ic > 1e-12 else 0.0),
        "icir_ann": _safe((mean_ic / std_ic) * math.sqrt(ANN_DAYS) if std_ic > 1e-12 else 0.0),
        "hit_rate_pct": _safe(float(np.mean(ic_vals > 0) * 100.0) if len(ic_vals) else 0.0),
        "n_days": int(len(ic_vals)),
    }
    return {
        "source": source.id,
        "role": role,
        "ic_summary": ic_summary,
        "deciles": deciles,
        "alpha_decay": decay,
        "persistence": persistence,
    }


def _cluster_frame(gate_df: pd.DataFrame) -> pd.DataFrame:
    cols: dict[str, pd.Series] = {}
    for cname, feats in FEATURE_CLUSTERS.items():
        present = [f for f in feats if f in gate_df.columns]
        if present:
            cols[cname] = gate_df[present].mean(axis=1)
    return pd.DataFrame(cols, index=gate_df.index)


def compute_gate_alpha_regimes(
    source: DatasetSource,
    role: str,
    warehouse: WarehouseReader,
    compare_roles: bool = True,
) -> dict[str, Any]:
    """Full MASTER Market Gate multiplier analytics conditioned on strictly causal regimes & eras."""
    gate_df = source.load_gate_alpha(role)
    if gate_df is None or gate_df.empty:
        return {"available": False, "role": role, "reason": "No gate_alpha.parquet found for this role."}

    regimes = get_cached_regimes(source, warehouse).reindex(gate_df.index)
    clusters_df = _cluster_frame(gate_df)
    ordered_features = [f for feats in FEATURE_CLUSTERS.values() for f in feats if f in gate_df.columns]
    for c in gate_df.columns:
        if c not in ordered_features:
            ordered_features.append(c)

    regime_keys = [
        "All",
        # Causal regimes
        "Bull", "Bear", "Calm_Bull", "Stress_Bear", "Narrow_Rally",
        "Vol_Low", "Vol_Mid", "Vol_High", "Vol_Extreme_Top10",
        "Breadth_High", "Breadth_Low",
        "Dispersion_High", "Dispersion_Low",
        "Mom_Pos", "Mom_Neg", "Mom_Crash",
        # Structural eras
        *[e[0] for e in STRUCTURAL_ERAS],
        # Macro episodes
        *[c[0] for c in CRISIS_WINDOWS],
    ]

    regime_cluster_means: dict[str, dict[str, float | None]] = {}
    regime_feature_means: dict[str, dict[str, float | None]] = {}
    regime_day_counts: dict[str, int] = {}

    for rk in regime_keys:
        mask = np.ones(len(gate_df), dtype=bool) if rk == "All" else regimes[rk].fillna(False).to_numpy(dtype=bool)
        cnt = int(mask.sum())
        regime_day_counts[rk] = cnt
        if cnt == 0:
            regime_cluster_means[rk] = {c: None for c in clusters_df.columns}
            regime_feature_means[rk] = {f: None for f in ordered_features}
        else:
            c_sub = clusters_df.iloc[mask]
            f_sub = gate_df.iloc[mask]
            regime_cluster_means[rk] = {c: _safe(c_sub[c].mean()) for c in clusters_df.columns}
            regime_feature_means[rk] = {f: _safe(f_sub[f].mean()) for f in ordered_features}

    c_wk = clusters_df.resample("W-FRI").mean().dropna(how="all")
    reg_wk = regimes.resample("W-FRI").last().reindex(c_wk.index)

    def _spans(flag_series: pd.Series) -> list[list[str]]:
        s = flag_series.fillna(False).astype(bool)
        spans: list[list[str]] = []
        in_span = False
        start_d = ""
        for dt, val in s.items():
            d_str = pd.Timestamp(dt).strftime("%Y-%m-%d")
            if val and not in_span:
                start_d = d_str
                in_span = True
            elif not val and in_span:
                spans.append([start_d, d_str])
                in_span = False
        if in_span:
            spans.append([start_d, pd.Timestamp(s.index[-1]).strftime("%Y-%m-%d")])
        return spans

    f_mo = gate_df[ordered_features].resample("ME").mean().dropna(how="all")
    hm_dates = [d.strftime("%Y-%m") for d in f_mo.index]
    hm_data: list[list[Any]] = []
    vals = f_mo.to_numpy(dtype=np.float64)
    for ti in range(vals.shape[0]):
        for fi in range(vals.shape[1]):
            v = vals[ti, fi]
            if math.isfinite(v):
                hm_data.append([ti, fi, round(float(v), 3)])

    # Cross-role cluster comparison across ALL regimes & eras
    role_comparison: dict[str, dict[str, dict[str, float | None]]] = {}
    if compare_roles:
        for rname in source.roles:
            gdf = source.load_gate_alpha(rname)
            if gdf is None or gdf.empty:
                continue
            cdf = _cluster_frame(gdf)
            rr = get_cached_regimes(source, warehouse).reindex(gdf.index)
            role_comparison[rname] = {}
            for rk in regime_keys:
                mask = np.ones(len(gdf), dtype=bool) if rk == "All" else rr[rk].fillna(False).to_numpy(dtype=bool)
                if int(mask.sum()) > 0:
                    role_comparison[rname][rk] = {c: _safe(cdf.iloc[mask][c].mean()) for c in cdf.columns}

    return {
        "available": True,
        "source": source.id,
        "role": role,
        "clusters": list(clusters_df.columns),
        "feature_clusters": FEATURE_CLUSTERS,
        "features": ordered_features,
        "regime_keys": regime_keys,
        "regime_day_counts": regime_day_counts,
        "regime_cluster_means": regime_cluster_means,
        "regime_feature_means": regime_feature_means,
        "role_comparison": role_comparison,
        "timeseries": {
            "dates": [d.strftime("%Y-%m-%d") for d in c_wk.index],
            "clusters": {c: _safe_list(c_wk[c].to_numpy(), 4) for c in c_wk.columns},
            "mkt_nav": _safe_list(reg_wk["mkt_nav"].to_numpy(), 4),
            "vol20_ann": _safe_list((reg_wk["vol20_ann"] * 100.0).to_numpy(), 2),
            "bear_spans": _spans(regimes["Bear"]),
            "highvol_spans": _spans(regimes["Vol_High"]),
            "crisis_spans": [[name, s, e] for name, s, e in CRISIS_WINDOWS],
            "era_spans": [[name, s, e] for name, s, e in STRUCTURAL_ERAS],
        },
        "heatmap": {
            "dates": hm_dates,
            "features": ordered_features,
            "values": hm_data,
        },
    }


# ---------------------------------------------------------------------------
# 7. Risk, Cost & Factor Attribution (Tab 6)
# ---------------------------------------------------------------------------

def compute_risk_attribution(source: DatasetSource) -> dict[str, Any]:
    leaderboard = build_leaderboard(source)

    cost_grid: list[dict[str, Any]] = []
    cg_fp = (
        source.find_table("tab04_cost_sensitivity_grid.csv")
        or source.find_table("v30_cost_sensitivity_grid.csv")
        or source.find_table("tab08_cost_sensitivity.csv")
    )
    if cg_fp is not None:
        df = pd.read_csv(cg_fp)
        for r in df.to_dict(orient="records"):
            cost_grid.append({k: (_safe(v) if isinstance(v, (int, float, np.number)) else str(v)) for k, v in r.items()})
    elif leaderboard:
        for r in leaderboard[:8]:
            if r["gross_sharpe"] is not None or r["net5_sharpe"] is not None:
                cost_grid.append(
                    {
                        "Strategy": r["strategy"],
                        "Sh_0bp": r["gross_sharpe"],
                        "Sh_2bp": r["net2_sharpe"],
                        "Sh_5bp": r["net5_sharpe"],
                    }
                )

    ff6_rows: list[dict[str, Any]] = []
    ff6_candidates = [
        "tab12_ff6_attribution.csv",
        "tab06_ff6_attribution_and_sectors.csv",
        "tab08_factor_attribution_ff6.csv",
        "regime_forensics_frontier_leaderboard.csv",
        "cost_resilient_full_metrics_oos.csv",
        "full_24_sleeves_oos.csv",
        *[f"factor_attribution_{r}.csv" for r in source.roles],
    ]
    for fname in ff6_candidates:
        fp = source.find_table(fname)
        if fp is None:
            continue
        df = pd.read_csv(fp)
        name_col = "Strategy" if "Strategy" in df.columns else ("Portfolio" if "Portfolio" in df.columns else df.columns[0])
        for r in df.to_dict(orient="records"):
            a2 = _safe(r.get("Alpha2_Ann(%)", r.get("Alpha2(%)", r.get("Alpha_Ann(%)", r.get("FF6_Alpha_Ann(%)", r.get("FF6_Alpha2(%)"))))))
            a5 = _safe(r.get("Alpha5_Ann(%)", r.get("Alpha5(%)", r.get("FF6_A5(%)"))))
            t_stat = _safe(r.get("Alpha2_t", r.get("Alpha_tstat", r.get("FF6_Alpha_t", r.get("FF6_t")))))
            if a2 is None and a5 is None and _safe(r.get("MKT", r.get("Beta_MKT"))) is None:
                continue
            ff6_rows.append(
                {
                    "strategy": str(r.get(name_col, "")),
                    "r2": _safe(r.get("R2", r.get("R2_Net5"))),
                    "alpha2_pct": a2,
                    "alpha2_t": t_stat,
                    "alpha5_pct": a5,
                    "alpha5_t": _safe(r.get("Alpha5_t", r.get("FF6_t"))),
                    "MKT": _safe(r.get("MKT", r.get("Beta_MKT"))),
                    "SMB": _safe(r.get("SMB", r.get("Beta_SMB"))),
                    "HML": _safe(r.get("HML", r.get("Beta_HML"))),
                    "RMW": _safe(r.get("RMW", r.get("Beta_RMW"))),
                    "CMA": _safe(r.get("CMA", r.get("Beta_CMA"))),
                    "MOM": _safe(r.get("MOM", r.get("Beta_UMD", r.get("UMD")))),
                }
            )
    dedup_ff6: dict[str, dict[str, Any]] = {}
    for row in ff6_rows:
        if row["strategy"] and row["strategy"] not in dedup_ff6:
            dedup_ff6[row["strategy"]] = row

    sectors: list[dict[str, Any]] = []
    sec_fp = source.find_table("tab08_sector_exposure.csv")
    if sec_fp is not None:
        df = pd.read_csv(sec_fp)
        for r in df.to_dict(orient="records"):
            sectors.append({k: (_safe(v) if isinstance(v, (int, float, np.number)) else str(v)) for k, v in r.items()})

    folds: list[dict[str, Any]] = []
    for fname in (
        "tab05_fold_stability_net2_and_net5.csv",
        "v30_fold_stability_net2_and_net5.csv",
        "tab11_fold14_stability_net5.csv",
        "tab08_fold_stability.csv",
    ):
        fp = source.find_table(fname)
        if fp is None:
            continue
        df = pd.read_csv(fp)
        for r in df.to_dict(orient="records"):
            folds.append({k: (_safe(v) if isinstance(v, (int, float, np.number)) else str(v)) for k, v in r.items()})

    return {
        "source": source.id,
        "pareto": [r for r in leaderboard if r["daily_1way_pct"] is not None and r["net5_sharpe"] is not None],
        "cost_grid": cost_grid,
        "ff6": list(dedup_ff6.values()),
        "sectors": sectors,
        "folds": folds,
    }


# ---------------------------------------------------------------------------
# 8. Sleeves & Tranches Lab (Tab 8 — Diversification & Internal Netting Proof)
# ---------------------------------------------------------------------------

def compute_sleeves_tranches(
    source: DatasetSource,
    role: str,
    warehouse: WarehouseReader,
) -> dict[str, Any]:
    # 1. Architecture Value-Add Ladder (Ablation Progression)
    ladders: dict[str, list[dict[str, Any]]] = {}
    for lid, fname in (
        ("pca_frontier_ladder", "tab13_ablation_ladder.csv"),
        ("cost_resilient_ladder", "tab07_ablation_and_pareto_frontier.csv"),
        ("regime_frontier_ladder", "regime_forensics_frontier_leaderboard.csv"),
        ("cost_resilient_oos", "cost_resilient_full_metrics_oos.csv"),
        ("v30_progression", "v30_cost_resilient_leaderboard.csv"),
    ):
        fp = source.find_table(fname)
        if fp is None:
            continue
        df = pd.read_csv(fp)
        items: list[dict[str, Any]] = []
        for r in df.to_dict(orient="records"):
            items.append(
                {
                    "step": str(r.get("Step", r.get("Strategy", ""))),
                    "block": str(r.get("Block", r.get("Group", lid))),
                    "strategy": str(r.get("Strategy", "")),
                    "gross_sh": _safe(r.get("Gross_Sh", r.get("Gross_Sharpe"))),
                    "net2_sh": _safe(r.get("Net2_Sh", r.get("Net2_Sharpe"))),
                    "net5_sh": _safe(r.get("Net5_Sh", r.get("Net5_Sharpe"))),
                    "allin5_sh": _safe(r.get("AllIn5_Sh", r.get("AllIn5_Sharpe"))),
                    "mdd5_pct": _safe(r.get("Comp_MDD5(%)", r.get("CompMDD5(%)", r.get("MDD5(%)", r.get("Comp_MaxDD5(%)", r.get("Comp_MaxDD2(%)")))))),
                    "turn_1way_pct": _safe(r.get("Daily1Way(%)", r.get("1Way(%/d)"))),
                }
            )
        if items:
            ladders[lid] = items

    # 2. Dynamic Sleeve Allocation Schedules (schedule_*.csv -> weekly stacked area + summary)
    schedules: list[dict[str, Any]] = []
    for sname, spath in source.schedule_paths.items():
        try:
            sdf = pd.read_csv(spath, index_col=0)
            sdf.index = pd.to_datetime(sdf.index)
            sdf = sdf.sort_index()
            wk = sdf.resample("W-FRI").mean().dropna(how="all")
            constituents = list(wk.columns)
            summary = [
                {
                    "constituent": c,
                    "mean_pct": _safe(float(sdf[c].mean()) * 100.0),
                    "min_pct": _safe(float(sdf[c].min()) * 100.0),
                    "max_pct": _safe(float(sdf[c].max()) * 100.0),
                    "std_pct": _safe(float(sdf[c].std()) * 100.0),
                }
                for c in constituents
            ]
            schedules.append(
                {
                    "name": sname,
                    "dates": [d.strftime("%Y-%m-%d") for d in wk.index],
                    "constituents": constituents,
                    "series": {c: _safe_list(wk[c].to_numpy(dtype=np.float64) * 100.0, 2) for c in constituents},
                    "summary": summary,
                }
            )
        except Exception:
            continue

    # 3. Real Staggered Tranche Sweep (H = 1, 2, 3, 5, 10 overlapping tranches)
    tr_key = (source.id, role)
    if tr_key not in _TRANCHE_CACHE:
        dates, sec_ids, ret_np, rf_np = _get_dense_return_panel(source, warehouse)
        W1 = _build_signal_rank_book(source, role, dates, sec_ids, top_q=0.10, ema_halflife=0.0, hold_days=1)
        csum = np.cumsum(W1, axis=0)
        T = W1.shape[0]
        tranche_rows: list[dict[str, Any]] = []
        turn_h1 = 1.0
        for h in (1, 2, 3, 5, 10):
            if h == 1:
                Wh = W1
            else:
                Wh = np.zeros_like(W1)
                for t in range(T):
                    lo = max(0, t - h + 1)
                    Wh[t] = (csum[t] - (csum[lo - 1] if lo > 0 else 0.0)) / (t - lo + 1)
                lp = np.maximum(Wh, 0.0).sum(axis=1, keepdims=True)
                sp = np.maximum(-Wh, 0.0).sum(axis=1, keepdims=True)
                Wh = np.where(Wh > 0, Wh / np.maximum(lp, 1e-12), Wh / np.maximum(sp, 1e-12))
            bt5 = _backtest(
                Wh, ret_np, dates,
                cost_bps=5.0, adv20_np=None, sigma_np=None, rf_np=rf_np,
                book_size=20_000_000.0, short_borrow_ann=0.005, impact_eta=0.10,
                inception_zero_trade=False,
            )
            g = bt5["gross"].to_numpy(dtype=np.float64)
            n5 = bt5["net"].to_numpy(dtype=np.float64)
            a5 = bt5["net_allin"].to_numpy(dtype=np.float64)
            tr = bt5["traded"].to_numpy(dtype=np.float64)
            turn_1way = 0.5 * float(np.mean(tr)) * 100.0
            if h == 1:
                turn_h1 = max(turn_1way, 1e-9)
            kpis = _summary_kpis(g, g - tr * 2e-4, n5, a5, tr)
            tranche_rows.append(
                {
                    "hold_days": h,
                    "label": f"{h} Tranche" if h == 1 else f"{h} Tranches ({h}d)",
                    "gross_sharpe": kpis["gross_sharpe"],
                    "net2_sharpe": kpis["net2_sharpe"],
                    "net5_sharpe": kpis["net5_sharpe"],
                    "allin5_sharpe": kpis["allin5_sharpe"],
                    "mdd5_pct": kpis["mdd5_pct"],
                    "daily_1way_pct": _safe(turn_1way),
                    "turn_reduction_pct": _safe((1.0 - turn_1way / turn_h1) * 100.0),
                    "eff_n": _safe(float(np.mean(bt5["eff_n"].to_numpy(dtype=np.float64)))),
                }
            )
        _TRANCHE_CACHE[tr_key] = tranche_rows

    # 4. Sleeve Complementarity Matrices (24-candidate correlations + risk contribution)
    matrices: dict[str, dict[str, Any]] = {}
    for mk, fname in (
        ("pearson", "sec4_corr_pearson_24.csv"),
        ("downside", "sec4_corr_downside_24.csv"),
        ("highvol", "sec4_corr_highvol_24.csv"),
        ("overlap", "sec4_position_overlap_all_24.csv"),
    ):
        fp = source.find_table(fname)
        if fp is None:
            continue
        df = pd.read_csv(fp, index_col=0)
        labels = [str(c) for c in df.columns]
        vals = df.to_numpy(dtype=np.float64)
        pts: list[list[Any]] = []
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                if math.isfinite(vals[i, j]):
                    pts.append([j, i, round(float(vals[i, j]), 3)])
        matrices[mk] = {"labels": labels, "values": pts}

    # Fallback pairwise return correlation across discovered sleeves when sec4 tables absent (e.g. v30)
    if not matrices and len(source.sleeve_names) >= 2:
        sl_list = source.sleeve_names[:10]
        rets: dict[str, pd.Series] = {}
        for sname in sl_list:
            try:
                p = compute_sleeve_series(source, sname, warehouse)
                rets[sname] = pd.Series(p["net5"], index=p["dates"])
            except Exception:
                continue
        if len(rets) >= 2:
            rdf = pd.DataFrame(rets).dropna()
            cm = rdf.corr()
            labels = list(cm.columns)
            vals = cm.to_numpy(dtype=np.float64)
            pts = [[j, i, round(float(vals[i, j]), 3)] for i in range(len(labels)) for j in range(len(labels)) if math.isfinite(vals[i, j])]
            matrices["pearson"] = {"labels": labels, "values": pts}

    risk_contrib: list[dict[str, Any]] = []
    rc_fp = source.find_table("sec4_risk_contribution_and_exposures_24.csv")
    if rc_fp is not None:
        df = pd.read_csv(rc_fp)
        for r in df.to_dict(orient="records"):
            risk_contrib.append(
                {
                    "candidate": str(r.get("Candidate", "")),
                    "net_sh2": _safe(r.get("NetSh2")),
                    "risk_share_pct": _safe(r.get("RiskShare_EW24(%)")),
                    "mcr_pct": _safe(r.get("MCR_EW24(%)")),
                    "turn_1way_pct": _safe(r.get("Turn_1Way(%)")),
                    "max_dd_pct": _safe(r.get("Comp_MaxDD(%)")),
                }
            )

    return {
        "source": source.id,
        "role": role,
        "ladders": ladders,
        "schedules": schedules,
        "tranche_sweep": _TRANCHE_CACHE[tr_key],
        "matrices": matrices,
        "risk_contrib": risk_contrib,
    }


# ---------------------------------------------------------------------------
# 9. What-If Cost & Cutoffs Sandbox (Tab 7, powered by qam simulator)
# ---------------------------------------------------------------------------

def _build_signal_rank_book(
    source: DatasetSource,
    role: str,
    dates: pd.DatetimeIndex,
    sec_ids: np.ndarray,
    top_q: float,
    ema_halflife: float,
    hold_days: int,
) -> np.ndarray:
    pred = source.load_predictions(role)
    pdf = pred.select(["date", "security_id", "score"]).to_pandas()
    pdf["date"] = pd.to_datetime(pdf["date"])
    S_df = pdf.pivot(index="date", columns="security_id", values="score").reindex(index=dates, columns=sec_ids)
    S = S_df.to_numpy(dtype=np.float64)

    if ema_halflife > 0.0:
        alpha = 1.0 - math.exp(-math.log(2.0) / ema_halflife)
        sm = np.full_like(S, np.nan)
        sm[0] = S[0]
        for t in range(1, S.shape[0]):
            prev = sm[t - 1]
            curr = S[t]
            valid_c = np.isfinite(curr)
            valid_p = np.isfinite(prev)
            both = valid_c & valid_p
            sm[t] = np.where(both, alpha * curr + (1.0 - alpha) * prev, np.where(valid_c, curr, prev))
        S = sm

    T, N = S.shape
    W_raw = np.zeros((T, N), dtype=np.float64)
    for t in range(T):
        row = S[t]
        finite = np.isfinite(row)
        cnt = int(finite.sum())
        if cnt < 20:
            continue
        k = max(1, int(cnt * top_q))
        idx_f = np.flatnonzero(finite)
        order = idx_f[np.argsort(row[idx_f])]
        short_idx = order[:k]
        long_idx = order[-k:]
        W_raw[t, long_idx] = 1.0 / k
        W_raw[t, short_idx] = -1.0 / k

    if hold_days > 1:
        csum = np.cumsum(W_raw, axis=0)
        W = np.zeros_like(W_raw)
        for t in range(T):
            lo = max(0, t - hold_days + 1)
            span = t - lo + 1
            W[t] = (csum[t] - (csum[lo - 1] if lo > 0 else 0.0)) / span
        lp = np.maximum(W, 0.0).sum(axis=1, keepdims=True)
        sp = np.maximum(-W, 0.0).sum(axis=1, keepdims=True)
        W = np.where(W > 0, W / np.maximum(lp, 1e-12), W / np.maximum(sp, 1e-12))
        return W
    return W_raw


def run_sandbox_simulation(
    source: DatasetSource,
    req: SandboxRequest,
    warehouse: WarehouseReader,
) -> dict[str, Any]:
    dates, sec_ids, ret_np, rf_np = _get_dense_return_panel(source, warehouse)

    if req.mode == "sleeve_cost":
        sleeve_name = req.sleeve or (source.sleeve_names[0] if source.sleeve_names else None)
        if not sleeve_name:
            raise ValueError("No weight-backed sleeve available for sleeve_cost mode")
        w_df = source.load_sleeve_weights(sleeve_name)
        if w_df is None or w_df.is_empty():
            raise ValueError(f"Sleeve '{sleeve_name}' has no weight parquet")
        W_base = _weights_to_dense(w_df, dates, sec_ids)
        active = np.abs(W_base).sum(axis=1) > 1e-12
        i0 = int(np.argmax(active)) if active.any() else 0
        dates_s, ret_s, rf_s = dates[i0:], ret_np[i0:], rf_np[i0:]
        W_base = W_base[i0:]
        W_whatif = W_base
        base_label = f"{sleeve_name} (5 bps baseline)"
        whatif_label = f"{sleeve_name} ({req.cost_bps:.1f} bps · η={req.impact_eta:.2f})"
    else:
        dates_s, ret_s, rf_s = dates, ret_np, rf_np
        W_base = _build_signal_rank_book(source, req.role, dates_s, sec_ids, top_q=0.10, ema_halflife=0.0, hold_days=1)
        W_whatif = _build_signal_rank_book(
            source, req.role, dates_s, sec_ids,
            top_q=req.top_q, ema_halflife=req.ema_halflife, hold_days=req.hold_days,
        )
        base_label = f"{req.role} Raw Top/Bot 10% (1d hold, 5 bps)"
        whatif_label = f"{req.role} Q={int(req.top_q * 100)}% · EMA={req.ema_halflife:.0f}d · H={req.hold_days}d · {req.cost_bps:.1f}bps"

    adv_arr = np.full_like(ret_s, 50_000_000.0) if req.use_impact else None
    sig_arr = np.full_like(ret_s, 0.02) if req.use_impact else None

    bt_base = _backtest(
        W_base, ret_s, dates_s,
        cost_bps=5.0, adv20_np=adv_arr, sigma_np=sig_arr, rf_np=rf_s,
        book_size=20_000_000.0, short_borrow_ann=0.005, impact_eta=0.10,
        inception_zero_trade=False,
    )
    bt_wi = _backtest(
        W_whatif, ret_s, dates_s,
        cost_bps=req.cost_bps, adv20_np=adv_arr, sigma_np=sig_arr, rf_np=rf_s,
        book_size=req.book_size, short_borrow_ann=req.borrow_ann, impact_eta=req.impact_eta,
        inception_zero_trade=False,
    )

    b_net = bt_base["net"].to_numpy(dtype=np.float64)
    b_all = bt_base["net_allin"].to_numpy(dtype=np.float64)
    b_g = bt_base["gross"].to_numpy(dtype=np.float64)
    b_tr = bt_base["traded"].to_numpy(dtype=np.float64)

    w_net = bt_wi["net"].to_numpy(dtype=np.float64)
    w_all = bt_wi["net_allin"].to_numpy(dtype=np.float64)
    w_g = bt_wi["gross"].to_numpy(dtype=np.float64)
    w_tr = bt_wi["traded"].to_numpy(dtype=np.float64)

    nav_b, dd_b = _nav_and_dd(b_all)
    nav_w, dd_w = _nav_and_dd(w_all)
    nav_wg, dd_wg = _nav_and_dd(w_g)
    sh_b = _rolling_sharpe(b_all, 63)
    sh_w = _rolling_sharpe(w_all, 63)
    sh_wg = _rolling_sharpe(w_g, 63)
    turn_b = 0.5 * b_tr * 100.0
    turn_w = 0.5 * w_tr * 100.0
    turn_w_ma = pd.Series(turn_w).rolling(21, min_periods=5).mean().to_numpy(dtype=np.float64)

    def _pack_kpis(g: np.ndarray, n: np.ndarray, a: np.ndarray, tr: np.ndarray, bps: float) -> dict[str, float | None]:
        def _sh(r: np.ndarray) -> float:
            sd = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
            return float(np.mean(r) / (sd + 1e-12) * math.sqrt(ANN_DAYS))

        _, dd = _nav_and_dd(a)
        sh_g = _sh(g)
        sh_n = _sh(n)
        be = (sh_g / ((sh_g - sh_n) / max(bps, 0.5))) if (bps > 0 and sh_g > 0 and sh_g > sh_n) else 0.0
        nav_end = float(np.prod(1.0 + a))
        cagr = (nav_end ** (ANN_DAYS / max(len(a), 1)) - 1.0) * 100.0 if nav_end > 0 else -100.0
        return {
            "gross_sharpe": _safe(sh_g),
            "net_sharpe": _safe(sh_n),
            "allin_sharpe": _safe(_sh(a)),
            "cagr_allin_pct": _safe(cagr),
            "mdd_allin_pct": _safe(float(abs(np.min(dd))) if len(dd) else 0.0),
            "daily_1way_pct": _safe(0.5 * float(np.mean(tr)) * 100.0),
            "breakeven_bps": _safe(be),
        }

    return {
        "mode": req.mode,
        "baseline_label": base_label,
        "whatif_label": whatif_label,
        "baseline_kpis": _pack_kpis(b_g, b_net, b_all, b_tr, 5.0),
        "whatif_kpis": _pack_kpis(w_g, w_net, w_all, w_tr, req.cost_bps),
        "dates": [d.strftime("%Y-%m-%d") for d in dates_s],
        "nav_baseline": _safe_list(nav_b, 5),
        "nav_whatif": _safe_list(nav_w, 5),
        "nav_gross_whatif": _safe_list(nav_wg, 5),
        "dd_baseline": _safe_list(dd_b, 3),
        "dd_whatif": _safe_list(dd_w, 3),
        "dd_gross_whatif": _safe_list(dd_wg, 3),
        "sharpe_baseline": _safe_list(sh_b, 3),
        "sharpe_whatif": _safe_list(sh_w, 3),
        "sharpe_gross_whatif": _safe_list(sh_wg, 3),
        "turn_baseline": _safe_list(turn_b, 3),
        "turn_whatif": _safe_list(turn_w, 3),
        "turn_whatif_roll21": _safe_list(turn_w_ma, 3),
    }
