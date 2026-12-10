"""Interactive Strategy Playground engine reusing qam's causal allocation, construction, and simulator."""
from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any

import numpy as np
import pandas as pd

from qam.portfolio.allocation import (
    bayes_stein_mu,
    causal_wf_schedule,
    cov_corr_shrink,
    ledoit_wolf_cov,
    solve_erc,
    solve_inv_vol,
    solve_max_sharpe,
    solve_mean_cvar_lp,
    solve_min_var,
    solve_regularized_return_risk,
    static_schedule,
)
from qam.portfolio.construction import (
    apply_l1_no_trade_band,
    apply_overlapping_hold,
    apply_partial_rebalance,
    apply_portfolio_constraints,
    apply_turnover_throttle,
    consolidate_positions,
    strat_rank_raw,
    strat_top10_buf,
    strat_top10_raw,
)
from qam.portfolio.simulator import ANN_DAYS, _backtest
from web.backend.analytics import (
    _get_dense_return_panel,
    _nav_and_dd,
    _rolling_sharpe,
    _safe,
    _safe_list,
    _weights_to_dense,
)
from web.backend.schemas import AllocationSpec, OverlaySpec, PlaygroundMemberSpec, PlaygroundRequest
from web.backend.sources import SourceRegistry
from web.backend.warehouse import WarehouseReader

# Bounded float32 LRU cache (~24 MB per dense book -> <= ~380 MB RAM cap)
MAX_CACHED_BOOKS = 16
_BOOK_LRU: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()
_SCORE_LRU: OrderedDict[tuple[str, str, int], pd.DataFrame] = OrderedDict()
MAX_CACHED_SCORES = 8


def clear_playground_caches() -> None:
    _BOOK_LRU.clear()
    _SCORE_LRU.clear()


def _lru_get(cache: OrderedDict[Any, Any], key: Any) -> Any | None:
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    return None


def _lru_put(cache: OrderedDict[Any, Any], key: Any, val: Any, max_size: int) -> None:
    cache[key] = val
    cache.move_to_end(key)
    while len(cache) > max_size:
        cache.popitem(last=False)


def _get_score_panel(
    source_id: str,
    role: str,
    dates: pd.DatetimeIndex,
    sec_ids: np.ndarray,
    registry: SourceRegistry,
) -> pd.DataFrame:
    key = (source_id, role, len(dates) * 100_003 + len(sec_ids))
    cached = _lru_get(_SCORE_LRU, key)
    if cached is not None:
        return cached
    src = registry.get(source_id)
    pred = src.load_predictions(role)
    pdf = pred.select(["date", "security_id", "score"]).to_pandas()
    pdf["date"] = pd.to_datetime(pdf["date"])
    sc_df = pdf.pivot(index="date", columns="security_id", values="score").reindex(index=dates, columns=sec_ids)
    _lru_put(_SCORE_LRU, key, sc_df, MAX_CACHED_SCORES)
    return sc_df


def _apply_rule(
    sc_df: pd.DataFrame,
    ret_df: pd.DataFrame,
    member: PlaygroundMemberSpec,
) -> np.ndarray:
    if member.rule == "rank_RAW":
        w_df = strat_rank_raw(sc_df)
    elif member.rule == "top10_RAW":
        w_df = strat_top10_raw(sc_df, q=member.top_q)
    elif member.rule == "top10_Buf10_20":
        q_out = max(member.buf_exit_q, member.top_q + 0.02)
        w_df = strat_top10_buf(sc_df, None, q_in=member.top_q, q_out=min(q_out, 0.48))
    else:
        # top10_HOLD5 (configurable hold_days & top_q)
        w_raw = strat_top10_raw(sc_df, q=member.top_q)
        w_df = apply_overlapping_hold(w_raw, ret_df, hold_days=member.hold_days)
    return w_df.to_numpy(dtype=np.float32)


def _member_cache_key(member: PlaygroundMemberSpec, grid_sig: tuple[int, int, str, str]) -> tuple[Any, ...]:
    if member.kind == "weight_sleeve":
        return ("w", member.source, member.sleeve, grid_sig)
    if member.kind == "rule_sleeve":
        return ("r", member.source, member.role, member.rule, member.top_q, member.buf_exit_q, member.hold_days, grid_sig)
    roles_sig = tuple((br.source, br.role, round(br.weight, 4)) for br in member.blend_roles)
    return ("b", member.norm, roles_sig, member.rule, member.top_q, member.buf_exit_q, member.hold_days, grid_sig)


def _resolve_member_book(
    member: PlaygroundMemberSpec,
    dates: pd.DatetimeIndex,
    sec_ids: np.ndarray,
    ret_df: pd.DataFrame,
    registry: SourceRegistry,
) -> np.ndarray:
    """Resolve any member (weight_sleeve, rule_sleeve, or Method B score_blend) to dense float64 [T x N]."""
    grid_sig = (len(dates), len(sec_ids), dates[0].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d"))
    ckey = _member_cache_key(member, grid_sig)
    cached = _lru_get(_BOOK_LRU, ckey)
    if cached is not None:
        return cached.astype(np.float64, copy=False)

    if member.kind == "weight_sleeve":
        if not member.sleeve:
            raise ValueError(f"Member '{member.id}' requires a sleeve name")
        src = registry.get(member.source)
        w_df = src.load_sleeve_weights(member.sleeve)
        if w_df is None or w_df.is_empty():
            raise ValueError(f"Sleeve '{member.sleeve}' has no weights in source '{member.source}'")
        W32 = _weights_to_dense(w_df, dates, sec_ids).astype(np.float32)
    elif member.kind == "rule_sleeve":
        sc_df = _get_score_panel(member.source, member.role, dates, sec_ids, registry)
        W32 = _apply_rule(sc_df, ret_df, member)
    else:
        # score_blend (Method B): cross-sectionally normalize each role score, then weighted blend
        blend_roles = [br for br in member.blend_roles if br.weight > 0]
        if not blend_roles:
            raise ValueError(f"Score blend '{member.id}' needs at least one role with weight > 0")
        w_sum = sum(br.weight for br in blend_roles)
        blended: np.ndarray | None = None
        valid_any: np.ndarray | None = None
        for br in blend_roles:
            sc_df = _get_score_panel(br.source, br.role, dates, sec_ids, registry)
            if member.norm == "rank":
                norm_arr = (sc_df.rank(axis=1, pct=True) - 0.5).to_numpy(dtype=np.float64)
            else:
                mu = sc_df.mean(axis=1)
                sd = sc_df.std(axis=1, ddof=0).replace(0.0, np.nan)
                norm_arr = sc_df.sub(mu, axis=0).div(sd, axis=0).to_numpy(dtype=np.float64)
            fin = np.isfinite(norm_arr)
            part = np.where(fin, norm_arr, 0.0) * (br.weight / w_sum)
            if blended is None:
                blended = part
                valid_any = fin
            else:
                blended = blended + part
                valid_any = valid_any | fin
        assert blended is not None and valid_any is not None
        blend_df = pd.DataFrame(np.where(valid_any, blended, np.nan), index=dates, columns=sec_ids)
        W32 = _apply_rule(blend_df, ret_df, member)

    _lru_put(_BOOK_LRU, ckey, W32, MAX_CACHED_BOOKS)
    return W32.astype(np.float64, copy=False)


def build_allocation_schedule(
    ret_net_df: pd.DataFrame,
    dates: pd.DatetimeIndex,
    members: list[PlaygroundMemberSpec],
    alloc: AllocationSpec,
) -> pd.DataFrame:
    """Strictly causal allocation schedule reusing qam.portfolio.allocation solvers directly."""
    cols = list(ret_net_df.columns)
    N = len(cols)
    if N == 1:
        return static_schedule(dates, {cols[0]: 1.0})

    if alloc.method == "static_ew":
        return static_schedule(dates, {c: 1.0 / N for c in cols})

    if alloc.method == "static_custom":
        raw = [max(0.0, float(m.static_weight)) for m in members]
        tot = sum(raw)
        ws = [w / tot for w in raw] if tot > 1e-12 else [1.0 / N] * N
        return static_schedule(dates, dict(zip(cols, ws, strict=True)))

    # Clamp w_max >= 1/N so bounded simplex projection is always feasible
    w_max = max(alloc.w_max, 1.0 / N + 1e-6)
    cov_fn = ledoit_wolf_cov if alloc.cov_estimator == "ledoit_wolf" else (lambda X: cov_corr_shrink(X, 0.30))

    if alloc.method == "inv_vol":
        solve_fn = lambda X, w_curr, t: solve_inv_vol(X, w_max=w_max)
    elif alloc.method == "erc":
        solve_fn = lambda X, w_curr, t: solve_erc(cov_fn(X), w_max=w_max)
    elif alloc.method == "min_var":
        solve_fn = lambda X, w_curr, t: solve_min_var(cov_fn(X), w_max=w_max, l2_reg=alloc.l2_reg)
    elif alloc.method == "max_sharpe":
        def solve_fn(X: np.ndarray, w_curr: np.ndarray, t: int) -> np.ndarray:
            S = cov_fn(X)
            return solve_max_sharpe(bayes_stein_mu(X, S), S, w_max=w_max)
    elif alloc.method == "mean_cvar":
        def solve_fn(X: np.ndarray, w_curr: np.ndarray, t: int) -> np.ndarray:
            Xw = X[-504:]
            S = cov_fn(Xw)
            return solve_mean_cvar_lp(Xw, bayes_stein_mu(Xw, S), w_max=w_max)
    else:  # reg_ret_risk
        def solve_fn(X: np.ndarray, w_curr: np.ndarray, t: int) -> np.ndarray:
            S = cov_fn(X)
            return solve_regularized_return_risk(bayes_stein_mu(X, S), S, w_curr, w_max=w_max)

    roll_win = None if alloc.window_mode == "expanding" else alloc.roll_window
    warmup = min(alloc.warmup, max(20, len(dates) - 10))
    return causal_wf_schedule(
        ret_net_df,
        dates,
        solve_fn,
        rebal_freq=alloc.rebal_freq,
        warmup=warmup,
        purge=alloc.purge,
        roll_window=roll_win,
        ema_alpha=alloc.ema_alpha,
        hyst_tau=alloc.hyst_tau,
    )


def apply_causal_overlays(
    W_in: np.ndarray,
    r1_np: np.ndarray,
    overlay: OverlaySpec,
) -> np.ndarray:
    """Apply strictly lagged (t-1) Method G risk scales + qam execution smoothers & constraints."""
    W = np.nan_to_num(W_in.astype(np.float64), nan=0.0)
    T = W.shape[0]

    # 1. Strictly lagged (t-1) Method G Vol Target & Drawdown Brake
    if overlay.vol_target_enabled or overlay.dd_brake_enabled:
        p = np.einsum("ti,ti->t", W, r1_np)
        scale = np.ones(T, dtype=np.float64)

        if overlay.vol_target_enabled:
            p_s = pd.Series(p)
            v20 = (p_s.rolling(20, min_periods=10).std(ddof=1) * math.sqrt(ANN_DAYS)).shift(1).to_numpy()
            v63 = (p_s.rolling(63, min_periods=20).std(ddof=1) * math.sqrt(ANN_DAYS)).shift(1).to_numpy()
            v_hat = np.where(
                np.isfinite(v20) & np.isfinite(v63),
                np.maximum(v20, 0.5 * v20 + 0.5 * v63),
                np.where(np.isfinite(v20), v20, 0.10),
            )
            s_vol = np.clip((overlay.target_vol_pct / 100.0) / np.maximum(v_hat, 0.025), 0.35, 1.35)
            s_vol[: min(25, T)] = 1.0
            scale *= s_vol

        if overlay.dd_brake_enabled:
            p_clip = np.clip(p, -0.5, 1.0)
            nav = np.cumprod(1.0 + p_clip)
            peak = np.maximum.accumulate(np.maximum(nav, 1e-12))
            dd_curr = 1.0 - nav / peak  # >= 0
            dd_lag = np.zeros(T, dtype=np.float64)
            dd_lag[1:] = dd_curr[:-1]
            dd_start = overlay.dd_start_pct / 100.0
            s_dd = np.clip(1.0 - np.maximum(dd_lag - dd_start, 0.0) / 0.085, 0.45, 1.0)
            scale *= s_dd

        W = W * scale[:, None]

    # 2. Execution smoother around drifted book (reuses qam.portfolio.construction)
    if overlay.exec_mode == "l1_band":
        W = apply_l1_no_trade_band(W, r1_np, band=overlay.band_bps / 1e4, max_gross=overlay.max_gross)
    elif overlay.exec_mode == "partial_rebal":
        W = apply_partial_rebalance(W, r1_np, gamma=overlay.partial_gamma, max_gross=overlay.max_gross)
    elif overlay.exec_mode == "turnover_throttle":
        W = apply_turnover_throttle(W, r1_np, max_daily_1way=overlay.max_daily_1way_pct / 100.0)

    # 3. Single-name clip & gross cap
    W = apply_portfolio_constraints(
        W,
        max_single_w=overlay.max_single_w_pct / 100.0,
        max_gross=overlay.max_gross,
    )
    return W


def _pack_playground_kpis(
    g: np.ndarray,
    n_custom: np.ndarray,
    a_custom: np.ndarray,
    tr: np.ndarray,
    eff_n: np.ndarray,
    cost_bps: float,
) -> dict[str, float | None]:
    def _sh(r: np.ndarray) -> float:
        sd = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
        return float(np.mean(r) / (sd + 1e-12) * math.sqrt(ANN_DAYS))

    n2 = g - tr * (2.0 / 1e4)
    n5 = g - tr * (5.0 / 1e4)
    sh_g = _sh(g)
    sh_n = _sh(n_custom)
    sh_n5 = _sh(n5)
    _, dd = _nav_and_dd(n_custom)
    nav_end = float(np.prod(1.0 + n_custom))
    cagr = (nav_end ** (ANN_DAYS / max(len(n_custom), 1)) - 1.0) * 100.0 if nav_end > 0 else -100.0
    ann_vol = float(np.std(n_custom, ddof=1) * math.sqrt(ANN_DAYS) * 100.0) if len(n_custom) > 1 else 0.0
    be = (sh_g / ((sh_g - sh_n5) / 5.0)) if (sh_g > 0 and sh_g > sh_n5) else 0.0
    return {
        "gross_sharpe": _safe(sh_g),
        "net2_sharpe": _safe(_sh(n2)),
        "net5_sharpe": _safe(sh_n5),
        "net_custom_sharpe": _safe(sh_n),
        "allin_sharpe": _safe(_sh(a_custom)),
        "cagr_pct": _safe(cagr),
        "ann_vol_pct": _safe(ann_vol),
        "mdd_pct": _safe(float(abs(np.min(dd))) if len(dd) else 0.0),
        "daily_1way_pct": _safe(0.5 * float(np.mean(tr)) * 100.0),
        "breakeven_bps": _safe(be),
        "eff_n": _safe(float(np.mean(eff_n)) if len(eff_n) else 0.0),
    }


def _member_display_name(m: PlaygroundMemberSpec) -> str:
    if m.label:
        return m.label
    if m.kind == "weight_sleeve":
        return f"{m.source}:{m.sleeve}"
    if m.kind == "rule_sleeve":
        return f"{m.role}__{m.rule}"
    r_tag = "+".join(br.role for br in m.blend_roles if br.weight > 0)
    return f"Blend({m.norm}:{r_tag})__{m.rule}"


def get_playground_catalog(registry: SourceRegistry) -> dict[str, Any]:
    sources_meta = registry.list_sources()
    presets: list[dict[str, Any]] = []

    weight_sources = [
        (s, [sl["name"] for sl in s["sleeves"] if sl["has_weights"]])
        for s in sources_meta
        if any(sl["has_weights"] for sl in s["sleeves"])
    ]
    role_sources = [s for s in sources_meta if s["roles"]]

    # Preset 1: Core Weight-Sleeve ERC from first weight-backed source with >= 2 sleeves
    for s, sls in weight_sources:
        if len(sls) >= 2:
            picks = sls[:4]
            presets.append(
                {
                    "id": "core_weight_erc",
                    "name": f"{s['id']} Core ERC ({len(picks)} sleeves)",
                    "description": f"Causal Ledoit-Wolf ERC over {len(picks)} weight-backed sleeves from {s['id']}.",
                    "payload": {
                        "name": f"{s['id']} Core ERC",
                        "base_source": s["id"],
                        "members": [
                            {"id": f"m{i}", "label": sl, "kind": "weight_sleeve", "source": s["id"], "sleeve": sl, "static_weight": 1.0}
                            for i, sl in enumerate(picks)
                        ],
                        "allocation": {"method": "erc", "cov_estimator": "ledoit_wolf", "window_mode": "expanding", "rebal_freq": 21, "warmup": 252, "purge": 6, "w_max": 0.45, "ema_alpha": 0.5, "hyst_tau": 0.0},
                        "overlay": {"exec_mode": "none", "max_single_w_pct": 5.0, "max_gross": 2.0, "vol_target_enabled": False, "dd_brake_enabled": False},
                        "cost_bps": 5.0,
                        "oos_only": True,
                    },
                }
            )
            break

    # Preset 2: Cross-Source ERC when >= 2 sources have weight-backed sleeves
    if len(weight_sources) >= 2:
        (s1, sl1), (s2, sl2) = weight_sources[0], weight_sources[1]
        p1, p2 = sl1[:2], sl2[:2]
        presets.append(
            {
                "id": "cross_source_erc",
                "name": f"Cross-Source {s1['id']} + {s2['id']} ERC",
                "description": f"Blends weight-backed sleeves across {s1['id']} and {s2['id']} via causal ERC.",
                "payload": {
                    "name": f"{s1['id']} + {s2['id']} ERC",
                    "base_source": s1["id"],
                    "members": [
                        *[{"id": f"s1_{i}", "label": f"{s1['id']}:{sl}", "kind": "weight_sleeve", "source": s1["id"], "sleeve": sl, "static_weight": 1.0} for i, sl in enumerate(p1)],
                        *[{"id": f"s2_{i}", "label": f"{s2['id']}:{sl}", "kind": "weight_sleeve", "source": s2["id"], "sleeve": sl, "static_weight": 1.0} for i, sl in enumerate(p2)],
                    ],
                    "allocation": {"method": "erc", "cov_estimator": "ledoit_wolf", "window_mode": "expanding", "rebal_freq": 21, "warmup": 252, "purge": 6, "w_max": 0.45, "ema_alpha": 0.5, "hyst_tau": 0.015},
                    "overlay": {"exec_mode": "none", "max_single_w_pct": 5.0, "max_gross": 2.0, "vol_target_enabled": False, "dd_brake_enabled": False},
                    "cost_bps": 5.0,
                    "oos_only": True,
                },
            }
        )

    # Preset 3 & 4: Multi-Role Rule Ensemble & Method B Score Blend (dynamic from richest role source)
    multi_role_srcs = sorted(role_sources, key=lambda x: len(x["roles"]), reverse=True)
    if multi_role_srcs:
        rs = multi_role_srcs[0]
        roles = rs["roles"]
        if len(roles) >= 2:
            rule_members = [
                {
                    "id": f"r{i}",
                    "label": f"{r}__{'Buf10_20' if i % 2 == 1 else 'HOLD5'}",
                    "kind": "rule_sleeve",
                    "source": rs["id"],
                    "role": r,
                    "rule": "top10_Buf10_20" if i % 2 == 1 else "top10_HOLD5",
                    "top_q": 0.10,
                    **({"buf_exit_q": 0.20} if i % 2 == 1 else {"hold_days": 5}),
                    "static_weight": 1.0,
                }
                for i, r in enumerate(roles[:4])
            ]
            presets.append(
                {
                    "id": "multi_role_rules",
                    "name": f"Multi-Role Rules ({rs['id']})",
                    "description": f"On-the-fly HOLD5 & Buf10_20 rules across {', '.join(roles[:4])} with L1 No-Trade Band.",
                    "payload": {
                        "name": f"{rs['id']} Multi-Role Rules + NTB",
                        "base_source": rs["id"],
                        "members": rule_members,
                        "allocation": {"method": "erc", "cov_estimator": "corr_shrink", "window_mode": "rolling", "roll_window": 126, "rebal_freq": 21, "warmup": 252, "purge": 6, "w_max": 0.50, "ema_alpha": 0.5, "hyst_tau": 0.015},
                        "overlay": {"exec_mode": "l1_band", "band_bps": 10.0, "max_single_w_pct": 3.5, "max_gross": 1.8, "vol_target_enabled": True, "target_vol_pct": 9.0, "dd_brake_enabled": True, "dd_start_pct": 3.5},
                        "cost_bps": 5.0,
                        "oos_only": True,
                    },
                }
            )

            blend_roles = [{"source": rs["id"], "role": r, "weight": 1.0} for r in roles[:4]]
            presets.append(
                {
                    "id": "method_b_blend",
                    "name": f"Method B {len(blend_roles)}-Role Score Blend ({rs['id']})",
                    "description": f"Cross-sectional rank & zscore blend of {', '.join(roles[:4])} before HOLD5 / Buf10_20.",
                    "payload": {
                        "name": f"{rs['id']} Score Blend",
                        "base_source": rs["id"],
                        "members": [
                            {
                                "id": "b1",
                                "label": f"RankEW_{len(blend_roles)}R_HOLD5",
                                "kind": "score_blend",
                                "source": rs["id"],
                                "norm": "rank",
                                "blend_roles": blend_roles,
                                "rule": "top10_HOLD5",
                                "top_q": 0.10,
                                "hold_days": 5,
                                "static_weight": 1.0,
                            },
                            {
                                "id": "b2",
                                "label": f"ZScore_{len(blend_roles)}R_Buf",
                                "kind": "score_blend",
                                "source": rs["id"],
                                "norm": "zscore",
                                "blend_roles": blend_roles,
                                "rule": "top10_Buf10_20",
                                "top_q": 0.10,
                                "buf_exit_q": 0.20,
                                "static_weight": 1.0,
                            },
                        ],
                        "allocation": {"method": "erc", "cov_estimator": "ledoit_wolf", "window_mode": "expanding", "rebal_freq": 21, "warmup": 252, "purge": 6, "w_max": 0.65, "ema_alpha": 0.5, "hyst_tau": 0.0},
                        "overlay": {"exec_mode": "none", "max_single_w_pct": 5.0, "max_gross": 2.0, "vol_target_enabled": False, "dd_brake_enabled": False},
                        "cost_bps": 5.0,
                        "oos_only": True,
                    },
                }
            )

    return {
        "sources": sources_meta,
        "rules": ["rank_RAW", "top10_RAW", "top10_Buf10_20", "top10_HOLD5"],
        "allocators": [
            {"id": "static_ew", "label": "Equal Weight"},
            {"id": "static_custom", "label": "Static Custom"},
            {"id": "inv_vol", "label": "InvVol (WF)"},
            {"id": "erc", "label": "ERC (WF)"},
            {"id": "min_var", "label": "MinVar (WF)"},
            {"id": "max_sharpe", "label": "MaxSharpe BS"},
            {"id": "mean_cvar", "label": "Mean-CVaR LP"},
            {"id": "reg_ret_risk", "label": "RegRetRisk"},
        ],
        "presets": presets,
    }


def run_playground(
    req: PlaygroundRequest,
    registry: SourceRegistry,
    warehouse: WarehouseReader,
) -> dict[str, Any]:
    """Execute a custom multi-strategy ensemble recipe end-to-end with qam's exact backtest engine."""
    base_src = registry.get(req.base_source)
    dates, sec_ids, ret_np, rf_np = _get_dense_return_panel(base_src, warehouse)
    ret_df = pd.DataFrame(ret_np, index=dates, columns=sec_ids, copy=False)

    # 1. Build/fetch dense [T x N] book for each pool member & simulate standalone constituent returns
    cand_weights: dict[str, np.ndarray] = {}
    cand_net: dict[str, np.ndarray] = {}
    cand_allin: dict[str, np.ndarray] = {}
    cand_gross: dict[str, np.ndarray] = {}
    cand_traded: dict[str, np.ndarray] = {}
    cand_eff_n: dict[str, np.ndarray] = {}
    labels: dict[str, str] = {}

    adv_arr = np.full_like(ret_np, 50_000_000.0) if req.use_impact else None
    sig_arr = np.full_like(ret_np, 0.02) if req.use_impact else None

    for idx, m in enumerate(req.members):
        col_id = m.id or f"m_{idx}"
        if col_id in cand_weights:
            col_id = f"{col_id}_{idx}"
        W_m = _resolve_member_book(m, dates, sec_ids, ret_df, registry)
        bt_m = _backtest(
            W_m, ret_np, dates,
            cost_bps=req.cost_bps, adv20_np=adv_arr, sigma_np=sig_arr, rf_np=rf_np,
            book_size=req.book_size, short_borrow_ann=req.borrow_ann, impact_eta=req.impact_eta,
            inception_zero_trade=False,
        )
        cand_weights[col_id] = W_m
        cand_gross[col_id] = bt_m["gross"].to_numpy(dtype=np.float64)
        cand_net[col_id] = bt_m["net"].to_numpy(dtype=np.float64)
        cand_allin[col_id] = bt_m["net_allin"].to_numpy(dtype=np.float64)
        cand_traded[col_id] = bt_m["traded"].to_numpy(dtype=np.float64)
        cand_eff_n[col_id] = bt_m["eff_n"].to_numpy(dtype=np.float64)
        labels[col_id] = _member_display_name(m)

    col_ids = list(cand_weights.keys())
    ret_net_df = pd.DataFrame(cand_net, index=dates, columns=col_ids)

    # 2. Compute strictly causal allocation schedule a_{k,t}
    sched = build_allocation_schedule(ret_net_df, dates, req.members, req.allocation)

    # 3. Position-level consolidation (internal netting) + overlays
    W_raw_ens = consolidate_positions(sched, cand_weights)
    W_ens = apply_causal_overlays(W_raw_ens, ret_np, req.overlay)

    bt_ens = _backtest(
        W_ens, ret_np, dates,
        cost_bps=req.cost_bps, adv20_np=adv_arr, sigma_np=sig_arr, rf_np=rf_np,
        book_size=req.book_size, short_borrow_ann=req.borrow_ann, impact_eta=req.impact_eta,
        inception_zero_trade=False,
    )

    # 4. Apples-to-apples Equal-Weight Netted baseline (same pool, static 1/N, standard 5% clip only)
    sched_ew = static_schedule(dates, {c: 1.0 / len(col_ids) for c in col_ids})
    W_ew = apply_portfolio_constraints(consolidate_positions(sched_ew, cand_weights), max_single_w=0.05)
    bt_ew = _backtest(
        W_ew, ret_np, dates,
        cost_bps=req.cost_bps, adv20_np=adv_arr, sigma_np=sig_arr, rf_np=rf_np,
        book_size=req.book_size, short_borrow_ann=req.borrow_ann, impact_eta=req.impact_eta,
        inception_zero_trade=False,
    )

    # 5. Slice to OOS span (t >= warmup) if requested
    cut = min(req.allocation.warmup, max(0, len(dates) - 30)) if req.oos_only else 0
    sl = slice(cut, None)
    oos_dates = dates[sl]

    ens_g = bt_ens["gross"].to_numpy(dtype=np.float64)[sl]
    ens_n = bt_ens["net"].to_numpy(dtype=np.float64)[sl]
    ens_a = bt_ens["net_allin"].to_numpy(dtype=np.float64)[sl]
    ens_tr = bt_ens["traded"].to_numpy(dtype=np.float64)[sl]
    ens_en = bt_ens["eff_n"].to_numpy(dtype=np.float64)[sl]

    ew_g = bt_ew["gross"].to_numpy(dtype=np.float64)[sl]
    ew_n = bt_ew["net"].to_numpy(dtype=np.float64)[sl]
    ew_a = bt_ew["net_allin"].to_numpy(dtype=np.float64)[sl]
    ew_tr = bt_ew["traded"].to_numpy(dtype=np.float64)[sl]
    ew_en = bt_ew["eff_n"].to_numpy(dtype=np.float64)[sl]

    ens_kpis = _pack_playground_kpis(ens_g, ens_n, ens_a, ens_tr, ens_en, req.cost_bps)
    ew_kpis = _pack_playground_kpis(ew_g, ew_n, ew_a, ew_tr, ew_en, req.cost_bps)

    # 6. Constituent summary table, best constituent baseline, diversification ratio & internal netting proof
    sched_oos = sched.iloc[sl]
    A_oos = sched_oos.to_numpy(dtype=np.float64)
    traded_mat = np.column_stack([cand_traded[c][sl] for c in col_ids])
    unnetted_traded = np.einsum("tk,tk->t", A_oos, traded_mat)

    unnetted_1way_pct = 0.5 * float(np.mean(unnetted_traded)) * 100.0
    netted_1way_pct = 0.5 * float(np.mean(ens_tr)) * 100.0
    netting_savings_pct = (1.0 - netted_1way_pct / unnetted_1way_pct) * 100.0 if unnetted_1way_pct > 1e-9 else 0.0
    # Annualized bps saved from avoided 2-way trading at cost_bps
    bps_saved_ann = max(0.0, (unnetted_1way_pct - netted_1way_pct) / 100.0) * 2.0 * req.cost_bps * ANN_DAYS

    constituent_rows: list[dict[str, Any]] = []
    best_cid = col_ids[0]
    best_sh = -999.0
    weighted_vol_sum = 0.0

    for j, cid in enumerate(col_ids):
        m = req.members[j]
        cg = cand_gross[cid][sl]
        cn = cand_net[cid][sl]
        ca = cand_allin[cid][sl]
        ctr = cand_traded[cid][sl]
        cen = cand_eff_n[cid][sl]
        ck = _pack_playground_kpis(cg, cn, ca, ctr, cen, req.cost_bps)
        mean_a = float(np.mean(A_oos[:, j]))
        sd_c = float(np.std(cn, ddof=1)) * math.sqrt(ANN_DAYS) if len(cn) > 1 else 0.0
        weighted_vol_sum += mean_a * sd_c
        corr_ens = float(np.corrcoef(cn, ens_n)[0, 1]) if (len(cn) > 2 and np.std(cn) > 1e-12 and np.std(ens_n) > 1e-12) else None
        if (ck["net_custom_sharpe"] or -999.0) > best_sh:
            best_sh = ck["net_custom_sharpe"] or -999.0
            best_cid = cid
        constituent_rows.append(
            {
                "id": cid,
                "label": labels[cid],
                "kind": m.kind,
                "source": m.source,
                "mean_alloc_pct": _safe(mean_a * 100.0),
                "net_sharpe": ck["net_custom_sharpe"],
                "allin_sharpe": ck["allin_sharpe"],
                "mdd_pct": ck["mdd_pct"],
                "daily_1way_pct": ck["daily_1way_pct"],
                "corr_to_ens": _safe(corr_ens),
            }
        )

    ens_vol = float(np.std(ens_n, ddof=1)) * math.sqrt(ANN_DAYS) if len(ens_n) > 1 else 0.0
    div_ratio = weighted_vol_sum / ens_vol if ens_vol > 1e-12 else 1.0
    ens_kpis["diversification_ratio"] = _safe(div_ratio)

    nav_ens, dd_ens = _nav_and_dd(ens_n)
    nav_gross, dd_gross = _nav_and_dd(ens_g)
    nav_ew, dd_ew = _nav_and_dd(ew_n)
    nav_best, _ = _nav_and_dd(cand_net[best_cid][sl])
    sh63_ens = _rolling_sharpe(ens_n, 63)
    sh63_gross = _rolling_sharpe(ens_g, 63)
    sh63_ew = _rolling_sharpe(ew_n, 63)

    turn_netted_daily = 0.5 * ens_tr * 100.0
    turn_unnetted_daily = 0.5 * unnetted_traded * 100.0
    turn_netted_ma21 = pd.Series(turn_netted_daily).rolling(21, min_periods=5).mean().to_numpy(dtype=np.float64)
    turn_unnetted_ma21 = pd.Series(turn_unnetted_daily).rolling(21, min_periods=5).mean().to_numpy(dtype=np.float64)

    # Weekly-resampled schedule & internal netting series for crisp Canvas charts
    sched_wk = sched_oos.resample("W-FRI").mean().dropna(how="all")
    net_df = pd.DataFrame(
        {"unnetted": turn_unnetted_daily, "netted": turn_netted_daily},
        index=oos_dates,
    ).resample("W-FRI").mean().dropna(how="all")

    # Pairwise constituent correlation matrix
    corr_df = ret_net_df.iloc[sl].corr()
    corr_vals = [
        [j, i, round(float(corr_df.iloc[i, j]), 3)]
        for i in range(len(col_ids))
        for j in range(len(col_ids))
        if math.isfinite(float(corr_df.iloc[i, j]))
    ]

    return {
        "name": req.name,
        "allocator": req.allocation.method,
        "cost_bps": req.cost_bps,
        "oos_only": req.oos_only,
        "warmup_skipped": cut,
        "kpis": ens_kpis,
        "ew_kpis": ew_kpis,
        "best_constituent": {
            "id": best_cid,
            "label": labels[best_cid],
            "net_sharpe": _safe(best_sh),
        },
        "netting": {
            "unnetted_1way_pct": _safe(unnetted_1way_pct),
            "netted_1way_pct": _safe(netted_1way_pct),
            "netting_savings_pct": _safe(netting_savings_pct),
            "bps_saved_ann": _safe(bps_saved_ann),
        },
        "dates": [d.strftime("%Y-%m-%d") for d in oos_dates],
        "nav_ens": _safe_list(nav_ens, 5),
        "nav_gross": _safe_list(nav_gross, 5),
        "nav_ew": _safe_list(nav_ew, 5),
        "nav_best": _safe_list(nav_best, 5),
        "dd_ens": _safe_list(dd_ens, 3),
        "dd_gross": _safe_list(dd_gross, 3),
        "dd_ew": _safe_list(dd_ew, 3),
        "sharpe63_ens": _safe_list(sh63_ens, 3),
        "sharpe63_gross": _safe_list(sh63_gross, 3),
        "sharpe63_ew": _safe_list(sh63_ew, 3),
        "turn_netted": _safe_list(turn_netted_daily, 3),
        "turn_unnetted": _safe_list(turn_unnetted_daily, 3),
        "turn_netted_roll21": _safe_list(turn_netted_ma21, 3),
        "turn_unnetted_roll21": _safe_list(turn_unnetted_ma21, 3),
        "schedule": {
            "dates": [d.strftime("%Y-%m-%d") for d in sched_wk.index],
            "labels": [labels[c] for c in col_ids],
            "series": {labels[c]: _safe_list(sched_wk[c].to_numpy(dtype=np.float64) * 100.0, 2) for c in col_ids},
        },
        "netting_weekly": {
            "dates": [d.strftime("%Y-%m-%d") for d in net_df.index],
            "unnetted": _safe_list(net_df["unnetted"].to_numpy(dtype=np.float64), 2),
            "netted": _safe_list(net_df["netted"].to_numpy(dtype=np.float64), 2),
        },
        "constituents": constituent_rows,
        "corr_matrix": {
            "labels": [labels[c] for c in col_ids],
            "values": corr_vals,
        },
    }
