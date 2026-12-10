"""FastAPI read-only application for the QuantAlphaMLOps Web Research Workbench."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from web.backend.analytics import (
    build_day_box_3d,
    build_lab_timeseries,
    build_leaderboard,
    compute_gate_alpha_regimes,
    compute_rank_paths,
    compute_risk_attribution,
    compute_signal_diagnostics,
    compute_sleeves_tranches,
    run_sandbox_simulation,
)
from web.backend.peer_influence import compute_peer_influence
from web.backend.playground import get_playground_catalog, run_playground
from web.backend.schemas import PlaygroundRequest, SandboxRequest
from web.backend.sources import SourceRegistry, get_registry
from web.backend.warehouse import WarehouseReader, get_warehouse


def _safe(v: Any, digits: int = 5) -> float | None:
    if v is None:
        return None
    f = float(v)
    return None if (math.isnan(f) or math.isinf(f)) else round(f, digits)


def create_app(
    warehouse: WarehouseReader | None = None,
    registry: SourceRegistry | None = None,
) -> FastAPI:
    app = FastAPI(
        title="QuantAlphaMLOps Research Workbench API",
        version="0.1.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    def _wh() -> WarehouseReader:
        return warehouse or get_warehouse()

    def _reg() -> SourceRegistry:
        return registry or get_registry()

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        wh = _wh()
        reg = _reg()
        return {
            "status": "ok",
            "warehouse": str(wh.path),
            "warehouse_exists": wh.path.exists(),
            "sources": len(reg.list_sources()),
        }

    @app.get("/api/sources")
    def list_sources() -> dict[str, Any]:
        reg = _reg()
        return {"sources": reg.list_sources()}

    @app.get("/api/stocks/search")
    def search_stocks(q: str = "", limit: int = Query(default=30, ge=1, le=200)) -> dict[str, Any]:
        return {"items": _wh().search_securities(q=q, limit=limit)}

    @app.get("/api/stocks/{security_id}/chart")
    def stock_chart(
        security_id: int,
        source: str | None = None,
        role: str = "raw_t1",
        sleeve: str | None = None,
        start: str | None = None,
        end: str | None = None,
        adjusted: bool = True,
    ) -> dict[str, Any]:
        wh = _wh()
        reg = _reg()
        df = wh.get_stock_ohlcv(security_id, start=start, end=end, adjusted=adjusted)
        if df.empty:
            raise HTTPException(status_code=404, detail=f"No price rows for security_id={security_id}")

        meta = wh.get_security_map().get(security_id, {"security_id": security_id, "ticker": str(security_id)})
        history = wh.get_ticker_history(security_id)

        # Merge model score + cross-sectional rank percentile if source available
        score_map: dict[pd.Timestamp, tuple[float | None, float | None]] = {}
        weight_map: dict[pd.Timestamp, float] = {}
        try:
            src = reg.get(source)
            pred = src.load_predictions(role)
            # Filter dates to this stock's date range before computing rank percentile
            min_d, max_d = df["date"].min().date(), df["date"].max().date()
            sub_pred = pred.filter((pl.col("date") >= min_d) & (pl.col("date") <= max_d))
            stock_dates = sub_pred.filter(pl.col("security_id") == security_id).select("date")
            if not stock_dates.is_empty():
                ranked = (
                    sub_pred.join(stock_dates, on="date", how="semi")
                    .with_columns(
                        pl.col("score").rank(method="average", descending=True).over("date").alias("pr"),
                        pl.len().over("date").alias("n"),
                    )
                    .filter(pl.col("security_id") == security_id)
                    .with_columns((100.0 * (1.0 - (pl.col("pr") - 1.0) / pl.max_horizontal(pl.col("n") - 1, pl.lit(1)))).alias("pct"))
                )
                for r in ranked.to_dicts():
                    score_map[pd.Timestamp(r["date"])] = (_safe(r["score"], 4), _safe(r["pct"], 2))

            active_sleeve = sleeve or (src.sleeve_names[0] if src.sleeve_names else None)
            if active_sleeve:
                w_df = src.load_sleeve_weights(active_sleeve)
                if w_df is not None and not w_df.is_empty():
                    ws = w_df.filter(
                        (pl.col("security_id") == security_id)
                        & (pl.col("date") >= min_d)
                        & (pl.col("date") <= max_d)
                    )
                    for r in ws.to_dicts():
                        weight_map[pd.Timestamp(r["date"])] = float(r["weight"]) * 100.0
        except KeyError:
            pass

        candles: list[dict[str, Any]] = []
        pcts: list[float] = []
        for r in df.itertuples(index=False):
            ts = pd.Timestamp(r.date)
            sc, pct = score_map.get(ts, (None, None))
            if pct is not None:
                pcts.append(pct)
            candles.append(
                {
                    "time": ts.strftime("%Y-%m-%d"),
                    "open": _safe(r.open, 4),
                    "high": _safe(r.high, 4),
                    "low": _safe(r.low, 4),
                    "close": _safe(r.close, 4),
                    "volume": _safe(r.volume, 0),
                    "sma5": _safe(r.sma_5, 4),
                    "sma20": _safe(r.sma_20, 4),
                    "sma60": _safe(r.sma_60, 4),
                    "score": sc,
                    "rank_pct": pct,
                    "weight_pct": _safe(weight_map.get(ts), 4),
                }
            )

        ret_arr = df["ret_total"].dropna().to_numpy(dtype=np.float64)
        period_ret = ((float(df["close"].iloc[-1]) / float(df["close"].iloc[0]) - 1.0) * 100.0) if float(df["close"].iloc[0]) > 0 else 0.0
        ann_vol = float(np.std(ret_arr, ddof=1) * math.sqrt(252.0) * 100.0) if len(ret_arr) > 1 else 0.0
        adv20_last = _safe(df["adv_20"].dropna().iloc[-1] / 1e6, 2) if df["adv_20"].notna().any() else None
        pct_arr = np.asarray(pcts, dtype=np.float64)

        return {
            "meta": meta,
            "ticker_history": history,
            "adjusted": adjusted,
            "stats": {
                "n_bars": len(candles),
                "last_close": _safe(df["close"].iloc[-1], 2),
                "period_return_pct": _safe(period_ret, 2),
                "ann_vol_pct": _safe(ann_vol, 2),
                "adv20_musd": adv20_last,
                "mean_rank_pct": _safe(float(np.mean(pct_arr)), 1) if len(pct_arr) else None,
                "top10_days": int(np.sum(pct_arr >= 90.0)) if len(pct_arr) else 0,
                "bot10_days": int(np.sum(pct_arr <= 10.0)) if len(pct_arr) else 0,
            },
            "bars": candles,
        }

    @app.get("/api/lab/leaderboard")
    def lab_leaderboard(source: str | None = None) -> dict[str, Any]:
        try:
            src = _reg().get(source)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))
        return {"source": src.id, "rows": build_leaderboard(src)}

    @app.get("/api/lab/timeseries")
    def lab_timeseries(
        source: str | None = None,
        sleeve: str | None = None,
        role: str = "raw_t1",
        window: str = "63",
    ) -> dict[str, Any]:
        try:
            src = _reg().get(source)
            sl = sleeve or (src.sleeve_names[0] if src.sleeve_names else None)
            if not sl:
                raise HTTPException(status_code=404, detail="No sleeves available in source")
            win_val: int | str = "expanding" if window == "expanding" else max(10, min(504, int(window)))
            return build_lab_timeseries(src, sl, role, _wh(), window=win_val)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))

    @app.get("/api/rankings/paths")
    def rankings_paths(
        source: str | None = None,
        role: str = "raw_t1",
        sleeve: str | None = None,
        start: str | None = None,
        end: str | None = None,
        days: int = Query(default=63, ge=5, le=504),
        mode: str = "top_bot",
        top_k: int = Query(default=6, ge=1, le=20),
        bot_k: int = Query(default=6, ge=0, le=20),
        ids: str | None = None,
    ) -> dict[str, Any]:
        try:
            src = _reg().get(source)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))
        id_list = [int(x) for x in ids.split(",") if x.strip().isdigit()] if ids else None
        return compute_rank_paths(
            src, role, sleeve, _wh(),
            start=start, end=end, days=days, mode=mode, top_k=top_k, bot_k=bot_k, ids=id_list,
        )

    @app.get("/api/box3d")
    def box3d(
        source: str | None = None,
        role: str = "raw_t1",
        sleeve: str | None = None,
        date: str | None = None,
        top_k: int = Query(default=10, ge=0, le=25),
        bot_k: int = Query(default=10, ge=0, le=25),
        lookback: int = Query(default=60, ge=10, le=120),
        horizon: int = Query(default=5, ge=1, le=20),
        pin_ids: str | None = None,
        exclude_ids: str | None = None,
        custom_only: bool = False,
    ) -> dict[str, Any]:
        try:
            src = _reg().get(source)
            pins = [int(x) for x in pin_ids.split(",") if x.strip().isdigit()] if pin_ids else None
            excls = [int(x) for x in exclude_ids.split(",") if x.strip().isdigit()] if exclude_ids else None
            return build_day_box_3d(
                src, role, sleeve, _wh(),
                target_date=date, top_k=top_k, bot_k=bot_k, lookback=lookback, horizon=horizon,
                pin_ids=pins, exclude_ids=excls, custom_only=custom_only,
            )
        except (KeyError, ValueError) as e:
            raise HTTPException(status_code=404, detail=str(e))

    @app.get("/api/sleeves/tranches")
    def sleeves_tranches(source: str | None = None, role: str = "raw_t1") -> dict[str, Any]:
        try:
            src = _reg().get(source)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))
        return compute_sleeves_tranches(src, role, _wh())

    @app.get("/api/diagnostics/signal")
    def diagnostics_signal(source: str | None = None, role: str = "raw_t1") -> dict[str, Any]:
        try:
            src = _reg().get(source)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))
        return compute_signal_diagnostics(src, role)

    @app.get("/api/diagnostics/gate-alpha")
    def diagnostics_gate_alpha(
        source: str | None = None,
        role: str = "raw_t1",
        compare_roles: bool = True,
    ) -> dict[str, Any]:
        try:
            src = _reg().get(source)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))
        return compute_gate_alpha_regimes(src, role, _wh(), compare_roles=compare_roles)

    @app.get("/api/diagnostics/peer-influence")
    def diagnostics_peer_influence(
        source: str | None = None,
        role: str = "raw_t1",
        security_id: int = Query(default=14593),
        start: str | None = None,
        end: str | None = None,
        days: int | None = Query(default=252, ge=5, le=5000),
        regime: str = "All",
        top_k: int = Query(default=12, ge=3, le=20),
        hide_hubs: bool = False,
        hub_top_n: int = Query(default=20, ge=5, le=100),
    ) -> dict[str, Any]:
        try:
            src = _reg().get(source)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))
        return compute_peer_influence(
            src,
            role,
            security_id,
            _wh(),
            _reg(),
            start=start,
            end=end,
            days=days,
            regime=regime,
            top_k=top_k,
            hide_hubs=hide_hubs,
            hub_top_n=hub_top_n,
        )

    @app.get("/api/attribution/risk")
    def attribution_risk(source: str | None = None) -> dict[str, Any]:
        try:
            src = _reg().get(source)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e))
        return compute_risk_attribution(src)

    @app.post("/api/sandbox/simulate")
    def sandbox_simulate(req: SandboxRequest) -> dict[str, Any]:
        try:
            src = _reg().get(req.source)
            return run_sandbox_simulation(src, req, _wh())
        except (KeyError, ValueError) as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.get("/api/playground/catalog")
    def playground_catalog() -> dict[str, Any]:
        return get_playground_catalog(_reg())

    @app.post("/api/playground/run")
    def playground_run(req: PlaygroundRequest) -> dict[str, Any]:
        try:
            return run_playground(req, _reg(), _wh())
        except (KeyError, ValueError) as e:
            raise HTTPException(status_code=400, detail=str(e))

    return app


app = create_app()
