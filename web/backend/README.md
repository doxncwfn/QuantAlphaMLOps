# Workbench Backend (`web/backend/`)

Read-only FastAPI service exposing DuckDB OHLCV/metadata, multi-version model/portfolio artifacts, causal regime analytics, and live `qam` backtest simulation.

## Layout

| File | Responsibility |
|---|---|
| `app.py` | FastAPI router, CORS (`localhost:5173`), error handling, `/api/stocks/{id}/chart` assembly. |
| `warehouse.py` | Thread-safe `read_only=True` DuckDB queries over `silver.v_prices`, `silver.security_history`, and `silver.market_factor`; continuous split-adjusted OHLC (`adj_close / close` with OHLC monotonicity guards) and batch window queries for 3D Box. |
| `sources.py` | Unified `SourceRegistry` auto-discovering canonical `runs/portfolio/*` (`status == "done"`) plus versioned output folders (`outputs/v27_fixed/`, `outputs/v30/`) via `_discover_output_version()`, including `predictions_*.parquet`, `gate_alpha_*.parquet`, `weights_*.parquet`, `schedule_*.csv`, and evaluation CSVs. |
| `analytics.py` | Polars/NumPy engine with in-memory caches: strictly causal regime classifier (`classify_causal_regimes`), daily Rank/Tail IC, on-demand sleeve PnL via `qam.portfolio.simulator._backtest`, rank paths, 3D box rebasing (`0.0%` at $t-1$), MASTER Gate regime attribution, Sleeves & Tranches sweep, and What-If Sandbox. |
| `schemas.py` | Pydantic v2 request models (`SandboxRequest`). |
| `tests/test_web_api.py` | Synthetic DuckDB + parquet pytest suite (causal look-ahead invariance, split-cliff removal, full API contract). |

## API Endpoints

| Method | Path | Key Parameters | Notes |
|---|---|---|---|
| `GET` | `/api/health` | — | Warehouse existence & discovered source count. |
| `GET` | `/api/sources` | — | Available sources (`v27_fixed`, `v30`, `run:*`), roles, sleeves, and `oos_selected`/`oos_tuned` flags. |
| `GET` | `/api/stocks/search` | `q`, `limit` | Prefix/substring search over ticker, history tickers, company name, and `security_id`. |
| `GET` | `/api/stocks/{security_id}/chart` | `source`, `role`, `sleeve`, `start`, `end`, `adjusted` | Split-adjusted/raw OHLCV, SMAs, ADV20, ticker history, daily model rank%, and sleeve weight%. |
| `GET` | `/api/lab/leaderboard` | `source` | Unified sleeve leaderboard merged across precomputed CSV/parquet tables and weight files. |
| `GET` | `/api/lab/timeseries` | `source`, `sleeve`, `role`, `window` | Aligned daily NAV, rolling/expanding Sharpe, daily bps, drawdown, Rank/Tail IC, turnover, `eff_n`, and causal regime labels. Cached per `(source, sleeve)`. |
| `GET` | `/api/rankings/paths` | `source`, `role`, `sleeve`, `start`, `end`, `mode`, `top_k`, `bot_k`, `ids` | Daily cross-sectional predicted & realized ranks/percentiles, scores, 1d returns, and weights (`mode`: `top_bot` \| `movers` \| `custom`). |
| `GET` | `/api/box3d` | `source`, `role`, `sleeve`, `date`, `top_k`, `bot_k`, `lookback`, `horizon`, `pin_ids`, `exclude_ids`, `custom_only` | `[t-L, t+h]` split-adjusted OHLC rebased to `0.0%` at close of $t-1$, plus `prev_date`/`next_date`/`prev5_date`/`next5_date`. |
| `GET` | `/api/diagnostics/signal` | `source`, `role` | IC summary, D1–D10 monotonicity (CSV or computed from `predictions.parquet`), alpha decay, persistence. |
| `GET` | `/api/diagnostics/gate-alpha` | `source`, `role`, `compare_roles` | 5-cluster weekly trajectories, 26 causal regimes/eras, 34-feature monthly heatmap, cross-role comparison. |
| `GET` | `/api/attribution/risk` | `source` | Pareto frontier rows, 0–15 bps cost grid, FF6 attribution, 12-sector exposure, 14-fold matrix. |
| `GET` | `/api/sleeves/tranches` | `source`, `role` | Ablation ladders, weekly stacked `schedule_*.csv`, cached `H = 1,2,3,5,10` staggered tranche sweep, complementarity matrices. |
| `POST` | `/api/sandbox/simulate` | `SandboxRequest` JSON | Runs `qam.portfolio.simulator._backtest` in `sleeve_cost` or `signal_builder` mode vs 5 bps baseline. |

## Known Shortcuts & Notes

- **ADV/sigma fallbacks on `outputs/` weight files:** `compute_sleeve_series` passes `adv20_np=None, sigma_np=None` to `_backtest` when simulating standalone `outputs/{v27_fixed,v30}/weights_*.parquet` (which lack cached P1 lagged ADV/sigma tables); canonical `runs/portfolio/*/pnl.parquet` reads exact precomputed series directly.
- **Cold-load latency:** First uncached request for a 5.6M-row weight parquet or 5-horizon tranche sweep takes ~1–2.4s; repeat requests are served from in-memory caches in <40ms.

## Run & Test

```bash
# Run API standalone
.venv/bin/python -m uvicorn web.backend.app:app --reload --host 127.0.0.1 --port 8000

# Run unit & API contract tests (synthetic warehouse only)
.venv/bin/python -m pytest web/backend/tests -q
```
