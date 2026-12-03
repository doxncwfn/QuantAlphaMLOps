# QuantAlphaMLOps Web Research Workbench (`web/`)

Local dark-terminal web workbench for exploring CRSP equity data, model predictions, MASTER Market Gate multipliers, portfolio sleeves, and cost-resilient strategy experiments without modifying core `qam` parity code.

Sub-guides: [backend/README.md](backend/README.md) (FastAPI + DuckDB/Polars API) · [frontend/README.md](frontend/README.md) (React + Lightweight Charts + ECharts + Three.js).

## Quickstart

**Prerequisites:** Python >= 3.11 (`.venv`), Node >= 20, local warehouse at `data/warehouse/russell1000.duckdb` (`QAM_WAREHOUSE`), and at least one dataset source under `outputs/v27_fixed/`, `outputs/v30/`, or `runs/` (`QAM_RUNS_ROOT`).

```bash
# 1. Install backend web extra into the repo venv
uv pip install --python .venv/bin/python -e '.[web]'
# (or: .venv/bin/pip install -e '.[web]')

# 2. Install frontend packages
cd web/frontend && npm install && cd ../..

# 3. Launch API (:8000) + Vite UI (:5173) together
./web/dev.sh
```

Open **http://localhost:5173** (Vite proxies `/api/*` to `http://127.0.0.1:8000`).

## Architecture

```
data/warehouse/russell1000.duckdb (read_only)  ──┐
outputs/{v27_fixed,v30}/                       ──┼─► web/backend (FastAPI + Polars + qam._backtest, :8000)
runs/{train,portfolio}/* (QAM_RUNS_ROOT)       ──┘                 │ JSON (/api/*)
                                                                   ▼
                                                     web/frontend (Vite + React 19 SPA, :5173)
```

## Tabs & Shortcuts

Keys `1`–`8` switch tabs, `/` jumps to any ticker/PERMNO in Stock Explorer, `←`/`→` steps day slices on Tab 4.

| Key | Tab | Purpose |
|---|---|---|
| `1` | **Stock Explorer** | Split-adjusted OHLC candlesticks (`security_id`), `SMA(k)`/`EMA(k)`/`BB(20,2σ)` overlays, `RSI`/`MFI`/`MSI`/`MACD`/`Vol20` oscillator, Volume, Model Rank%, Sleeve Weight%. |
| `2` | **Strategy Lab** | 5 equal-width, pixel-synced panels (NAV Gross/Net@2/Net@5/All-In@5, Rolling Sharpe or Daily bps, Underwater Drawdown, Daily Rank IC, 1-Way Turnover) + sortable leaderboard with `OOS_TUNED`/`OOS_SELECTED` flags. |
| `3` | **Ranking Path** | Daily Predicted (solid) vs Realized (dashed) rank trajectories, exact score/return/weight hover tooltip, stock pin/remove (`×`), click any day → opens Tab 4 at date $t$. |
| `4` | **3D Day Box** | Interactive Three.js 3D box anchored at decision date $t$: Top-$K$ Long, Pinned, and Bottom-$K$ Short `[t-L, t+h]` 3D OHLC candles/ribbons bisected by a translucent Decision Date $t$ plane; click any candle/stock → Tab 1. |
| `5` | **Signal & Gate Alpha** | Decile monotonicity (D1–D10), alpha decay, 5-cluster MASTER Market Gate ($\alpha_t$) trajectories with causal regime/era shading, 26-regime/era $\Delta\alpha$ comparison, cross-role profile, and hover-filtering 34-feature heatmap. |
| `6` | **Risk & Factors** | Turnover vs Net@5 Sharpe Pareto frontier (click sleeve → Tab 2), 0–15 bps cost decay, Fama-French 6-factor betas & $\alpha_5$, 12-sector net exposure, and hover-filtering 14-fold stability matrix. |
| `7` | **Sleeves & Tranches** | Architecture Value-Add Ladder, real `H = 1..10d` staggered-tranche internal netting proof, 100% stacked dynamic allocation schedules (`schedule_*.csv`), and 24-candidate complementarity matrices. |
| `8` | **What-If Sandbox** | Live `qam.portfolio.simulator._backtest` runner for Sleeve Cost Stress (`cost_bps`, `impact_eta`, `book_size`, `borrow_ann`) and Signal-to-Book construction (`top_q`, causal `EMA`, `hold_days`). |

## Invariants & Guardrails

- **Zero parity impact:** All web code lives under `web/`. Core `src/qam/`, `oracles/`, and `legacy/` are untouched; backend imports `qam.common.settings`, `qam.portfolio.inputs.sic_to_sector12`, and `qam.portfolio.simulator._backtest` read-only.
- **CRSP license boundary:** DuckDB is opened strictly `read_only=True`. Never commit warehouse files, parquets, or `runs/` outputs.
- **Identity & causality:** Stocks are keyed by `security_id` (CRSP PERMNO). Market regimes in Tab 5 use strictly lag-1 indicators and expanding quantiles (zero `bfill()`, zero look-ahead). Out-of-sample selection/tuning flags (`OOS_SELECTED`, `OOS_TUNED`) are surfaced on every sleeve.

## Testing

```bash
# Backend synthetic unit & API tests (no real warehouse required)
.venv/bin/python -m pytest web/backend/tests -q

# Frontend TypeScript check + production bundle
cd web/frontend && npm run build
```
