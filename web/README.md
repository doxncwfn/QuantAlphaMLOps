# QuantAlphaMLOps Web Research Workbench (`web/`)

Local dark-terminal web workbench for exploring CRSP equity data, model predictions, cross-sectional peer attention, MASTER Market Gate multipliers, portfolio sleeves, and cost-resilient strategy experiments without modifying core `qam` parity code.

Sub-guides: [backend/README.md](backend/README.md) (FastAPI + DuckDB/Polars API) · [frontend/README.md](frontend/README.md) (React + Lightweight Charts + ECharts + Three.js).

## Quickstart

**Prerequisites:** Local warehouse at `data/warehouse/russell1000.duckdb` (`QAM_WAREHOUSE`) and at least one dataset source under `outputs/*` or `runs/` (`QAM_RUNS_ROOT`).

### Option A — Containerized (OrbStack / Docker Compose)

```bash
docker compose up -d --build
# Open http://localhost:5173 (nginx proxies /api/* to qam-web-backend:8000)

# Stop containers
docker compose down
```

### Option B — Local Dev (Python `.venv` + Node >= 20)

```bash
uv pip install --python .venv/bin/python -e '.[web]'
cd web/frontend && npm install && cd ../..
./web/dev.sh
```

Open **http://localhost:5173** (Vite proxies `/api/*` to `http://127.0.0.1:8000`).

## Architecture

```
data/warehouse/russell1000.duckdb (read_only)  ──┐
outputs/* (auto-discovered predictions/weights)──┼─► web/backend (FastAPI + Polars + qam._backtest, :8000)
runs/{train,portfolio}/* (QAM_RUNS_ROOT)       ──┘                 │ JSON (/api/*)
                                                                   ▼
                                                     web/frontend (Vite + React 19 SPA / nginx, :5173)
```

## 4-Pillar Navigation & Shortcuts

Keys `1`–`4` switch pillars; `/` jumps to any ticker/PERMNO in Stock Explorer; `←`/`→` steps day slices in 3D Day Box.

| Key | Pillar | Views |
|---|---|---|
| `1` | **Market & 3D** | **Stock Explorer** (`SMA`/`EMA`/`BB`, `RSI`/`MFI`/`MACD`/`Vol20`, Model Rank%, Sleeve Weight%) · **3D Day Box** (Three.js `[t-L, t+h]` OHLC candles/ribbons, click → Stock Explorer). |
| `2` | **Signals & Ranks** | **Signal & Gate Alpha** (deciles, decay, 5-cluster $\alpha_t$ with causal regime shading, 34-feature heatmap) · **Ranking Path** (predicted vs realized trajectories + error grid) · **Peer Influence** (synced `Heatmap \| Stream` + 3D Sector Nebula Constellation with `Avg \| ▶ \| scrubber` over-time playback + dynamic per-date `Top Peers` table). |
| `3` | **Risk & Structure** | **Risk & Factors** (Pareto frontier, cost decay, FF6 betas, sector exposure, fold stability) · **Sleeves & Tranches** (ablation ladders, `H=1..10d` tranche netting, dynamic allocation schedules, complementarity matrix). |
| `4` | **Strategy Lab** | **Single Sleeve** (5 synced Lightweight Charts panes + leaderboard) · **Ensemble Builder** (causal ERC/InvVol/MinVar/MaxSharpe/CVaR + L1 NTB/VolTarget/DDBrake + Pin & Compare) · **What-If Sandbox** (live `qam._backtest` cost stress & signal-to-book). |

## Invariants & Guardrails

- **Zero parity impact:** All web code lives under `web/`. Core `src/qam/`, `oracles/`, and `legacy/` are untouched; backend imports `qam.common.settings`, `qam.portfolio.inputs.sic_to_sector12`, and `qam.portfolio.simulator._backtest` read-only.
- **CRSP license boundary:** DuckDB is opened strictly `read_only=True`. Container mounts `data/`, `outputs/`, and `runs/` read-only (`:ro`). Never commit warehouse files, parquets, or `runs/` outputs.
- **Identity & causality:** Stocks are keyed by `security_id` (CRSP PERMNO). Market regimes use strictly lag-1 indicators and expanding quantiles (zero `bfill()`, zero look-ahead).

## Testing

```bash
# Backend synthetic unit & API tests (no real warehouse required)
.venv/bin/python -m pytest web/backend/tests -q

# Frontend TypeScript check + production bundle
cd web/frontend && npm run build
```
