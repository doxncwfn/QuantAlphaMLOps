# Workbench Frontend (`web/frontend/`)

Institutional dark-terminal single-page application built with **Vite 6**, **React 19**, **TypeScript**, and **Tailwind CSS v4**.

## Charting Stack

| Library | Used In | Purpose |
|---|---|---|
| `lightweight-charts` v5 | Tabs 1, 2 | Hardware-accelerated Canvas candlesticks, multi-pane indicators, and 5-panel vertically synchronized time-series (`attributionLogo: false`). |
| `echarts` (Canvas) | Tabs 3, 5, 6, 7, 8 | Rank trajectories, decile/decay charts, regime bars, stacked allocation schedules, Pareto scatter, and hover-filtering heatmaps. |
| `three` + `@react-three/fiber` + `@react-three/drei` | Tab 4 | WebGL 3D Day Box (`InstancedMesh` 3D OHLC candles/wicks + `CanvasTexture` sprite labels). |

## Source Layout

```
src/
  App.tsx                  Top-level state (source, role, sleeve, activeTab, selectedSecurityId, boxDate, pinnedIds)
  index.css                Obsidian dark terminal palette (#090B10), tabular-nums utility, hairline borders
  lib/
    types.ts               TypeScript contracts matching FastAPI responses
    api.ts                 Typed fetch client with in-memory LRU cache (60 entries) & AbortSignal
  components/
    TerminalShell.tsx      Persistent top bar (SRC/ROLE/SLEEVE, OOS badges, `/` stock jump) + 8-tab rail (`1`-`8`)
    EChartBox.tsx          Responsive ECharts Canvas wrapper with ResizeObserver + visualMap hover-hide listener
  tabs/
    StockExplorerTab.tsx   Tab 1: Multi-pane OHLC + client-side SMA(k)/EMA(k)/BB/RSI/MFI/MSI/MACD/Vol20
    StrategyLabTab.tsx     Tab 2: 5 equal-width synced charts + sticky crosshair HUD + sortable leaderboard
    RankingPathTab.tsx     Tab 3: Predicted vs Realized rank paths, pin/hide chips, click day -> Tab 4
    DayBox3DTab.tsx        Tab 4: 3D Chart Box, Day Slice stepper, custom stock manager, click candle/row -> Tab 1
    SignalGateLabTab.tsx   Tab 5: Deciles, Alpha Decay, MASTER Gate 5-cluster series, 26 regimes/eras, 34-feat heatmap
    RiskAttributionTab.tsx Tab 6: Pareto frontier, 0-15 bps cost decay, FF6 betas, 12 sectors, 14-fold matrix
    SleevesTranchesTab.tsx Tab 7: Value-Add Ladder, H=1..10d tranche sweep, stacked schedules, complementarity matrix
    SandboxTab.tsx         Tab 8: Interactive Sleeve Cost Stress & Signal-to-Book comparison
```

## Key Implementation Patterns

- **1:1 Vertical Crosshair Sync (`StrategyLabTab.tsx`):** Null warmup entries emit Lightweight Charts `WhitespaceData` (`{ time }`) instead of being stripped, ensuring all 5 charts share identical logical bar indices and locked `84px` right price scales.
- **Zero-DOM 3D Labels (`DayBox3DTab.tsx`):** Avoids `@react-three/drei`'s `<Html>` (which triggers React 19 unmount `removeChild` errors); uses WebGL `THREE.CanvasTexture` sprites and direct `InstancedMesh` `instanceId` picking across all camera presets (`ISO`, `TOP`, `FRONT`, `SLICE`).
- **Temperature-Bar Hover Filtering (`EChartBox.tsx`):** Setting `hideUnmatchedOnVisualMapHover` listens to ECharts `highlight`/`downplay` batches from continuous `visualMap` bars, dropping unmatched heatmap cells to `opacity: 0.03` while keeping matched cells at `1.0`.

## Development & Build

```bash
cd web/frontend
npm install
npm run dev      # Vite dev server on :5173 (proxies /api -> 127.0.0.1:8000)
npm run build    # TypeScript check (tsc -b) + production bundle (dist/)
```
