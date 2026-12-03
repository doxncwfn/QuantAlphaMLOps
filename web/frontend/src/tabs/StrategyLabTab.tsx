import { useEffect, useMemo, useRef, useState } from "react";
import {
  AreaSeries,
  ColorType,
  CrosshairMode,
  HistogramSeries,
  LineSeries,
  PriceScaleMode,
  createChart,
  type IChartApi,
  type ISeriesApi,
  type LogicalRange,
  type SeriesType,
  type Time,
} from "lightweight-charts";
import { ChevronDown, ChevronUp, ShieldAlert } from "lucide-react";
import { api, fmt } from "../lib/api";
import type { LabTimeseriesResponse, LeaderboardRow } from "../lib/types";

interface StrategyLabTabProps {
  source: string;
  role: string;
  sleeve: string;
  onSelectSleeve: (sleeve: string) => void;
}

const WINDOWS = ["21", "63", "126", "252", "expanding"] as const;
const PRICE_SCALE_WIDTH = 84;

interface HoverState {
  idx: number;
  date: string;
}

function makeBaseChart(host: HTMLDivElement, height: number, showTimeAxis: boolean): IChartApi {
  return createChart(host, {
    width: host.clientWidth,
    height,
    layout: {
      attributionLogo: false,
      background: { type: ColorType.Solid, color: "#0D1017" },
      textColor: "#8492A6",
      fontFamily: '"JetBrains Mono", monospace',
      fontSize: 10,
    },
    grid: {
      vertLines: { color: "#151B28" },
      horzLines: { color: "#151B28" },
    },
    crosshair: {
      mode: CrosshairMode.Normal,
      vertLine: { color: "#38BDF8", width: 1, style: 2, labelBackgroundColor: "#172033" },
      horzLine: { color: "#334155", width: 1, style: 2, labelBackgroundColor: "#172033" },
    },
    leftPriceScale: { visible: false },
    rightPriceScale: {
      visible: true,
      borderColor: "#222938",
      minimumWidth: PRICE_SCALE_WIDTH,
    },
    timeScale: {
      borderColor: "#222938",
      visible: showTimeAxis,
      timeVisible: false,
      rightOffset: 2,
    },
  });
}

export function StrategyLabTab({ source, role, sleeve, onSelectSleeve }: StrategyLabTabProps) {
  const [windowVal, setWindowVal] = useState<string>("63");
  const [sharpeMode, setSharpeMode] = useState<"rolling" | "daily_bps">("rolling");
  const [logScale, setLogScale] = useState(false);
  const [showMkt, setShowMkt] = useState(true);
  const [showTailIc, setShowTailIc] = useState(false);
  const [showBoard, setShowBoard] = useState(true);
  const [sortKey, setSortKey] = useState<keyof LeaderboardRow>("net5_sharpe");

  const [ts, setTs] = useState<LabTimeseriesResponse | null>(null);
  const [rows, setRows] = useState<LeaderboardRow[]>([]);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [hover, setHover] = useState<HoverState | null>(null);

  // Five equal-width vertically aligned chart container refs
  const refNav = useRef<HTMLDivElement | null>(null);
  const refSharpe = useRef<HTMLDivElement | null>(null);
  const refDd = useRef<HTMLDivElement | null>(null);
  const refIc = useRef<HTMLDivElement | null>(null);
  const refTurn = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const ac = new AbortController();
    api
      .leaderboard(source, ac.signal)
      .then((r) => setRows(r.rows))
      .catch(() => {});
    return () => ac.abort();
  }, [source]);

  useEffect(() => {
    if (!sleeve) return;
    const ac = new AbortController();
    setLoading(true);
    setErr(null);
    api
      .labTimeseries({ source, sleeve, role, window: windowVal }, ac.signal)
      .then((res) => {
        setTs(res);
        if (res.dates.length > 0) {
          setHover({ idx: res.dates.length - 1, date: res.dates[res.dates.length - 1] });
        }
      })
      .catch((e) => {
        if (e.name !== "AbortError") setErr(String(e));
      })
      .finally(() => setLoading(false));
    return () => ac.abort();
  }, [source, sleeve, role, windowVal]);

  // Build & synchronize all 5 equal-width Lightweight Charts instances
  useEffect(() => {
    if (!ts || ts.dates.length === 0) return;
    const hosts = [refNav.current, refSharpe.current, refDd.current, refIc.current, refTurn.current];
    if (hosts.some((h) => !h)) return;

    const dateIndexMap = new Map<string, number>();
    ts.dates.forEach((d, i) => dateIndexMap.set(d, i));

    // Emit WhitespaceData ({ time }) for null warmup bars so ALL 5 charts share exact 1:1 logical indices!
    const toLine = (arr: Array<number | null>) =>
      ts.dates.map((d, i) =>
        arr[i] !== null && arr[i] !== undefined
          ? { time: d as Time, value: arr[i]! }
          : { time: d as Time },
      );

    const toSignedHist = (arr: Array<number | null>, posColor: string, negColor: string) =>
      ts.dates.map((d, i) =>
        arr[i] !== null && arr[i] !== undefined
          ? { time: d as Time, value: arr[i]!, color: arr[i]! >= 0 ? posColor : negColor }
          : { time: d as Time },
      );

    // 1. NAV Chart
    const cNav = makeBaseChart(hosts[0]!, 185, false);
    cNav.priceScale("right").applyOptions({
      mode: logScale ? PriceScaleMode.Logarithmic : PriceScaleMode.Normal,
      minimumWidth: PRICE_SCALE_WIDTH,
    });
    const sNavGross = cNav.addSeries(LineSeries, { color: "#F59E0B", lineWidth: 1, lineStyle: 2, priceLineVisible: false });
    const sNavNet2 = cNav.addSeries(LineSeries, { color: "#94A3B8", lineWidth: 1, priceLineVisible: false });
    const sNavNet5 = cNav.addSeries(LineSeries, { color: "#38BDF8", lineWidth: 2, priceLineVisible: false });
    const sNavAllin5 = cNav.addSeries(LineSeries, { color: "#10B981", lineWidth: 1, priceLineVisible: false });
    sNavGross.setData(toLine(ts.nav_gross));
    sNavNet2.setData(toLine(ts.nav_net2));
    sNavNet5.setData(toLine(ts.nav_net5));
    sNavAllin5.setData(toLine(ts.nav_allin5));
    if (showMkt) {
      const sMkt = cNav.addSeries(LineSeries, { color: "#475569", lineWidth: 1, lineStyle: 1, priceLineVisible: false });
      sMkt.setData(toLine(ts.nav_mkt));
    }

    // 2. Rolling Sharpe (Gross vs Net@5) OR Daily Return bps
    const cSh = makeBaseChart(hosts[1]!, 150, false);
    let sShPrimary: ISeriesApi<SeriesType, Time>;
    if (sharpeMode === "rolling") {
      const sShG = cSh.addSeries(LineSeries, { color: "#F59E0B", lineWidth: 1, lineStyle: 2, priceLineVisible: false });
      const sShN = cSh.addSeries(LineSeries, { color: "#38BDF8", lineWidth: 2, priceLineVisible: false });
      sShG.setData(toLine(ts.sharpe_gross));
      sShN.setData(toLine(ts.sharpe_net5));
      sShN.createPriceLine({ price: 0, color: "#334155", lineWidth: 1, lineStyle: 2, axisLabelVisible: false });
      sShN.createPriceLine({ price: 1, color: "rgba(16,185,129,0.45)", lineWidth: 1, lineStyle: 2, axisLabelVisible: false });
      sShPrimary = sShN;
    } else {
      const sDaily = cSh.addSeries(HistogramSeries, { priceLineVisible: false });
      sDaily.setData(toSignedHist(ts.daily_net5_bps, "rgba(16,185,129,0.75)", "rgba(239,68,68,0.75)"));
      sShPrimary = sDaily;
    }

    // 3. Underwater Drawdowns (%)
    const cDd = makeBaseChart(hosts[2]!, 130, false);
    const sDdG = cDd.addSeries(LineSeries, { color: "#F59E0B", lineWidth: 1, lineStyle: 2, priceLineVisible: false });
    const sDdN = cDd.addSeries(AreaSeries, {
      lineColor: "#EF4444",
      topColor: "rgba(239,68,68,0.03)",
      bottomColor: "rgba(239,68,68,0.38)",
      invertFilledArea: true,
      lineWidth: 2,
      priceLineVisible: false,
    });
    sDdG.setData(toLine(ts.dd_gross));
    sDdN.setData(toLine(ts.dd_net5));

    // 4. Daily Rank IC + 21d MA + optional Tail IC
    const cIc = makeBaseChart(hosts[3]!, 135, false);
    const sIcHist = cIc.addSeries(HistogramSeries, { priceLineVisible: false });
    sIcHist.setData(toSignedHist(ts.ic_daily, "rgba(16,185,129,0.45)", "rgba(239,68,68,0.45)"));
    const sIcMa = cIc.addSeries(LineSeries, { color: "#A78BFA", lineWidth: 2, priceLineVisible: false });
    sIcMa.setData(toLine(ts.ic_roll21));
    if (showTailIc && ts.tail_ic.length > 0) {
      const sTail = cIc.addSeries(LineSeries, { color: "#38BDF8", lineWidth: 1, priceLineVisible: false });
      sTail.setData(toLine(ts.tail_ic));
    }

    // 5. Daily 1-Way Turnover (%) — bottom panel displays the shared time axis
    const cTurn = makeBaseChart(hosts[4]!, 145, true);
    const sTurnHist = cTurn.addSeries(HistogramSeries, { color: "rgba(56,189,248,0.35)", priceLineVisible: false });
    sTurnHist.setData(toLine(ts.turn_1way));
    const sTurnMa = cTurn.addSeries(LineSeries, { color: "#38BDF8", lineWidth: 2, priceLineVisible: false });
    sTurnMa.setData(toLine(ts.turn_roll21));
    sTurnMa.createPriceLine({ price: 30, color: "rgba(245,158,11,0.55)", lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: "30%" });

    const charts: Array<{ chart: IChartApi; series: ISeriesApi<SeriesType, Time>; arr: Array<number | null> }> = [
      { chart: cNav, series: sNavNet5, arr: ts.nav_net5 },
      { chart: cSh, series: sShPrimary, arr: sharpeMode === "rolling" ? ts.sharpe_net5 : ts.daily_net5_bps },
      { chart: cDd, series: sDdN, arr: ts.dd_net5 },
      { chart: cIc, series: sIcMa, arr: ts.ic_roll21 },
      { chart: cTurn, series: sTurnMa, arr: ts.turn_roll21 },
    ];

    // Lock identical logical range across all 5 charts after fitContent
    cNav.timeScale().fitContent();
    const initRange = cNav.timeScale().getVisibleLogicalRange();
    if (initRange) {
      charts.slice(1).forEach(({ chart }) => chart.timeScale().setVisibleLogicalRange(initRange));
    }

    // Bidirectional Time-Scale (Zoom/Pan) + Crosshair Synchronization with re-entry locks
    let rangeLock = false;
    let crossLock = false;

    charts.forEach((src, srcIdx) => {
      src.chart.timeScale().subscribeVisibleLogicalRangeChange((range: LogicalRange | null) => {
        if (rangeLock || !range) return;
        rangeLock = true;
        charts.forEach((dst, dstIdx) => {
          if (dstIdx !== srcIdx) dst.chart.timeScale().setVisibleLogicalRange(range);
        });
        rangeLock = false;
      });

      src.chart.subscribeCrosshairMove((param) => {
        if (crossLock) return;
        crossLock = true;
        if (!param.time) {
          charts.forEach((dst, dstIdx) => {
            if (dstIdx !== srcIdx) dst.chart.clearCrosshairPosition();
          });
          crossLock = false;
          return;
        }
        const dateStr = String(param.time);
        const di = dateIndexMap.get(dateStr);
        if (di !== undefined) {
          setHover({ idx: di, date: dateStr });
          charts.forEach((dst, dstIdx) => {
            if (dstIdx !== srcIdx) {
              const v = dst.arr[di];
              dst.chart.setCrosshairPosition(v ?? 0, dateStr as Time, dst.series);
            }
          });
        }
        crossLock = false;
      });
    });

    const ro = new ResizeObserver(() => {
      const w = hosts[0]?.clientWidth ?? 0;
      if (w > 0) {
        charts.forEach(({ chart }) => chart.applyOptions({ width: w }));
      }
    });
    ro.observe(hosts[0]!);

    return () => {
      ro.disconnect();
      charts.forEach(({ chart }) => chart.remove());
    };
  }, [ts, logScale, showMkt, sharpeMode, showTailIc]);

  const sortedRows = useMemo(() => {
    return [...rows].sort((a, b) => {
      const av = Number(a[sortKey] ?? -9999);
      const bv = Number(b[sortKey] ?? -9999);
      return bv - av;
    });
  }, [rows, sortKey]);

  const hi = hover && ts && hover.idx < ts.dates.length ? hover.idx : (ts ? ts.dates.length - 1 : -1);

  return (
    <div className="flex flex-col gap-2.5">
      {/* Control Strip & Sleeve KPI Header */}
      <div className="term-panel px-3 py-2 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-3">
          <div>
            <div className="flex items-center gap-2">
              <span className="font-mono-num text-sm font-semibold text-sky-300">{sleeve}</span>
              {ts?.oos_tuned && (
                <span
                  title={ts.oos_reason ?? ""}
                  className="inline-flex items-center gap-1 rounded border border-amber-500/40 bg-amber-500/10 px-1.5 py-0.5 font-mono-num text-[10px] text-amber-300"
                >
                  <ShieldAlert className="h-3 w-3" /> OOS_TUNED
                </span>
              )}
              {ts?.oos_selected && (
                <span className="inline-flex items-center gap-1 rounded border border-rose-500/40 bg-rose-500/10 px-1.5 py-0.5 font-mono-num text-[10px] text-rose-300">
                  <ShieldAlert className="h-3 w-3" /> OOS_SELECTED
                </span>
              )}
            </div>
            {ts && (
              <div className="flex flex-wrap items-center gap-4 mt-1 font-mono-num text-[11px]">
                <span>
                  <span className="text-slate-500">Gross Sh </span>
                  <span className="text-amber-300">{fmt(ts.kpis.gross_sharpe, 2)}</span>
                </span>
                <span>
                  <span className="text-slate-500">Net@2 </span>
                  <span className="text-slate-200">{fmt(ts.kpis.net2_sharpe, 2)}</span>
                </span>
                <span>
                  <span className="text-slate-500">Net@5 </span>
                  <span className="text-sky-300 font-semibold">{fmt(ts.kpis.net5_sharpe, 2)}</span>
                </span>
                <span>
                  <span className="text-slate-500">All-In@5 </span>
                  <span className="text-emerald-400">{fmt(ts.kpis.allin5_sharpe, 2)}</span>
                </span>
                <span>
                  <span className="text-slate-500">CAGR5 </span>
                  <span>{fmt(ts.kpis.cagr5_pct, 2, "%")}</span>
                </span>
                <span>
                  <span className="text-slate-500">MDD5 </span>
                  <span className="text-rose-400">-{fmt(ts.kpis.mdd5_pct, 2, "%")}</span>
                </span>
                <span>
                  <span className="text-slate-500">1Way </span>
                  <span>{fmt(ts.kpis.daily_1way_pct, 2, "%/d")}</span>
                </span>
                <span>
                  <span className="text-slate-500">BE </span>
                  <span className="text-emerald-300">{fmt(ts.kpis.breakeven_bps, 1, " bps")}</span>
                </span>
              </div>
            )}
          </div>
        </div>

        {/* Chart Stack Controls */}
        <div className="flex flex-wrap items-center gap-1.5 font-mono-num text-[11px]">
          <span className="text-slate-500 uppercase text-[10px]">Sharpe Win:</span>
          {WINDOWS.map((w) => (
            <button
              key={w}
              onClick={() => {
                setSharpeMode("rolling");
                setWindowVal(w);
              }}
              className={`h-6 px-2 rounded-[3px] border ${
                sharpeMode === "rolling" && windowVal === w
                  ? "bg-sky-500/20 border-sky-400/70 text-sky-300"
                  : "bg-[#0C0F16] border-[#242C3D] text-slate-400 hover:text-slate-200"
              }`}
            >
              {w === "expanding" ? "EXP" : `${w}d`}
            </button>
          ))}
          <button
            onClick={() => setSharpeMode((m) => (m === "rolling" ? "daily_bps" : "rolling"))}
            className={`h-6 px-2 rounded-[3px] border ${
              sharpeMode === "daily_bps"
                ? "bg-emerald-500/20 border-emerald-400/70 text-emerald-300"
                : "bg-[#0C0F16] border-[#242C3D] text-slate-400 hover:text-slate-200"
            }`}
          >
            Daily bps
          </button>
          <button
            onClick={() => setLogScale((v) => !v)}
            className={`h-6 px-2 rounded-[3px] border ${
              logScale ? "bg-sky-500/20 border-sky-400/70 text-sky-300" : "bg-[#0C0F16] border-[#242C3D] text-slate-400"
            }`}
          >
            LOG
          </button>
          <button
            onClick={() => setShowMkt((v) => !v)}
            className={`h-6 px-2 rounded-[3px] border ${
              showMkt ? "bg-slate-600/30 border-slate-500 text-slate-200" : "bg-[#0C0F16] border-[#242C3D] text-slate-500"
            }`}
          >
            MKT
          </button>
          <button
            onClick={() => setShowTailIc((v) => !v)}
            className={`h-6 px-2 rounded-[3px] border ${
              showTailIc ? "bg-sky-500/20 border-sky-400/70 text-sky-300" : "bg-[#0C0F16] border-[#242C3D] text-slate-500"
            }`}
          >
            Tail IC
          </button>
        </div>
      </div>

      {/* Sticky Synchronized Crosshair Telemetry HUD */}
      <div className="sticky top-0 z-20 term-panel px-3 py-1.5 bg-[#0F1420]/95 backdrop-blur flex flex-wrap items-center justify-between gap-2 font-mono-num text-[11px] border-sky-500/30">
        {ts && hi >= 0 ? (
          <>
            <div className="flex flex-wrap items-center gap-3">
              <span className="font-bold text-sky-300">{ts.dates[hi]}</span>
              <span className="rounded bg-[#1B2233] px-1.5 py-0.5 text-[10px] text-slate-300">
                {ts.folds[hi] || "—"}
              </span>
              <span className="rounded bg-[#192231] px-1.5 py-0.5 text-[10px] text-cyan-300">
                {ts.regimes[hi] || "—"}
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-4">
              <span>
                <span className="text-slate-500">NAV5 </span>
                <span className="text-sky-300">{fmt(ts.nav_net5[hi], 3)}x</span>
              </span>
              <span>
                <span className="text-slate-500">SH5 </span>
                <span className={(ts.sharpe_net5[hi] ?? 0) >= 0 ? "text-emerald-400" : "text-rose-400"}>
                  {fmt(ts.sharpe_net5[hi], 2)}
                </span>
              </span>
              <span>
                <span className="text-slate-500">DD5 </span>
                <span className="text-rose-400">{fmt(ts.dd_net5[hi], 2, "%")}</span>
              </span>
              <span>
                <span className="text-slate-500">IC </span>
                <span className={(ts.ic_daily[hi] ?? 0) >= 0 ? "text-emerald-400" : "text-rose-400"}>
                  {fmt(ts.ic_daily[hi], 4)}
                </span>
              </span>
              <span>
                <span className="text-slate-500">TURN </span>
                <span className="text-sky-300">{fmt(ts.turn_1way[hi], 2, "%")}</span>
              </span>
              <span>
                <span className="text-slate-500">EFF_N </span>
                <span className="text-slate-300">{fmt(ts.eff_n[hi], 0)}</span>
              </span>
            </div>
          </>
        ) : (
          <span className="text-slate-500">Synchronized Crosshair HUD — hover any chart below</span>
        )}
      </div>

      {/* 5 Equal-Width Vertically Stacked Synchronized Charts */}
      <div className="term-panel relative overflow-hidden divide-y divide-[#1E2534]">
        {loading && (
          <div className="absolute inset-0 z-20 flex items-center justify-center bg-[#090B10]/75 font-mono-num text-xs text-sky-300">
            Simulating sleeve via qam backtest engine...
          </div>
        )}
        {err && <div className="p-3 font-mono-num text-xs text-rose-400">{err}</div>}

        {/* Panel 1: Equity Curve */}
        <div className="relative w-full">
          <div className="pointer-events-none absolute left-2.5 top-1.5 z-10 flex flex-wrap items-center gap-3 font-mono-num text-[10px] bg-[#0D1017]/85 px-1.5 py-0.5 rounded">
            <span className="font-semibold text-slate-200 uppercase">1. Cumulative NAV</span>
            <span className="text-amber-400">Gross {hi >= 0 && ts ? `${fmt(ts.nav_gross[hi], 3)}x` : ""}</span>
            <span className="text-slate-400">Net@2 {hi >= 0 && ts ? `${fmt(ts.nav_net2[hi], 3)}x` : ""}</span>
            <span className="text-sky-400">Net@5 {hi >= 0 && ts ? `${fmt(ts.nav_net5[hi], 3)}x` : ""}</span>
            <span className="text-emerald-400">AllIn@5 {hi >= 0 && ts ? `${fmt(ts.nav_allin5[hi], 3)}x` : ""}</span>
          </div>
          <div ref={refNav} className="w-full" />
        </div>

        {/* Panel 2: Rolling Sharpe / Daily Return bps */}
        <div className="relative w-full">
          <div className="pointer-events-none absolute left-2.5 top-1.5 z-10 flex flex-wrap items-center gap-3 font-mono-num text-[10px] bg-[#0D1017]/85 px-1.5 py-0.5 rounded">
            <span className="font-semibold text-slate-200 uppercase">
              {sharpeMode === "rolling"
                ? `2. ${windowVal === "expanding" ? "Expanding" : `${windowVal}d Rolling`} Sharpe`
                : "2. Daily Return (bps)"}
            </span>
            {sharpeMode === "rolling" ? (
              <>
                <span className="text-amber-400">Gross {hi >= 0 && ts ? fmt(ts.sharpe_gross[hi], 2) : ""}</span>
                <span className="text-sky-400">Net@5 {hi >= 0 && ts ? fmt(ts.sharpe_net5[hi], 2) : ""}</span>
              </>
            ) : (
              <>
                <span className="text-amber-400">Gross {hi >= 0 && ts ? fmt(ts.daily_gross_bps[hi], 1, " bps") : ""}</span>
                <span className="text-sky-400">Net@5 {hi >= 0 && ts ? fmt(ts.daily_net5_bps[hi], 1, " bps") : ""}</span>
              </>
            )}
          </div>
          <div ref={refSharpe} className="w-full" />
        </div>

        {/* Panel 3: Drawdowns */}
        <div className="relative w-full">
          <div className="pointer-events-none absolute left-2.5 top-1.5 z-10 flex flex-wrap items-center gap-3 font-mono-num text-[10px] bg-[#0D1017]/85 px-1.5 py-0.5 rounded">
            <span className="font-semibold text-slate-200 uppercase">3. Underwater Drawdown (%)</span>
            <span className="text-amber-400">Gross {hi >= 0 && ts ? fmt(ts.dd_gross[hi], 2, "%") : ""}</span>
            <span className="text-rose-400">Net@5 {hi >= 0 && ts ? fmt(ts.dd_net5[hi], 2, "%") : ""}</span>
          </div>
          <div ref={refDd} className="w-full" />
        </div>

        {/* Panel 4: Cross-Sectional Rank IC */}
        <div className="relative w-full">
          <div className="pointer-events-none absolute left-2.5 top-1.5 z-10 flex flex-wrap items-center gap-3 font-mono-num text-[10px] bg-[#0D1017]/85 px-1.5 py-0.5 rounded">
            <span className="font-semibold text-slate-200 uppercase">4. Daily Cross-Sectional Rank IC ({role})</span>
            <span className="text-emerald-400">Daily {hi >= 0 && ts ? fmt(ts.ic_daily[hi], 4) : ""}</span>
            <span className="text-violet-400">21d MA {hi >= 0 && ts ? fmt(ts.ic_roll21[hi], 4) : ""}</span>
            {showTailIc && <span className="text-sky-400">Tail {hi >= 0 && ts ? fmt(ts.tail_ic[hi], 4) : ""}</span>}
          </div>
          <div ref={refIc} className="w-full" />
        </div>

        {/* Panel 5: 1-Way Daily Turnover */}
        <div className="relative w-full">
          <div className="pointer-events-none absolute left-2.5 top-1.5 z-10 flex flex-wrap items-center gap-3 font-mono-num text-[10px] bg-[#0D1017]/85 px-1.5 py-0.5 rounded">
            <span className="font-semibold text-slate-200 uppercase">5. Daily 1-Way Turnover (%)</span>
            <span className="text-sky-300">Daily {hi >= 0 && ts ? fmt(ts.turn_1way[hi], 2, "%") : ""}</span>
            <span className="text-sky-400">21d MA {hi >= 0 && ts ? fmt(ts.turn_roll21[hi], 2, "%") : ""}</span>
            <span className="text-slate-400">GrossExp {hi >= 0 && ts ? fmt(ts.gross_exp[hi], 2, "x") : ""}</span>
          </div>
          <div ref={refTurn} className="w-full" />
        </div>
      </div>

      {/* Collapsible Strategy Leaderboard */}
      <div className="term-panel overflow-hidden">
        <button
          onClick={() => setShowBoard((v) => !v)}
          className="flex w-full items-center justify-between px-3 py-1.5 bg-[#121722] border-b border-[#222938] text-xs font-medium text-slate-200"
        >
          <span>Strategy Leaderboard ({rows.length} sleeves — click any weight-backed row to load stack)</span>
          {showBoard ? <ChevronUp className="h-4 w-4 text-slate-400" /> : <ChevronDown className="h-4 w-4 text-slate-400" />}
        </button>
        {showBoard && (
          <div className="max-h-64 overflow-auto">
            <table className="w-full border-collapse text-left font-mono-num text-[11px]">
              <thead className="sticky top-0 bg-[#10141E] text-[10px] uppercase text-slate-400 border-b border-[#222938]">
                <tr>
                  <th className="px-2.5 py-1.5">Strategy</th>
                  <th className="px-2 py-1.5">Group</th>
                  <th className="px-2 py-1.5">Flags</th>
                  {(
                    [
                      ["gross_sharpe", "Gross"],
                      ["net2_sharpe", "Net@2"],
                      ["net5_sharpe", "Net@5"],
                      ["allin5_sharpe", "AllIn@5"],
                      ["hac5_sharpe", "HAC@5"],
                      ["cagr5_pct", "CAGR5%"],
                      ["mdd5_pct", "MDD5%"],
                      ["daily_1way_pct", "1Way%"],
                      ["breakeven_bps", "BE bps"],
                      ["ff6_alpha_t", "FF6 t"],
                    ] as Array<[keyof LeaderboardRow, string]>
                  ).map(([k, lbl]) => (
                    <th
                      key={k}
                      onClick={() => setSortKey(k)}
                      className={`px-2 py-1.5 text-right cursor-pointer hover:text-sky-300 ${
                        sortKey === k ? "text-sky-300" : ""
                      }`}
                    >
                      {lbl}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1A202E]">
                {sortedRows.map((r) => {
                  const active = r.strategy === sleeve;
                  return (
                    <tr
                      key={r.strategy}
                      onClick={() => r.has_weights && onSelectSleeve(r.strategy)}
                      className={`${
                        r.has_weights ? "cursor-pointer hover:bg-[#171E2E]" : "opacity-55"
                      } ${active ? "bg-sky-500/15" : ""}`}
                    >
                      <td className="px-2.5 py-1 font-medium text-slate-100 whitespace-nowrap">
                        {r.has_weights && <span className="inline-block h-1.5 w-1.5 rounded-full bg-emerald-400 mr-1.5" />}
                        {r.strategy}
                      </td>
                      <td className="px-2 py-1 text-slate-400 whitespace-nowrap">{r.group}</td>
                      <td className="px-2 py-1 whitespace-nowrap">
                        {r.oos_tuned && (
                          <span className="rounded bg-amber-500/15 px-1 py-0.5 text-[9px] text-amber-300 mr-1">TUNED</span>
                        )}
                        {r.oos_selected && (
                          <span className="rounded bg-rose-500/15 px-1 py-0.5 text-[9px] text-rose-300 mr-1">OOS_SEL</span>
                        )}
                        {r.goal_pass && (
                          <span className="rounded bg-emerald-500/15 px-1 py-0.5 text-[9px] text-emerald-300">PASS</span>
                        )}
                      </td>
                      <td className="px-2 py-1 text-right text-amber-300">{fmt(r.gross_sharpe, 2)}</td>
                      <td className="px-2 py-1 text-right">{fmt(r.net2_sharpe, 2)}</td>
                      <td className="px-2 py-1 text-right font-semibold text-sky-300">{fmt(r.net5_sharpe, 2)}</td>
                      <td className="px-2 py-1 text-right text-emerald-400">{fmt(r.allin5_sharpe, 2)}</td>
                      <td className="px-2 py-1 text-right">{fmt(r.hac5_sharpe, 2)}</td>
                      <td className="px-2 py-1 text-right">{fmt(r.cagr5_pct, 2)}</td>
                      <td className="px-2 py-1 text-right text-rose-400">{fmt(r.mdd5_pct, 2)}</td>
                      <td className="px-2 py-1 text-right">{fmt(r.daily_1way_pct, 2)}</td>
                      <td className="px-2 py-1 text-right">{fmt(r.breakeven_bps, 1)}</td>
                      <td className="px-2 py-1 text-right">{fmt(r.ff6_alpha_t, 2)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
