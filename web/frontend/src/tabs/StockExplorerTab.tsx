import { useEffect, useMemo, useRef, useState } from "react";
import {
  CandlestickSeries,
  ColorType,
  CrosshairMode,
  HistogramSeries,
  LineSeries,
  createChart,
  type IChartApi,
  type Time,
} from "lightweight-charts";
import { Box, Search } from "lucide-react";
import { api, fmt } from "../lib/api";
import type { StockBar, StockChartResponse, StockSearchItem } from "../lib/types";

interface StockExplorerTabProps {
  source: string;
  role: string;
  sleeve: string;
  securityId: number;
  onSelectStock: (stock: StockSearchItem) => void;
  onInspectDate3D: (date: string, pinId: number) => void;
}

const RANGES = [
  { id: "6M", label: "6M", start: "2024-06-01" },
  { id: "1Y", label: "1Y", start: "2024-01-01" },
  { id: "3Y", label: "3Y", start: "2022-01-01" },
  { id: "5Y", label: "5Y", start: "2020-01-01" },
  { id: "OOS", label: "2010–24", start: "2010-01-01" },
  { id: "ALL", label: "ALL", start: undefined },
] as const;

type OscType = "none" | "rsi" | "mfi" | "msi" | "macd" | "vol20";

function computeIndicators(bars: StockBar[], k: number) {
  const n = bars.length;
  const close = bars.map((b) => b.close ?? NaN);
  const high = bars.map((b) => b.high ?? NaN);
  const low = bars.map((b) => b.low ?? NaN);
  const vol = bars.map((b) => b.volume ?? 0);

  const sma = (win: number) => {
    const out: Array<number | null> = Array(n).fill(null);
    let sum = 0;
    let cnt = 0;
    for (let i = 0; i < n; i++) {
      if (Number.isFinite(close[i])) {
        sum += close[i];
        cnt++;
      }
      if (i >= win && Number.isFinite(close[i - win])) {
        sum -= close[i - win];
        cnt--;
      }
      if (i >= win - 1 && cnt === win) out[i] = sum / win;
    }
    return out;
  };

  const ema = (win: number) => {
    const out: Array<number | null> = Array(n).fill(null);
    const a = 2 / (win + 1);
    let prev: number | null = null;
    for (let i = 0; i < n; i++) {
      if (!Number.isFinite(close[i])) continue;
      prev = prev === null ? close[i] : a * close[i] + (1 - a) * prev;
      if (i >= win - 1) out[i] = prev;
    }
    return out;
  };

  // Bollinger Bands (20, 2σ)
  const bbMid = sma(20);
  const bbUpper: Array<number | null> = Array(n).fill(null);
  const bbLower: Array<number | null> = Array(n).fill(null);
  for (let i = 19; i < n; i++) {
    const m = bbMid[i];
    if (m === null) continue;
    let sq = 0;
    for (let j = i - 19; j <= i; j++) sq += (close[j] - m) ** 2;
    const sd = Math.sqrt(sq / 20);
    bbUpper[i] = m + 2 * sd;
    bbLower[i] = m - 2 * sd;
  }

  // RSI(14) Wilder
  const rsi: Array<number | null> = Array(n).fill(null);
  let avgG = 0;
  let avgL = 0;
  for (let i = 1; i < n; i++) {
    const d = close[i] - close[i - 1];
    const g = d > 0 ? d : 0;
    const l = d < 0 ? -d : 0;
    if (i <= 14) {
      avgG += g / 14;
      avgL += l / 14;
      if (i === 14) rsi[i] = avgL === 0 ? 100 : 100 - 100 / (1 + avgG / avgL);
    } else {
      avgG = (avgG * 13 + g) / 14;
      avgL = (avgL * 13 + l) / 14;
      rsi[i] = avgL === 0 ? 100 : 100 - 100 / (1 + avgG / avgL);
    }
  }

  // MFI(14) Money Flow Index (volume-weighted RSI)
  const mfi: Array<number | null> = Array(n).fill(null);
  const tp = bars.map((_, i) => (high[i] + low[i] + close[i]) / 3);
  for (let i = 14; i < n; i++) {
    let posF = 0;
    let negF = 0;
    for (let j = i - 13; j <= i; j++) {
      const mf = tp[j] * vol[j];
      if (tp[j] >= tp[j - 1]) posF += mf;
      else negF += mf;
    }
    mfi[i] = negF === 0 ? 100 : 100 - 100 / (1 + posF / negF);
  }

  // MSI(k): Momentum Strength Index = (Close - SMA_k) / (RollingStd_k + eps) clipped [-4, 4]
  const smaK = sma(k);
  const msi: Array<number | null> = Array(n).fill(null);
  for (let i = k - 1; i < n; i++) {
    const m = smaK[i];
    if (m === null) continue;
    let sq = 0;
    for (let j = i - k + 1; j <= i; j++) sq += (close[j] - m) ** 2;
    const sd = Math.sqrt(sq / k);
    msi[i] = sd > 1e-9 ? Math.max(-4, Math.min(4, (close[i] - m) / sd)) : 0;
  }

  // MACD(12, 26, 9)
  const e12 = ema(12);
  const e26 = ema(26);
  const macdLine = bars.map((_, i) => (e12[i] !== null && e26[i] !== null ? e12[i]! - e26[i]! : null));
  const macdSig: Array<number | null> = Array(n).fill(null);
  let sigPrev: number | null = null;
  for (let i = 0; i < n; i++) {
    const v = macdLine[i];
    if (v === null) continue;
    sigPrev = sigPrev === null ? v : (2 / 10) * v + (8 / 10) * sigPrev;
    macdSig[i] = sigPrev;
  }
  const macdHist = bars.map((_, i) => (macdLine[i] !== null && macdSig[i] !== null ? macdLine[i]! - macdSig[i]! : null));

  // Annualized 20d realized volatility (%)
  const vol20: Array<number | null> = Array(n).fill(null);
  const rets = bars.map((_, i) => (i > 0 && close[i - 1] > 0 ? close[i] / close[i - 1] - 1 : NaN));
  for (let i = 20; i < n; i++) {
    const sl = rets.slice(i - 19, i + 1).filter(Number.isFinite);
    if (sl.length >= 15) {
      const mean = sl.reduce((a, b) => a + b, 0) / sl.length;
      const v = sl.reduce((a, b) => a + (b - mean) ** 2, 0) / (sl.length - 1);
      vol20[i] = Math.sqrt(v * 252) * 100;
    }
  }

  return { smaK, emaK: ema(k), bbUpper, bbLower, rsi, mfi, msi, macdLine, macdSig, macdHist, vol20 };
}

export function StockExplorerTab({
  source,
  role,
  sleeve,
  securityId,
  onSelectStock,
  onInspectDate3D,
}: StockExplorerTabProps) {
  const [rangeId, setRangeId] = useState<string>("5Y");
  const [adjusted, setAdjusted] = useState(true);
  const [showSma2060, setShowSma2060] = useState(true);
  const [showSmaK, setShowSmaK] = useState(false);
  const [showEmaK, setShowEmaK] = useState(false);
  const [showBb, setShowBb] = useState(false);
  const [kPeriod, setKPeriod] = useState<number>(50);
  const [osc, setOsc] = useState<OscType>("rsi");

  const [data, setData] = useState<StockChartResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [hoverIdx, setHoverIdx] = useState<number>(-1);

  const [q, setQ] = useState("");
  const [list, setList] = useState<StockSearchItem[]>([]);

  const chartHostRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);

  useEffect(() => {
    const ac = new AbortController();
    const t = setTimeout(() => {
      api
        .searchStocks(q, 40, ac.signal)
        .then((r) => setList(r.items))
        .catch(() => {});
    }, 100);
    return () => {
      clearTimeout(t);
      ac.abort();
    };
  }, [q]);

  const startParam = useMemo(() => RANGES.find((r) => r.id === rangeId)?.start, [rangeId]);

  useEffect(() => {
    const ac = new AbortController();
    setLoading(true);
    setErr(null);
    api
      .stockChart(securityId, { source, role, sleeve, start: startParam, adjusted }, ac.signal)
      .then((res) => {
        setData(res);
        setHoverIdx(res.bars.length - 1);
      })
      .catch((e) => {
        if (e.name !== "AbortError") setErr(String(e));
      })
      .finally(() => setLoading(false));
    return () => ac.abort();
  }, [securityId, source, role, sleeve, startParam, adjusted]);

  const ind = useMemo(() => (data ? computeIndicators(data.bars, Math.max(2, kPeriod)) : null), [data, kPeriod]);

  useEffect(() => {
    const host = chartHostRef.current;
    if (!host || !data || !ind || data.bars.length === 0) return;

    const idxMap = new Map<string, number>();
    data.bars.forEach((b, i) => idxMap.set(b.time, i));

    const toLine = (arr: Array<number | null>) =>
      data.bars.map((b, i) =>
        arr[i] !== null && arr[i] !== undefined ? { time: b.time as Time, value: arr[i]! } : { time: b.time as Time },
      );

    const chart = createChart(host, {
      width: host.clientWidth,
      height: 640,
      layout: {
        attributionLogo: false,
        background: { type: ColorType.Solid, color: "#0D1017" },
        textColor: "#8492A6",
        fontFamily: '"JetBrains Mono", monospace',
        fontSize: 11,
        panes: {
          separatorColor: "#222938",
          separatorHoverColor: "#38BDF8",
          enableResize: true,
        },
      },
      grid: {
        vertLines: { color: "#171D2B" },
        horzLines: { color: "#171D2B" },
      },
      crosshair: {
        mode: CrosshairMode.Normal,
        vertLine: { color: "#38BDF8", width: 1, style: 2, labelBackgroundColor: "#172033" },
        horzLine: { color: "#38BDF8", width: 1, style: 2, labelBackgroundColor: "#172033" },
      },
      rightPriceScale: { borderColor: "#222938", minimumWidth: 76 },
      timeScale: { borderColor: "#222938", timeVisible: false },
    });
    chartRef.current = chart;

    // Pane 0: Split-adjusted OHLC Candlesticks + Overlays
    const candles = chart.addSeries(
      CandlestickSeries,
      {
        upColor: "#10B981",
        downColor: "#EF4444",
        borderUpColor: "#10B981",
        borderDownColor: "#EF4444",
        wickUpColor: "#10B981",
        wickDownColor: "#EF4444",
      },
      0,
    );
    candles.setData(
      data.bars.map((b) =>
        b.open !== null && b.high !== null && b.low !== null && b.close !== null
          ? { time: b.time as Time, open: b.open, high: b.high, low: b.low, close: b.close }
          : { time: b.time as Time },
      ),
    );

    if (showSma2060) {
      chart
        .addSeries(LineSeries, { color: "#38BDF8", lineWidth: 1, priceLineVisible: false, lastValueVisible: false }, 0)
        .setData(toLine(data.bars.map((b) => b.sma20)));
      chart
        .addSeries(LineSeries, { color: "#F59E0B", lineWidth: 1, priceLineVisible: false, lastValueVisible: false }, 0)
        .setData(toLine(data.bars.map((b) => b.sma60)));
    }
    if (showSmaK) {
      chart
        .addSeries(LineSeries, { color: "#EC4899", lineWidth: 2, priceLineVisible: false, lastValueVisible: false }, 0)
        .setData(toLine(ind.smaK));
    }
    if (showEmaK) {
      chart
        .addSeries(LineSeries, { color: "#22D3EE", lineWidth: 1, lineStyle: 2, priceLineVisible: false, lastValueVisible: false }, 0)
        .setData(toLine(ind.emaK));
    }
    if (showBb) {
      chart
        .addSeries(LineSeries, { color: "rgba(148,163,184,0.55)", lineWidth: 1, lineStyle: 2, priceLineVisible: false, lastValueVisible: false }, 0)
        .setData(toLine(ind.bbUpper));
      chart
        .addSeries(LineSeries, { color: "rgba(148,163,184,0.55)", lineWidth: 1, lineStyle: 2, priceLineVisible: false, lastValueVisible: false }, 0)
        .setData(toLine(ind.bbLower));
    }

    let nextPane = 1;
    const stretch: number[] = [3.6];

    // Pane 1: Volume
    const vol = chart.addSeries(
      HistogramSeries,
      { priceFormat: { type: "volume" }, priceLineVisible: false, lastValueVisible: false },
      nextPane++,
    );
    vol.setData(
      data.bars.map((b) =>
        b.volume !== null
          ? {
              time: b.time as Time,
              value: b.volume,
              color: (b.close ?? 0) >= (b.open ?? 0) ? "rgba(16,185,129,0.45)" : "rgba(239,68,68,0.45)",
            }
          : { time: b.time as Time },
      ),
    );
    stretch.push(0.8);

    // Optional Technical Oscillator Pane (RSI / MFI / MSI / MACD / Vol20)
    if (osc !== "none") {
      const pIdx = nextPane++;
      stretch.push(1.0);
      if (osc === "rsi" || osc === "mfi") {
        const s = chart.addSeries(
          LineSeries,
          { color: osc === "rsi" ? "#F472B6" : "#34D399", lineWidth: 1, priceLineVisible: false, lastValueVisible: false },
          pIdx,
        );
        s.setData(toLine(osc === "rsi" ? ind.rsi : ind.mfi));
        s.createPriceLine({ price: 70, color: "rgba(239,68,68,0.45)", lineWidth: 1, lineStyle: 2, axisLabelVisible: false });
        s.createPriceLine({ price: 30, color: "rgba(16,185,129,0.45)", lineWidth: 1, lineStyle: 2, axisLabelVisible: false });
      } else if (osc === "msi") {
        const s = chart.addSeries(
          LineSeries,
          { color: "#38BDF8", lineWidth: 1, priceLineVisible: false, lastValueVisible: false },
          pIdx,
        );
        s.setData(toLine(ind.msi));
        s.createPriceLine({ price: 0, color: "#334155", lineWidth: 1, lineStyle: 2, axisLabelVisible: false });
      } else if (osc === "macd") {
        chart
          .addSeries(HistogramSeries, { priceLineVisible: false, lastValueVisible: false }, pIdx)
          .setData(
            data.bars.map((b, i) =>
              ind.macdHist[i] !== null
                ? { time: b.time as Time, value: ind.macdHist[i]!, color: ind.macdHist[i]! >= 0 ? "rgba(16,185,129,0.5)" : "rgba(239,68,68,0.5)" }
                : { time: b.time as Time },
            ),
          );
        chart
          .addSeries(LineSeries, { color: "#38BDF8", lineWidth: 1, priceLineVisible: false, lastValueVisible: false }, pIdx)
          .setData(toLine(ind.macdLine));
        chart
          .addSeries(LineSeries, { color: "#F59E0B", lineWidth: 1, priceLineVisible: false, lastValueVisible: false }, pIdx)
          .setData(toLine(ind.macdSig));
      } else if (osc === "vol20") {
        chart
          .addSeries(LineSeries, { color: "#F59E0B", lineWidth: 1, priceLineVisible: false, lastValueVisible: false }, pIdx)
          .setData(toLine(ind.vol20));
      }
    }

    // Model Rank% Pane
    if (data.bars.some((b) => b.rank_pct !== null)) {
      chart
        .addSeries(LineSeries, { color: "#A78BFA", lineWidth: 1, priceLineVisible: false, lastValueVisible: false }, nextPane++)
        .setData(toLine(data.bars.map((b) => b.rank_pct)));
      stretch.push(0.95);
    }

    // Sleeve Weight% Pane
    if (data.bars.some((b) => b.weight_pct !== null)) {
      chart
        .addSeries(HistogramSeries, { priceLineVisible: false, lastValueVisible: false }, nextPane++)
        .setData(
          data.bars.map((b) =>
            b.weight_pct !== null
              ? { time: b.time as Time, value: b.weight_pct, color: b.weight_pct >= 0 ? "#10B981" : "#EF4444" }
              : { time: b.time as Time },
          ),
        );
      stretch.push(0.9);
    }

    const panes = chart.panes();
    stretch.forEach((f, i) => panes[i]?.setStretchFactor(f));
    chart.timeScale().fitContent();

    chart.subscribeCrosshairMove((param) => {
      if (!param.time) return;
      const i = idxMap.get(String(param.time));
      if (i !== undefined) setHoverIdx(i);
    });

    const ro = new ResizeObserver(() => {
      if (host.clientWidth > 0) chart.applyOptions({ width: host.clientWidth });
    });
    ro.observe(host);

    return () => {
      ro.disconnect();
      chart.remove();
      chartRef.current = null;
    };
  }, [data, ind, showSma2060, showSmaK, showEmaK, showBb, osc]);

  const hi = data && hoverIdx >= 0 && hoverIdx < data.bars.length ? hoverIdx : (data ? data.bars.length - 1 : -1);
  const activeBar = data && hi >= 0 ? data.bars[hi] : null;

  return (
    <div className="grid grid-cols-12 gap-3">
      {/* Left Stock Universe Browser */}
      <aside className="col-span-12 lg:col-span-3 xl:col-span-2 term-panel flex flex-col overflow-hidden h-[752px]">
        <div className="border-b border-[#222938] p-2">
          <div className="relative">
            <Search className="pointer-events-none absolute left-2 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-500" />
            <input
              value={q}
              onChange={(e) => setQ(e.target.value)}
              placeholder="Filter ticker / name / ID"
              className="term-input h-7 w-full pl-7 pr-2 font-mono-num text-[11px]"
            />
          </div>
        </div>
        <div className="flex-1 overflow-y-auto divide-y divide-[#1A202E]">
          {list.map((it) => {
            const selected = it.security_id === securityId;
            return (
              <button
                key={it.security_id}
                onClick={() => onSelectStock(it)}
                className={`flex w-full items-center justify-between gap-2 px-2.5 py-1.5 text-left transition-colors ${
                  selected ? "bg-sky-500/15 border-l-2 border-l-sky-400" : "hover:bg-[#161C28]"
                }`}
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5">
                    <span className="font-mono-num text-xs font-semibold text-slate-100">{it.ticker}</span>
                    <span className="font-mono-num text-[10px] text-slate-500">{it.security_id}</span>
                  </div>
                  <div className="truncate text-[10px] text-slate-400">{it.comnam}</div>
                </div>
                <span className="shrink-0 font-mono-num text-[10px] text-slate-500">{it.sector.split("_")[0]}</span>
              </button>
            );
          })}
        </div>
      </aside>

      {/* Main Candlestick Workbench */}
      <section className="col-span-12 lg:col-span-9 xl:col-span-10 flex flex-col gap-2 min-w-0">
        {/* Header Metadata & Ranges */}
        <div className="term-panel px-3 py-2 flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-3">
            <div>
              <div className="flex items-center gap-2">
                <span className="font-mono-num text-base font-bold text-slate-100">{data?.meta.ticker ?? securityId}</span>
                <span className="rounded bg-[#1B2233] px-1.5 py-0.5 font-mono-num text-[10px] text-sky-300">
                  PERMNO {securityId}
                </span>
                <span className="rounded bg-[#181F2D] px-1.5 py-0.5 font-mono-num text-[10px] text-slate-300">
                  {data?.meta.sector ?? "—"}
                </span>
              </div>
              <div className="text-[11px] text-slate-400">
                {data?.meta.comnam}
                {data?.meta.tickers_all?.includes(",") && (
                  <span className="ml-2 font-mono-num text-[10px] text-slate-500">History: {data.meta.tickers_all}</span>
                )}
              </div>
            </div>

            {data && (
              <div className="flex flex-wrap items-center gap-3.5 border-l border-[#222938] pl-3 font-mono-num text-[11px]">
                <div>
                  <div className="text-[9px] uppercase text-slate-500">Close</div>
                  <div className="text-slate-100 font-semibold">${fmt(data.stats.last_close, 2)}</div>
                </div>
                <div>
                  <div className="text-[9px] uppercase text-slate-500">Period Ret</div>
                  <div className={(data.stats.period_return_pct ?? 0) >= 0 ? "text-emerald-400" : "text-rose-400"}>
                    {(data.stats.period_return_pct ?? 0) >= 0 ? "+" : ""}
                    {fmt(data.stats.period_return_pct, 1, "%")}
                  </div>
                </div>
                <div>
                  <div className="text-[9px] uppercase text-slate-500">Ann Vol</div>
                  <div className="text-slate-200">{fmt(data.stats.ann_vol_pct, 1, "%")}</div>
                </div>
                <div>
                  <div className="text-[9px] uppercase text-slate-500">ADV20</div>
                  <div className="text-slate-200">${fmt(data.stats.adv20_musd, 1, "M")}</div>
                </div>
                <div>
                  <div className="text-[9px] uppercase text-slate-500">Avg Rank%</div>
                  <div className="text-violet-300">{fmt(data.stats.mean_rank_pct, 1, "%")}</div>
                </div>
              </div>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {RANGES.map((r) => (
              <button
                key={r.id}
                onClick={() => setRangeId(r.id)}
                className={`h-6 px-2 rounded-[3px] font-mono-num text-[11px] border ${
                  rangeId === r.id
                    ? "bg-sky-500/20 border-sky-400/70 text-sky-300"
                    : "bg-[#0C0F16] border-[#242C3D] text-slate-400 hover:text-slate-200"
                }`}
              >
                {r.label}
              </button>
            ))}
            <button
              onClick={() => setAdjusted((v) => !v)}
              className={`h-6 px-2 rounded-[3px] font-mono-num text-[11px] border ${
                adjusted ? "bg-emerald-500/15 border-emerald-500/50 text-emerald-300" : "bg-[#0C0F16] border-[#242C3D] text-slate-400"
              }`}
            >
              {adjusted ? "SPLIT-ADJ" : "RAW PX"}
            </button>
            {activeBar && (
              <button
                onClick={() => onInspectDate3D(activeBar.time, securityId)}
                className="inline-flex h-6 items-center gap-1 rounded-[3px] border border-cyan-500/50 bg-cyan-500/15 px-2 font-mono-num text-[11px] text-cyan-300 hover:bg-cyan-500/25"
              >
                <Box className="h-3 w-3" /> 3D @ {activeBar.time}
              </button>
            )}
          </div>
        </div>

        {/* Technical Indicator Controls (Overlays + Oscillator Sub-Pane) */}
        <div className="term-panel px-3 py-1.5 flex flex-wrap items-center justify-between gap-2 font-mono-num text-[11px]">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-[10px] uppercase text-slate-500">Overlays:</span>
            <button
              onClick={() => setShowSma2060((v) => !v)}
              className={`h-6 px-2 rounded-[3px] border ${
                showSma2060 ? "bg-sky-500/20 border-sky-400/60 text-sky-300" : "bg-[#0C0F16] border-[#242C3D] text-slate-400"
              }`}
            >
              SMA 20/60
            </button>
            <button
              onClick={() => setShowSmaK((v) => !v)}
              className={`h-6 px-2 rounded-[3px] border ${
                showSmaK ? "bg-pink-500/20 border-pink-400/60 text-pink-300" : "bg-[#0C0F16] border-[#242C3D] text-slate-400"
              }`}
            >
              SMA({kPeriod})
            </button>
            <button
              onClick={() => setShowEmaK((v) => !v)}
              className={`h-6 px-2 rounded-[3px] border ${
                showEmaK ? "bg-cyan-500/20 border-cyan-400/60 text-cyan-300" : "bg-[#0C0F16] border-[#242C3D] text-slate-400"
              }`}
            >
              EMA({kPeriod})
            </button>
            <button
              onClick={() => setShowBb((v) => !v)}
              className={`h-6 px-2 rounded-[3px] border ${
                showBb ? "bg-slate-600/30 border-slate-400/60 text-slate-200" : "bg-[#0C0F16] border-[#242C3D] text-slate-400"
              }`}
            >
              BB(20,2σ)
            </button>
            <label className="flex items-center gap-1 text-slate-400 ml-1">
              <span className="text-[10px]">k=</span>
              <input
                type="number"
                min={2}
                max={252}
                value={kPeriod}
                onChange={(e) => setKPeriod(Math.max(2, Math.min(252, Number(e.target.value) || 20)))}
                className="term-input h-6 w-14 px-1.5 text-[11px]"
              />
            </label>
          </div>

          <div className="flex flex-wrap items-center gap-1">
            <span className="text-[10px] uppercase text-slate-500 mr-1">Oscillator:</span>
            {(
              [
                ["rsi", "RSI(14)"],
                ["mfi", "MFI(14)"],
                ["msi", `MSI(${kPeriod})`],
                ["macd", "MACD"],
                ["vol20", "Vol20%"],
                ["none", "Off"],
              ] as Array<[OscType, string]>
            ).map(([id, lbl]) => (
              <button
                key={id}
                onClick={() => setOsc(id)}
                className={`h-6 px-2 rounded-[3px] border text-[10px] ${
                  osc === id
                    ? "bg-violet-500/20 border-violet-400/70 text-violet-300"
                    : "bg-[#0C0F16] border-[#242C3D] text-slate-400"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>

        {/* Live OHLCV + Indicator + Model Crosshair Telemetry */}
        <div className="term-panel px-3 py-1.5 flex flex-wrap items-center justify-between gap-2 font-mono-num text-[11px] bg-[#0D1119]">
          {activeBar && ind ? (
            <div className="flex flex-wrap items-center gap-3">
              <span className="font-semibold text-sky-300">{activeBar.time}</span>
              <span><span className="text-slate-500">O </span>{fmt(activeBar.open, 2)}</span>
              <span><span className="text-slate-500">H </span>{fmt(activeBar.high, 2)}</span>
              <span><span className="text-slate-500">L </span>{fmt(activeBar.low, 2)}</span>
              <span>
                <span className="text-slate-500">C </span>
                <span className={(activeBar.close ?? 0) >= (activeBar.open ?? 0) ? "text-emerald-400" : "text-rose-400"}>
                  {fmt(activeBar.close, 2)}
                </span>
              </span>
              {osc === "rsi" && <span className="text-pink-300">RSI {fmt(ind.rsi[hi], 1)}</span>}
              {osc === "mfi" && <span className="text-emerald-300">MFI {fmt(ind.mfi[hi], 1)}</span>}
              {osc === "msi" && <span className="text-sky-300">MSI({kPeriod}) {fmt(ind.msi[hi], 2)}σ</span>}
              {osc === "macd" && <span className="text-sky-300">MACD {fmt(ind.macdLine[hi], 2)}</span>}
              {osc === "vol20" && <span className="text-amber-300">Vol20 {fmt(ind.vol20[hi], 1, "%")}</span>}
              <span className="text-violet-300">
                <span className="text-slate-500">SCORE </span>
                {fmt(activeBar.score, 3)} ({fmt(activeBar.rank_pct, 1, "%")})
              </span>
              <span className={(activeBar.weight_pct ?? 0) >= 0 ? "text-emerald-400" : "text-rose-400"}>
                <span className="text-slate-500">WT </span>
                {fmt(activeBar.weight_pct, 3, "%")}
              </span>
            </div>
          ) : (
            <span className="text-slate-500">Hover chart for OHLCV & indicator readout</span>
          )}
          <div className="flex items-center gap-2.5 text-[10px] text-slate-500">
            {showSma2060 && <span><span className="inline-block h-1.5 w-2.5 bg-sky-400 mr-1 align-middle" />SMA20</span>}
            {showSma2060 && <span><span className="inline-block h-1.5 w-2.5 bg-amber-400 mr-1 align-middle" />SMA60</span>}
            {showSmaK && <span><span className="inline-block h-1.5 w-2.5 bg-pink-400 mr-1 align-middle" />SMA{kPeriod}</span>}
            {showEmaK && <span><span className="inline-block h-1.5 w-2.5 bg-cyan-400 mr-1 align-middle" />EMA{kPeriod}</span>}
          </div>
        </div>

        {/* Chart Host */}
        <div className="term-panel relative h-[642px] overflow-hidden">
          {loading && (
            <div className="absolute inset-0 z-10 flex items-center justify-center bg-[#090B10]/70 font-mono-num text-xs text-sky-300">
              Loading DuckDB OHLCV & signals...
            </div>
          )}
          {err && <div className="p-4 font-mono-num text-xs text-rose-400">{err}</div>}
          <div ref={chartHostRef} className="h-[640px] w-full" />
        </div>
      </section>
    </div>
  );
}
