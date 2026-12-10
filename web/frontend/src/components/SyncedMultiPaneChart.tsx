import { useEffect, useRef, useState } from "react";
import {
  AreaSeries,
  ColorType,
  CrosshairMode,
  HistogramSeries,
  LineSeries,
  PriceScaleMode,
  createChart,
  type IChartApi,
  type LineStyle,
  type LineWidth,
  type Time,
} from "lightweight-charts";

export interface PaneSeriesSpec {
  id: string;
  label: string;
  type: "line" | "area" | "histogram";
  data: Array<number | null | undefined>;
  color: string;
  negColor?: string;
  lineWidth?: LineWidth;
  lineStyle?: LineStyle;
  areaTopColor?: string;
  areaBottomColor?: string;
  invertFilledArea?: boolean;
  priceLines?: Array<{
    price: number;
    color: string;
    lineStyle?: LineStyle;
    title?: string;
    axisLabelVisible?: boolean;
  }>;
  formatValue?: (v: number | null | undefined) => string;
  hideInLegend?: boolean;
}

export interface ChartPaneSpec {
  id: string;
  title: string;
  stretch: number;
  logScale?: boolean;
  series: PaneSeriesSpec[];
}

interface SyncedMultiPaneChartProps {
  dates: string[];
  panes: ChartPaneSpec[];
  height?: number;
  onHoverIndex?: (idx: number) => void;
}

const DEFAULT_FMT = (v: number | null | undefined) =>
  v === null || v === undefined || Number.isNaN(v) ? "—" : v.toFixed(2);

export function SyncedMultiPaneChart({
  dates,
  panes,
  height = 680,
  onHoverIndex,
}: SyncedMultiPaneChartProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const onHoverRef = useRef(onHoverIndex);
  onHoverRef.current = onHoverIndex;

  const [hoverIdx, setHoverIdx] = useState<number>(Math.max(0, dates.length - 1));
  const [paneTops, setPaneTops] = useState<number[]>([]);

  useEffect(() => {
    setHoverIdx(Math.max(0, dates.length - 1));
  }, [dates]);

  const syncPaneTops = () => {
    const chart = chartRef.current;
    if (!chart) return;
    const ps = chart.panes();
    const tops: number[] = [];
    let y = 0;
    for (let i = 0; i < ps.length; i++) {
      tops.push(y);
      y += ps[i].getHeight() + 1;
    }
    setPaneTops(tops);
  };

  useEffect(() => {
    const host = hostRef.current;
    if (!host || dates.length === 0 || panes.length === 0) return;

    const dateIdxMap = new Map<string, number>();
    dates.forEach((d, i) => dateIdxMap.set(d, i));

    const chart = createChart(host, {
      width: host.clientWidth || 800,
      height,
      layout: {
        attributionLogo: false,
        background: { type: ColorType.Solid, color: "#0D1017" },
        textColor: "#8492A6",
        fontFamily: '"JetBrains Mono", monospace',
        fontSize: 10,
        panes: {
          separatorColor: "#222938",
          separatorHoverColor: "#38BDF8",
          enableResize: true,
        },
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
        minimumWidth: 80,
      },
      timeScale: {
        borderColor: "#222938",
        timeVisible: false,
        rightOffset: 2,
      },
    });
    chartRef.current = chart;

    panes.forEach((pane, pIdx) => {
      pane.series.forEach((s) => {
        if (s.type === "line") {
          const apiS = chart.addSeries(
            LineSeries,
            {
              color: s.color,
              lineWidth: s.lineWidth ?? 1,
              lineStyle: s.lineStyle ?? 0,
              priceLineVisible: false,
              lastValueVisible: false,
            },
            pIdx,
          );
          apiS.setData(
            dates.map((d, i) => {
              const v = s.data[i];
              return v !== null && v !== undefined && Number.isFinite(v)
                ? { time: d as Time, value: v }
                : { time: d as Time };
            }),
          );
          s.priceLines?.forEach((pl) =>
            apiS.createPriceLine({
              price: pl.price,
              color: pl.color,
              lineWidth: 1,
              lineStyle: pl.lineStyle ?? 2,
              axisLabelVisible: pl.axisLabelVisible ?? false,
              title: pl.title ?? "",
            }),
          );
        } else if (s.type === "area") {
          const apiS = chart.addSeries(
            AreaSeries,
            {
              lineColor: s.color,
              topColor: s.areaTopColor ?? "rgba(239,68,68,0.03)",
              bottomColor: s.areaBottomColor ?? "rgba(239,68,68,0.35)",
              invertFilledArea: s.invertFilledArea ?? false,
              lineWidth: s.lineWidth ?? 2,
              priceLineVisible: false,
              lastValueVisible: false,
            },
            pIdx,
          );
          apiS.setData(
            dates.map((d, i) => {
              const v = s.data[i];
              return v !== null && v !== undefined && Number.isFinite(v)
                ? { time: d as Time, value: v }
                : { time: d as Time };
            }),
          );
          s.priceLines?.forEach((pl) =>
            apiS.createPriceLine({
              price: pl.price,
              color: pl.color,
              lineWidth: 1,
              lineStyle: pl.lineStyle ?? 2,
              axisLabelVisible: pl.axisLabelVisible ?? false,
              title: pl.title ?? "",
            }),
          );
        } else {
          const apiS = chart.addSeries(
            HistogramSeries,
            {
              color: s.color,
              priceLineVisible: false,
              lastValueVisible: false,
            },
            pIdx,
          );
          apiS.setData(
            dates.map((d, i) => {
              const v = s.data[i];
              if (v === null || v === undefined || !Number.isFinite(v)) {
                return { time: d as Time };
              }
              return {
                time: d as Time,
                value: v,
                color: s.negColor ? (v >= 0 ? s.color : s.negColor) : s.color,
              };
            }),
          );
          s.priceLines?.forEach((pl) =>
            apiS.createPriceLine({
              price: pl.price,
              color: pl.color,
              lineWidth: 1,
              lineStyle: pl.lineStyle ?? 2,
              axisLabelVisible: pl.axisLabelVisible ?? false,
              title: pl.title ?? "",
            }),
          );
        }
      });

      chart.priceScale("right", pIdx).applyOptions({
        mode: pane.logScale ? PriceScaleMode.Logarithmic : PriceScaleMode.Normal,
        minimumWidth: 80,
        scaleMargins: { top: 0.2, bottom: 0.06 },
      });
    });

    const chartPanes = chart.panes();
    panes.forEach((p, i) => chartPanes[i]?.setStretchFactor(p.stretch));
    chart.timeScale().fitContent();

    const rafId = requestAnimationFrame(syncPaneTops);

    chart.subscribeCrosshairMove((param) => {
      if (!param.time) return;
      const idx = dateIdxMap.get(String(param.time));
      if (idx !== undefined) {
        setHoverIdx(idx);
        onHoverRef.current?.(idx);
      }
    });

    const ro = new ResizeObserver(() => {
      if (host.clientWidth > 0) {
        chart.applyOptions({ width: host.clientWidth });
        syncPaneTops();
      }
    });
    ro.observe(host);

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      chart.remove();
      chartRef.current = null;
    };
  }, [dates, panes, height]);

  const hi = Math.min(Math.max(0, hoverIdx), Math.max(0, dates.length - 1));

  return (
    <div
      className="relative w-full overflow-hidden"
      style={{ height }}
      onPointerUp={syncPaneTops}
      onPointerMove={(e) => {
        if (e.buttons === 1) syncPaneTops();
      }}
    >
      <div ref={hostRef} className="w-full" style={{ height }} />
      {panes.map((pane, pIdx) => {
        const top = paneTops[pIdx];
        if (top === undefined) return null;
        const visibleSeries = pane.series.filter((s) => !s.hideInLegend);
        return (
          <div
            key={pane.id}
            style={{ top: top + 5 }}
            className="pointer-events-none absolute left-2.5 right-24 z-10 flex flex-wrap items-center gap-x-3 gap-y-0.5 font-mono-num text-[10px]"
          >
            <span
              title={pane.title}
              className="max-w-[40%] truncate rounded bg-[#0D1017]/88 px-1.5 py-0.5 font-semibold uppercase text-slate-200 border border-[#1E2534]/80"
            >
              {pane.title}
            </span>
            <div className="flex flex-wrap items-center gap-x-2.5 gap-y-0.5 rounded bg-[#0D1017]/82 px-1.5 py-0.5">
              {visibleSeries.map((s) => {
                const val = s.data[hi];
                const fn = s.formatValue ?? DEFAULT_FMT;
                return (
                  <span key={s.id} className="inline-flex items-center gap-1 whitespace-nowrap">
                    <span
                      className="inline-block h-1.5 w-2.5 rounded-[1px]"
                      style={{
                        backgroundColor: s.color,
                        opacity: s.lineStyle ? 0.85 : 1,
                      }}
                    />
                    <span className="text-slate-400">{s.label}</span>
                    <span style={{ color: s.color }} className="font-medium">
                      {fn(val)}
                    </span>
                  </span>
                );
              })}
            </div>
          </div>
        );
      })}
    </div>
  );
}
