import { useEffect, useRef } from "react";
import * as echarts from "echarts";
import type { ECharts, EChartsCoreOption } from "echarts";

interface EChartBoxProps {
  option: EChartsCoreOption;
  className?: string;
  height?: number | string;
  onChartClick?: (params: echarts.ECElementEvent) => void;
  onZrClick?: (chart: ECharts, xPixel: number, yPixel: number) => void;
  onSeriesHover?: (seriesName: string | null) => void;
  hideUnmatchedOnVisualMapHover?: boolean;
}

export function EChartBox({
  option,
  className = "",
  height = 300,
  onChartClick,
  onZrClick,
  onSeriesHover,
  hideUnmatchedOnVisualMapHover = false,
}: EChartBoxProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<ECharts | null>(null);
  const onClickRef = useRef(onChartClick);
  const onZrClickRef = useRef(onZrClick);
  const onSeriesHoverRef = useRef(onSeriesHover);
  onClickRef.current = onChartClick;
  onZrClickRef.current = onZrClick;
  onSeriesHoverRef.current = onSeriesHover;

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const chart = echarts.init(el, undefined, { renderer: "canvas" });
    chartRef.current = chart;

    chart.on("click", (params) => {
      onClickRef.current?.(params as echarts.ECElementEvent);
    });
    chart.on("mouseover", (params) => {
      const sn = (params as { seriesName?: string }).seriesName;
      if (sn) onSeriesHoverRef.current?.(sn);
    });
    chart.on("globalout", () => {
      onSeriesHoverRef.current?.(null);
    });
    const zr = chart.getZr();
    const handleZr = (event: { offsetX: number; offsetY: number }) => {
      onZrClickRef.current?.(chart, event.offsetX, event.offsetY);
    };
    zr.on("click", handleZr);

    // Hide all non-matching heatmap cells when hovering the continuous visualMap temperature bar
    const highlighted = new Set<number>();
    let visualMapActive = false;
    let dimmed = false;
    const syncDim = () => {
      const wantDim = visualMapActive || highlighted.size > 0;
      if (wantDim === dimmed) return;
      dimmed = wantDim;
      const opt = chart.getOption() as { series?: Array<{ type?: string }> };
      const seriesList = Array.isArray(opt?.series) ? opt.series : [];
      const updates = seriesList.map((s) =>
        s.type === "heatmap"
          ? { itemStyle: { opacity: wantDim ? 0.03 : 1 }, label: { opacity: wantDim ? 0.03 : 1 } }
          : {},
      );
      if (updates.length > 0) {
        chart.setOption({ series: updates });
      }
    };
    const extractIndices = (payload: unknown): number[] => {
      const p = payload as {
        batch?: Array<{ dataIndex?: number | number[]; dataIndexInside?: number | number[] }>;
        dataIndex?: number | number[];
        dataIndexInside?: number | number[];
      };
      const out: number[] = [];
      const pushVal = (v?: number | number[]) => {
        if (Array.isArray(v)) out.push(...v);
        else if (typeof v === "number") out.push(v);
      };
      pushVal(p?.dataIndex);
      pushVal(p?.dataIndexInside);
      if (Array.isArray(p?.batch)) {
        for (const b of p.batch) {
          pushVal(b.dataIndex);
          pushVal(b.dataIndexInside);
        }
      }
      return out;
    };
    const onHigh = (payload: unknown) => {
      visualMapActive = true;
      const idxs = extractIndices(payload);
      idxs.forEach((i) => highlighted.add(i));
      syncDim();
    };
    const onDown = (payload: unknown) => {
      const idxs = extractIndices(payload);
      idxs.forEach((i) => highlighted.delete(i));
      if (idxs.length === 0) visualMapActive = false;
      syncDim();
    };
    const onLeave = () => {
      if (visualMapActive || highlighted.size > 0) {
        visualMapActive = false;
        highlighted.clear();
        syncDim();
      }
    };

    if (hideUnmatchedOnVisualMapHover) {
      chart.on("highlight", onHigh);
      chart.on("downplay", onDown);
      el.addEventListener("mouseleave", onLeave);
    }

    const ro = new ResizeObserver(() => {
      chart.resize();
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      zr.off("click", handleZr);
      if (hideUnmatchedOnVisualMapHover) {
        chart.off("highlight", onHigh);
        chart.off("downplay", onDown);
        el.removeEventListener("mouseleave", onLeave);
      }
      chart.dispose();
      chartRef.current = null;
    };
  }, [hideUnmatchedOnVisualMapHover]);

  useEffect(() => {
    chartRef.current?.setOption(option, { notMerge: true, lazyUpdate: true });
  }, [option]);

  return (
    <div
      ref={containerRef}
      className={className}
      style={{ width: "100%", height: typeof height === "number" ? `${height}px` : height }}
    />
  );
}
