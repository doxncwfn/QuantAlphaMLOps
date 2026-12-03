import { useEffect, useRef } from "react";
import * as echarts from "echarts";
import type { ECharts, EChartsCoreOption } from "echarts";

interface EChartBoxProps {
  option: EChartsCoreOption;
  className?: string;
  height?: number | string;
  onChartClick?: (params: echarts.ECElementEvent) => void;
  onZrClick?: (chart: ECharts, xPixel: number, yPixel: number) => void;
  hideUnmatchedOnVisualMapHover?: boolean;
}

export function EChartBox({
  option,
  className = "",
  height = 300,
  onChartClick,
  onZrClick,
  hideUnmatchedOnVisualMapHover = false,
}: EChartBoxProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<ECharts | null>(null);
  const onClickRef = useRef(onChartClick);
  const onZrClickRef = useRef(onZrClick);
  onClickRef.current = onChartClick;
  onZrClickRef.current = onZrClick;

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const chart = echarts.init(el, undefined, { renderer: "canvas" });
    chartRef.current = chart;

    chart.on("click", (params) => {
      onClickRef.current?.(params as echarts.ECElementEvent);
    });
    const zr = chart.getZr();
    const handleZr = (event: { offsetX: number; offsetY: number }) => {
      onZrClickRef.current?.(chart, event.offsetX, event.offsetY);
    };
    zr.on("click", handleZr);

    // Hide all non-matching heatmap cells when hovering the continuous visualMap temperature bar
    const highlighted = new Set<number>();
    let dimmed = false;
    const syncDim = () => {
      const wantDim = highlighted.size > 0;
      if (wantDim === dimmed) return;
      dimmed = wantDim;
      chart.setOption({
        series: [
          {
            itemStyle: { opacity: wantDim ? 0.03 : 1 },
            label: { opacity: wantDim ? 0.03 : 1 },
          },
        ],
      });
    };
    const extractIndices = (payload: unknown): number[] => {
      const p = payload as { batch?: Array<{ dataIndex?: number | number[] }> };
      if (!Array.isArray(p?.batch)) return [];
      const out: number[] = [];
      for (const b of p.batch) {
        if (Array.isArray(b.dataIndex)) out.push(...b.dataIndex);
        else if (typeof b.dataIndex === "number") out.push(b.dataIndex);
      }
      return out;
    };
    const onHigh = (payload: unknown) => {
      const idxs = extractIndices(payload);
      if (idxs.length === 0) return;
      idxs.forEach((i) => highlighted.add(i));
      syncDim();
    };
    const onDown = (payload: unknown) => {
      const idxs = extractIndices(payload);
      if (idxs.length === 0) return;
      idxs.forEach((i) => highlighted.delete(i));
      syncDim();
    };
    const onLeave = () => {
      if (highlighted.size > 0) {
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
