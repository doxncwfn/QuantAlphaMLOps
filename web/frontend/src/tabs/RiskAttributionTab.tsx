import { useEffect, useMemo, useState } from "react";
import type { EChartsCoreOption } from "echarts";
import { EChartBox } from "../components/EChartBox";
import { api, fmt } from "../lib/api";
import type { RiskAttributionResponse } from "../lib/types";

interface RiskAttributionTabProps {
  source: string;
  activeSleeve: string;
  onJumpToSleeve: (sleeve: string) => void;
}

const BPS_COLS: Array<[string, string]> = [
  ["Sh_0bps", "0 bps"],
  ["Sh_2bps", "2 bps"],
  ["Sh_5bps", "5 bps"],
  ["Sh_7.5bps", "7.5 bps"],
  ["Sh_10bps", "10 bps"],
  ["Sh_15bps", "15 bps"],
];

export function RiskAttributionTab({ source, activeSleeve, onJumpToSleeve }: RiskAttributionTabProps) {
  const [data, setData] = useState<RiskAttributionResponse | null>(null);
  const [ff6Idx, setFf6Idx] = useState(0);
  const [secIdx, setSecIdx] = useState(0);
  const [foldCost, setFoldCost] = useState<"Net5" | "Net2">("Net5");

  useEffect(() => {
    const ac = new AbortController();
    api
      .riskAttribution(source, ac.signal)
      .then((res) => {
        setData(res);
        const matchF = res.ff6.findIndex((x) => x.strategy === activeSleeve);
        if (matchF >= 0) setFf6Idx(matchF);
      })
      .catch(() => {});
    return () => ac.abort();
  }, [source, activeSleeve]);

  // 1. Pareto Frontier: Daily 1-Way Turnover % vs Net@5 Sharpe
  const paretoOpt: EChartsCoreOption = useMemo(() => {
    if (!data?.pareto.length) return {};
    const groups = Array.from(new Set(data.pareto.map((r) => r.group)));
    const colors = ["#38BDF8", "#10B981", "#F59E0B", "#A78BFA", "#FB7185", "#22D3EE"];
    return {
      backgroundColor: "#0D1017",
      grid: { left: 54, right: 20, top: 44, bottom: 40 },
      tooltip: {
        backgroundColor: "#111622",
        borderColor: "#2C374F",
        textStyle: { color: "#E6EDF7", fontFamily: '"JetBrains Mono", monospace', fontSize: 11 },
        formatter: (p: unknown) => {
          const item = (p as { data: { meta: RiskAttributionResponse["pareto"][number] } }).data.meta;
          return `<b>${item.strategy}</b><br/>Group: ${item.group}<br/>Net@5 Sh: <b style="color:#38BDF8">${fmt(item.net5_sharpe, 2)}</b> · Gross: ${fmt(item.gross_sharpe, 2)}<br/>1-Way Turn: <b>${fmt(item.daily_1way_pct, 2, "%/d")}</b> · BE: ${fmt(item.breakeven_bps, 1, " bps")}<br/>${item.has_weights ? '<span style="color:#10B981">Click to open in Strategy Lab</span>' : ""}`;
        },
      },
      legend: { top: 4, left: 8, textStyle: { color: "#94A3B8", fontSize: 10 }, type: "scroll" },
      xAxis: {
        type: "value",
        name: "Daily 1-Way Turnover (%)",
        nameLocation: "middle",
        nameGap: 24,
        nameTextStyle: { color: "#8492A6", fontSize: 10 },
        splitLine: { lineStyle: { color: "#171D2B" } },
        axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
      },
      yAxis: {
        type: "value",
        name: "Net@5 Sharpe",
        nameLocation: "middle",
        nameGap: 36,
        nameTextStyle: { color: "#8492A6", fontSize: 10 },
        splitLine: { lineStyle: { color: "#171D2B" } },
        axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
      },
      series: groups.map((g, gi) => ({
        name: g,
        type: "scatter",
        symbolSize: (val: number[]) => Math.max(8, Math.min(20, (val[2] ?? 4) * 2.1)),
        itemStyle: { color: colors[gi % colors.length], opacity: 0.85 },
        data: data.pareto
          .filter((r) => r.group === g)
          .map((r) => ({
            value: [r.daily_1way_pct ?? 0, r.net5_sharpe ?? 0, r.cagr5_pct ?? 4],
            meta: r,
          })),
        ...(gi === 0
          ? {
              markArea: {
                silent: true,
                itemStyle: { color: "rgba(16,185,129,0.06)", borderColor: "rgba(16,185,129,0.25)", borderWidth: 1 },
                label: { color: "#10B981", fontSize: 9, position: "insideTopLeft" },
                data: [[{ name: "GoalPass Zone (Turn<30%, Sh5>1.0)", xAxis: 0, yAxis: 1.0 }, { xAxis: 30, yAxis: 2.4 }]],
              },
            }
          : {}),
      })),
    };
  }, [data]);

  // 2. Cost Sensitivity Curve (0 .. 15 bps)
  const costOpt: EChartsCoreOption = useMemo(() => {
    if (!data?.cost_grid.length) return {};
    const rows = data.cost_grid.slice(0, 7);
    const colors = ["#38BDF8", "#10B981", "#F59E0B", "#A78BFA", "#FB7185", "#22D3EE", "#94A3B8"];
    return {
      backgroundColor: "#0D1017",
      grid: { left: 52, right: 20, top: 44, bottom: 28 },
      tooltip: {
        trigger: "axis",
        backgroundColor: "#111622",
        borderColor: "#2C374F",
        textStyle: { color: "#E6EDF7", fontFamily: '"JetBrains Mono", monospace', fontSize: 11 },
      },
      legend: { top: 4, left: 8, type: "scroll", textStyle: { color: "#94A3B8", fontSize: 10 } },
      xAxis: {
        type: "category",
        data: BPS_COLS.map(([, lbl]) => lbl),
        axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
        axisLine: { lineStyle: { color: "#222938" } },
      },
      yAxis: {
        type: "value",
        name: "Sharpe",
        nameLocation: "middle",
        nameGap: 34,
        nameTextStyle: { color: "#8492A6", fontSize: 10 },
        splitLine: { lineStyle: { color: "#171D2B" } },
        axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
      },
      series: rows.map((r, i) => ({
        name: String(r.Strategy ?? r.strategy ?? `S${i}`),
        type: "line",
        smooth: 0.15,
        data: BPS_COLS.map(([k]) => r[k] ?? null),
        lineStyle: { color: colors[i % colors.length], width: 2 },
        itemStyle: { color: colors[i % colors.length] },
        ...(i === 0
          ? {
              markLine: {
                silent: true,
                symbol: "none",
                lineStyle: { color: "#475569", type: "dashed" },
                data: [{ yAxis: 0 }, { yAxis: 1.0 }],
              },
            }
          : {}),
      })),
    };
  }, [data]);

  // 3. Fama-French 6-Factor Betas
  const activeFf6 = data?.ff6[ff6Idx] ?? null;
  const ff6Opt: EChartsCoreOption = useMemo(() => {
    if (!activeFf6) return {};
    const factors = ["MKT", "SMB", "HML", "RMW", "CMA", "MOM"] as const;
    const vals = factors.map((f) => activeFf6[f] ?? 0);
    return {
      backgroundColor: "#0D1017",
      grid: { left: 52, right: 20, top: 18, bottom: 26 },
      tooltip: {
        trigger: "axis",
        backgroundColor: "#111622",
        borderColor: "#2C374F",
        textStyle: { color: "#E6EDF7", fontFamily: '"JetBrains Mono", monospace', fontSize: 11 },
      },
      xAxis: {
        type: "value",
        splitLine: { lineStyle: { color: "#171D2B" } },
        axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
      },
      yAxis: {
        type: "category",
        data: [...factors],
        axisLabel: { color: "#CBD5E1", fontFamily: '"JetBrains Mono", monospace', fontSize: 11 },
        axisLine: { lineStyle: { color: "#222938" } },
      },
      series: [
        {
          type: "bar",
          data: vals.map((v) => ({ value: v, itemStyle: { color: v >= 0 ? "#38BDF8" : "#FB7185" } })),
          label: { show: true, position: "right", color: "#CBD5E1", fontSize: 10, fontFamily: '"JetBrains Mono", monospace' },
        },
      ],
    };
  }, [activeFf6]);

  // 4. 12-Sector Net Exposure
  const activeSec = data?.sectors[secIdx] ?? null;
  const sectorOpt: EChartsCoreOption = useMemo(() => {
    if (!activeSec) return {};
    const keys = Object.keys(activeSec).filter((k) => k !== "Strategy" && typeof activeSec[k] === "number");
    return {
      backgroundColor: "#0D1017",
      grid: { left: 148, right: 28, top: 14, bottom: 38 },
      tooltip: {
        trigger: "axis",
        backgroundColor: "#111622",
        borderColor: "#2C374F",
        textStyle: { color: "#E6EDF7", fontFamily: '"JetBrains Mono", monospace', fontSize: 11 },
      },
      xAxis: {
        type: "value",
        name: "Mean Net Weight (%)",
        nameLocation: "middle",
        nameGap: 22,
        nameTextStyle: { color: "#8492A6", fontSize: 10 },
        splitLine: { lineStyle: { color: "#171D2B" } },
        axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
      },
      yAxis: {
        type: "category",
        data: keys,
        axisLabel: { color: "#CBD5E1", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
        axisLine: { lineStyle: { color: "#222938" } },
      },
      series: [
        {
          type: "bar",
          data: keys.map((k) => {
            const v = Number(activeSec[k] ?? 0);
            return { value: v, itemStyle: { color: v >= 0 ? "#10B981" : "#EF4444" } };
          }),
        },
      ],
    };
  }, [activeSec]);

  // 5. 14-Fold Walk-Forward Stability Heatmap
  const foldOpt: EChartsCoreOption = useMemo(() => {
    if (!data?.folds.length) return {};
    const foldCols = Array.from({ length: 14 }, (_, i) => `fold_${String(i + 1).padStart(2, "0")}`);
    const filtered = data.folds.filter((r) => {
      if (!("Cost" in r)) return foldCost === "Net5";
      return String(r.Cost) === foldCost;
    });
    const rows = (filtered.length ? filtered : data.folds).slice(0, 12);
    const yLabels = rows.map((r) => String(r.Strategy ?? ""));
    const pts: Array<[number, number, number]> = [];
    rows.forEach((r, yi) => {
      foldCols.forEach((fc, xi) => {
        const v = r[fc];
        if (typeof v === "number") pts.push([xi, yi, +v.toFixed(2)]);
      });
    });
    return {
      backgroundColor: "#0D1017",
      grid: { left: 215, right: 50, top: 14, bottom: 26 },
      tooltip: {
        backgroundColor: "#111622",
        borderColor: "#2C374F",
        textStyle: { color: "#E6EDF7", fontFamily: '"JetBrains Mono", monospace', fontSize: 11 },
        formatter: (p: unknown) => {
          const [xi, yi, v] = (p as { value: [number, number, number] }).value;
          const caveat = xi === 0 ? "<br/><span style='color:#F59E0B'>Note: fold_01 has ~18 post-warmup OOS days</span>" : "";
          return `<b>${yLabels[yi]}</b> · ${foldCols[xi]}<br/>Sharpe (${foldCost}): <b>${v.toFixed(2)}</b>${caveat}`;
        },
      },
      xAxis: {
        type: "category",
        data: foldCols.map((f) => f.replace("fold_", "F")),
        axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
      },
      yAxis: {
        type: "category",
        data: yLabels,
        axisLabel: { color: "#CBD5E1", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
      },
      visualMap: {
        min: -1.5,
        max: 3.5,
        calculable: true,
        hoverLink: true,
        orient: "vertical",
        right: 4,
        top: "center",
        itemHeight: 165,
        textStyle: { color: "#8492A6", fontSize: 9 },
        inRange: { color: ["#991B1B", "#EF4444", "#1E293B", "#047857", "#10B981", "#34D399"] },
        outOfRange: { color: ["rgba(9,11,16,0.02)"], opacity: 0.02 },
      },
      series: [
        {
          type: "heatmap",
          data: pts,
          label: { show: true, fontSize: 9, color: "#E6EDF7", fontFamily: '"JetBrains Mono", monospace' },
          emphasis: {
            itemStyle: { opacity: 1, borderColor: "#E6EDF7", borderWidth: 1 },
            label: { opacity: 1 },
          },
        },
      ],
    };
  }, [data, foldCost]);

  return (
    <div className="flex flex-col gap-3">
      {/* Row 1: Pareto Frontier + Cost Sensitivity Curve */}
      <div className="grid grid-cols-12 gap-3">
        <div className="col-span-12 lg:col-span-6 term-panel p-2.5">
          <div className="mb-1 flex items-center justify-between font-mono-num text-[11px]">
            <span className="font-semibold text-slate-200 uppercase">Turnover vs Net@5 Sharpe Pareto Frontier</span>
            <span className="text-[10px] text-slate-400">Size = CAGR5 · Click weight-backed sleeve → Lab</span>
          </div>
          <EChartBox
            option={paretoOpt}
            height={280}
            onChartClick={(p) => {
              const meta = (p.data as { meta?: RiskAttributionResponse["pareto"][number] } | undefined)?.meta;
              if (meta?.has_weights) onJumpToSleeve(meta.strategy);
            }}
          />
        </div>

        <div className="col-span-12 lg:col-span-6 term-panel p-2.5">
          <div className="mb-1 flex items-center justify-between font-mono-num text-[11px]">
            <span className="font-semibold text-slate-200 uppercase">Cost Sensitivity Decay (0 – 15 bps)</span>
            <span className="text-[10px] text-slate-400">Linear Transaction Cost Sweep</span>
          </div>
          <EChartBox option={costOpt} height={280} />
        </div>
      </div>

      {/* Row 2: FF6 Attribution + 12-Sector Net Exposure */}
      <div className="grid grid-cols-12 gap-3">
        <div className="col-span-12 lg:col-span-6 term-panel p-2.5">
          <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 font-mono-num text-[11px]">
            <div>
              <span className="font-semibold text-slate-200 uppercase">Fama-French 6-Factor Attribution</span>
              {activeFf6 && (
                <span className="ml-2 text-emerald-400">
                  α5={fmt(activeFf6.alpha5_pct ?? activeFf6.alpha2_pct, 2, "%")} (t={fmt(activeFf6.alpha5_t ?? activeFf6.alpha2_t, 2)}) · R²={fmt(activeFf6.r2, 3)}
                </span>
              )}
            </div>
            <select
              value={ff6Idx}
              onChange={(e) => setFf6Idx(Number(e.target.value))}
              className="term-input h-6 px-2 text-[10px] max-w-[230px]"
            >
              {(data?.ff6 ?? []).map((f, i) => (
                <option key={f.strategy} value={i}>
                  {f.strategy}
                </option>
              ))}
            </select>
          </div>
          <EChartBox option={ff6Opt} height={235} />
        </div>

        <div className="col-span-12 lg:col-span-6 term-panel p-2.5">
          <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 font-mono-num text-[11px]">
            <span className="font-semibold text-slate-200 uppercase">12-Sector Mean Net Exposure (%)</span>
            <select
              value={secIdx}
              onChange={(e) => setSecIdx(Number(e.target.value))}
              className="term-input h-6 px-2 text-[10px] max-w-[230px]"
            >
              {(data?.sectors ?? []).map((s, i) => (
                <option key={String(s.Strategy ?? i)} value={i}>
                  {String(s.Strategy ?? `Row ${i}`)}
                </option>
              ))}
            </select>
          </div>
          <EChartBox option={sectorOpt} height={235} />
        </div>
      </div>

      {/* Row 3: 14-Fold Walk-Forward Stability Matrix */}
      <div className="term-panel p-2.5">
        <div className="mb-1.5 flex items-center justify-between font-mono-num text-[11px]">
          <div>
            <span className="font-semibold text-slate-200 uppercase">14-Fold Walk-Forward Stability Matrix</span>
            <span className="ml-2 text-[10px] text-amber-300/80">
              Note: fold_01 ~18 OOS days · Hover/drag right temperature bar to isolate matching cells
            </span>
          </div>
          <div className="flex items-center gap-1">
            {(["Net5", "Net2"] as const).map((c) => (
              <button
                key={c}
                onClick={() => setFoldCost(c)}
                className={`h-5 px-2 rounded-[3px] border text-[10px] ${
                  foldCost === c
                    ? "bg-sky-500/20 border-sky-400/70 text-sky-300"
                    : "bg-[#0C0F16] border-[#242C3D] text-slate-400"
                }`}
              >
                {c}
              </button>
            ))}
          </div>
        </div>
        <EChartBox option={foldOpt} height={295} hideUnmatchedOnVisualMapHover />
      </div>
    </div>
  );
}
