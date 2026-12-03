import { useEffect, useMemo, useState } from "react";
import type { EChartsCoreOption } from "echarts";
import { EChartBox } from "../components/EChartBox";
import { api, fmt } from "../lib/api";
import type { SleevesTranchesResponse } from "../lib/types";

interface SleevesTranchesTabProps {
  source: string;
  role: string;
}

const STACK_COLORS = [
  "#38BDF8",
  "#10B981",
  "#F59E0B",
  "#A78BFA",
  "#FB7185",
  "#22D3EE",
  "#818CF8",
  "#34D399",
];

export function SleevesTranchesTab({ source, role }: SleevesTranchesTabProps) {
  const [data, setData] = useState<SleevesTranchesResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [ladderKey, setLadderKey] = useState<string>("");
  const [schedIdx, setSchedIdx] = useState<number>(0);
  const [matKey, setMatKey] = useState<string>("pearson");

  useEffect(() => {
    const ac = new AbortController();
    setLoading(true);
    api
      .sleevesTranches(source, role, ac.signal)
      .then((res) => {
        setData(res);
        const lKeys = Object.keys(res.ladders);
        setLadderKey(lKeys[0] ?? "");
        setSchedIdx(0);
        const mKeys = Object.keys(res.matrices);
        setMatKey(mKeys[0] ?? "pearson");
      })
      .catch(() => {})
      .finally(() => setLoading(false));
    return () => ac.abort();
  }, [source, role]);

  // 1. Architecture Value-Add Ladder
  const activeLadder = data?.ladders[ladderKey] ?? [];
  const ladderOpt: EChartsCoreOption = useMemo(() => {
    if (!activeLadder.length) return {};
    return {
      backgroundColor: "#0D1017",
      grid: { left: 52, right: 54, top: 42, bottom: 72 },
      tooltip: {
        trigger: "axis",
        backgroundColor: "#111622",
        borderColor: "#2C374F",
        textStyle: { color: "#E6EDF7", fontFamily: '"JetBrains Mono", monospace', fontSize: 11 },
      },
      legend: { top: 4, left: 8, textStyle: { color: "#CBD5E1", fontSize: 10 } },
      xAxis: {
        type: "category",
        data: activeLadder.map((r) => r.step.replace(/^\d+_/, "")),
        axisLabel: {
          color: "#94A3B8",
          fontFamily: '"JetBrains Mono", monospace',
          fontSize: 9,
          rotate: 22,
          interval: 0,
        },
        axisLine: { lineStyle: { color: "#222938" } },
      },
      yAxis: [
        {
          type: "value",
          name: "Sharpe",
          nameLocation: "middle",
          nameGap: 36,
          nameTextStyle: { color: "#8492A6", fontSize: 10 },
          splitLine: { lineStyle: { color: "#171D2B" } },
          axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
        },
        {
          type: "value",
          name: "1Way Turn %",
          nameLocation: "middle",
          nameGap: 38,
          nameTextStyle: { color: "#F59E0B", fontSize: 10 },
          splitLine: { show: false },
          axisLabel: { color: "#F59E0B", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
        },
      ],
      series: [
        {
          name: "Net@5 Sharpe",
          type: "bar",
          data: activeLadder.map((r) => r.net5_sh),
          itemStyle: { color: "#38BDF8" },
        },
        {
          name: "All-In@5 Sharpe",
          type: "bar",
          data: activeLadder.map((r) => r.allin5_sh),
          itemStyle: { color: "#10B981" },
        },
        {
          name: "Daily 1-Way Turn (%)",
          type: "line",
          yAxisIndex: 1,
          smooth: 0.15,
          data: activeLadder.map((r) => r.turn_1way_pct),
          lineStyle: { color: "#F59E0B", width: 2 },
          itemStyle: { color: "#F59E0B" },
        },
        {
          name: "MaxDD5 (%)",
          type: "line",
          yAxisIndex: 1,
          smooth: 0.15,
          data: activeLadder.map((r) => r.mdd5_pct),
          lineStyle: { color: "#EF4444", width: 1.5, type: "dashed" },
          itemStyle: { color: "#EF4444" },
        },
      ],
    };
  }, [activeLadder]);

  // 2. Staggered Tranches & Internal Trade Netting Proof (H = 1, 2, 3, 5, 10)
  const trancheOpt: EChartsCoreOption = useMemo(() => {
    if (!data?.tranche_sweep.length) return {};
    const rows = data.tranche_sweep;
    return {
      backgroundColor: "#0D1017",
      grid: { left: 52, right: 54, top: 42, bottom: 32 },
      tooltip: {
        trigger: "axis",
        backgroundColor: "#111622",
        borderColor: "#2C374F",
        textStyle: { color: "#E6EDF7", fontFamily: '"JetBrains Mono", monospace', fontSize: 11 },
      },
      legend: { top: 4, left: 8, textStyle: { color: "#CBD5E1", fontSize: 10 } },
      xAxis: {
        type: "category",
        data: rows.map((r) => r.label),
        axisLabel: { color: "#CBD5E1", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
        axisLine: { lineStyle: { color: "#222938" } },
      },
      yAxis: [
        {
          type: "value",
          name: "Sharpe",
          nameLocation: "middle",
          nameGap: 36,
          nameTextStyle: { color: "#8492A6", fontSize: 10 },
          splitLine: { lineStyle: { color: "#171D2B" } },
          axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
        },
        {
          type: "value",
          name: "Turn / Cut %",
          nameLocation: "middle",
          nameGap: 38,
          nameTextStyle: { color: "#8492A6", fontSize: 10 },
          splitLine: { show: false },
          axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
        },
      ],
      series: [
        {
          name: "Gross Sh",
          type: "bar",
          data: rows.map((r) => r.gross_sharpe),
          itemStyle: { color: "rgba(245,158,11,0.55)" },
        },
        {
          name: "Net@5 Sh",
          type: "bar",
          data: rows.map((r) => r.net5_sharpe),
          itemStyle: { color: "#38BDF8" },
        },
        {
          name: "All-In@5 Sh",
          type: "bar",
          data: rows.map((r) => r.allin5_sharpe),
          itemStyle: { color: "#10B981" },
        },
        {
          name: "1-Way Turn (%/d)",
          type: "line",
          yAxisIndex: 1,
          data: rows.map((r) => r.daily_1way_pct),
          lineStyle: { color: "#EF4444", width: 2 },
          itemStyle: { color: "#EF4444" },
        },
        {
          name: "Turnover Cut vs 1d (%)",
          type: "line",
          yAxisIndex: 1,
          data: rows.map((r) => r.turn_reduction_pct),
          lineStyle: { color: "#A78BFA", width: 2, type: "dashed" },
          itemStyle: { color: "#A78BFA" },
        },
      ],
    };
  }, [data]);

  // 3. Dynamic Sleeve Allocation Schedule (100% Stacked Area)
  const activeSched = data?.schedules[schedIdx] ?? null;
  const schedOpt: EChartsCoreOption = useMemo(() => {
    if (!activeSched) return {};
    return {
      backgroundColor: "#0D1017",
      grid: { left: 48, right: 20, top: 42, bottom: 44 },
      tooltip: {
        trigger: "axis",
        backgroundColor: "#111622",
        borderColor: "#2C374F",
        textStyle: { color: "#E6EDF7", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
      },
      legend: { top: 4, left: 8, type: "scroll", textStyle: { color: "#CBD5E1", fontSize: 10 } },
      xAxis: {
        type: "category",
        boundaryGap: false,
        data: activeSched.dates,
        axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
      },
      yAxis: {
        type: "value",
        min: 0,
        max: 100,
        name: "Alloc %",
        nameLocation: "middle",
        nameGap: 34,
        nameTextStyle: { color: "#8492A6", fontSize: 10 },
        splitLine: { lineStyle: { color: "#171D2B" } },
        axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
      },
      dataZoom: [
        { type: "inside", xAxisIndex: 0 },
        {
          type: "slider",
          xAxisIndex: 0,
          height: 16,
          bottom: 4,
          borderColor: "#222938",
          backgroundColor: "#0A0D13",
          fillerColor: "rgba(56,189,248,0.16)",
        },
      ],
      series: activeSched.constituents.map((c, i) => ({
        name: c,
        type: "line",
        stack: "alloc",
        smooth: 0.15,
        showSymbol: false,
        areaStyle: { opacity: 0.72 },
        lineStyle: { width: 1 },
        color: STACK_COLORS[i % STACK_COLORS.length],
        data: activeSched.series[c],
      })),
    };
  }, [activeSched]);

  // 4. Sleeve Complementarity Matrix
  const activeMat = data?.matrices[matKey] ?? null;
  const matOpt: EChartsCoreOption = useMemo(() => {
    if (!activeMat) return {};
    const shortLabels = activeMat.labels.map((l) => l.replace("top10_", "").replace("BetaNeu_InvVol_Buf", "BN_IV_B"));
    return {
      backgroundColor: "#0D1017",
      grid: { left: 155, right: 56, top: 12, bottom: 92 },
      tooltip: {
        backgroundColor: "#111622",
        borderColor: "#2C374F",
        textStyle: { color: "#E6EDF7", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
        formatter: (p: unknown) => {
          const [x, y, v] = (p as { value: [number, number, number] }).value;
          return `<b>${activeMat.labels[y]}</b><br/>vs <b>${activeMat.labels[x]}</b><br/>${matKey}: <b>${v.toFixed(3)}</b>`;
        },
      },
      xAxis: {
        type: "category",
        data: shortLabels,
        axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 8, rotate: 45 },
      },
      yAxis: {
        type: "category",
        data: shortLabels,
        axisLabel: { color: "#CBD5E1", fontFamily: '"JetBrains Mono", monospace', fontSize: 8 },
      },
      visualMap: {
        min: matKey === "overlap" ? 0 : 0.1,
        max: 1.0,
        calculable: true,
        hoverLink: true,
        orient: "vertical",
        right: 6,
        top: "center",
        itemHeight: 190,
        textStyle: { color: "#8492A6", fontSize: 9 },
        inRange: { color: ["#064E3B", "#0F766E", "#1E293B", "#1D4ED8", "#F59E0B", "#EF4444"] },
        outOfRange: { color: ["rgba(9,11,16,0.02)"], opacity: 0.02 },
      },
      series: [
        {
          type: "heatmap",
          data: activeMat.values,
          emphasis: { itemStyle: { opacity: 1, borderColor: "#E6EDF7", borderWidth: 1 } },
        },
      ],
    };
  }, [activeMat, matKey]);

  const tr1 = data?.tranche_sweep[0];
  const bestTr = useMemo(() => {
    if (!data?.tranche_sweep.length) return null;
    return [...data.tranche_sweep].sort((a, b) => (b.net5_sharpe ?? -99) - (a.net5_sharpe ?? -99))[0];
  }, [data]);
  const bestLadder = useMemo(() => {
    if (!activeLadder.length) return null;
    return [...activeLadder].sort((a, b) => (b.net5_sh ?? -99) - (a.net5_sh ?? -99))[0];
  }, [activeLadder]);

  return (
    <div className="flex flex-col gap-3">
      {/* Executive Proof Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-2.5 font-mono-num">
        <div className="term-panel p-2.5">
          <div className="text-[10px] uppercase text-slate-500">1-Tranche Daily Rebal ({role})</div>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="text-base font-bold text-rose-400">Net@5 {fmt(tr1?.net5_sharpe, 2)}</span>
            <span className="text-[11px] text-slate-400">Turn {fmt(tr1?.daily_1way_pct, 1, "%/d")}</span>
          </div>
          <div className="text-[10px] text-slate-500 mt-0.5">Raw alpha eaten by linear costs</div>
        </div>
        <div className="term-panel p-2.5">
          <div className="text-[10px] uppercase text-slate-500">Optimal Staggered Tranches</div>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="text-base font-bold text-sky-300">Net@5 {fmt(bestTr?.net5_sharpe, 2)}</span>
            <span className="text-[11px] text-emerald-400">
              {bestTr?.label} (−{fmt(bestTr?.turn_reduction_pct, 0, "%")} turn)
            </span>
          </div>
          <div className="text-[10px] text-slate-500 mt-0.5">Overlapping holds cross trades internally</div>
        </div>
        <div className="term-panel p-2.5">
          <div className="text-[10px] uppercase text-slate-500">Top Multi-Sleeve Ensemble</div>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="text-base font-bold text-emerald-400">Net@5 {fmt(bestLadder?.net5_sh, 2)}</span>
            <span className="text-[11px] text-slate-400">MDD {fmt(bestLadder?.mdd5_pct, 2, "%")}</span>
          </div>
          <div className="truncate text-[10px] text-slate-400 mt-0.5">{bestLadder?.strategy ?? "—"}</div>
        </div>
        <div className="term-panel p-2.5">
          <div className="text-[10px] uppercase text-slate-500">Causal Dynamic Schedules</div>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="text-base font-bold text-violet-300">{data?.schedules.length ?? 0} Ensembles</span>
            <span className="text-[11px] text-slate-400">{Object.keys(data?.matrices ?? {}).length} Corr Matrices</span>
          </div>
          <div className="text-[10px] text-slate-500 mt-0.5">ERC / MinVar regime rotation across sleeves</div>
        </div>
      </div>

      {loading && (
        <div className="term-panel p-4 text-center font-mono-num text-xs text-sky-300">
          Computing staggered tranche sweep & loading sleeve allocation schedules...
        </div>
      )}

      {/* Row 1: Architecture Value-Add Ladder + Staggered Tranche Sweep */}
      <div className="grid grid-cols-12 gap-3">
        <div className="col-span-12 xl:col-span-7 term-panel p-2.5">
          <div className="mb-1 flex flex-wrap items-center justify-between gap-2 font-mono-num text-[11px]">
            <span className="font-semibold text-slate-200 uppercase">
              1. Architecture Value-Add Ladder (Single Signal → Multi-Sleeve ERC Ensemble)
            </span>
            <div className="flex items-center gap-1">
              {Object.keys(data?.ladders ?? {}).map((lk) => (
                <button
                  key={lk}
                  onClick={() => setLadderKey(lk)}
                  className={`h-5 px-2 rounded-[3px] border text-[10px] ${
                    ladderKey === lk
                      ? "bg-sky-500/20 border-sky-400/70 text-sky-300"
                      : "bg-[#0C0F16] border-[#242C3D] text-slate-400"
                  }`}
                >
                  {lk.replace(/_/g, " ")}
                </button>
              ))}
            </div>
          </div>
          <EChartBox option={ladderOpt} height={315} />
        </div>

        <div className="col-span-12 xl:col-span-5 term-panel p-2.5">
          <div className="mb-1 flex items-center justify-between font-mono-num text-[11px]">
            <span className="font-semibold text-slate-200 uppercase">
              2. Staggered Tranches Proof (H = 1..10d · {role})
            </span>
            <span className="text-[10px] text-emerald-300">Internal Netting Cuts Turnover</span>
          </div>
          <EChartBox option={trancheOpt} height={315} />
        </div>
      </div>

      {/* Row 2: Dynamic Causal Sleeve Allocation Schedule */}
      {activeSched && (
        <div className="grid grid-cols-12 gap-3">
          <div className="col-span-12 xl:col-span-8 term-panel p-2.5">
            <div className="mb-1 flex flex-wrap items-center justify-between gap-2 font-mono-num text-[11px]">
              <span className="font-semibold text-slate-200 uppercase">
                3. Dynamic Sleeve Allocation Schedule (100% Stacked Weights Over Time)
              </span>
              <select
                value={schedIdx}
                onChange={(e) => setSchedIdx(Number(e.target.value))}
                className="term-input h-6 px-2 text-[10px] max-w-[280px]"
              >
                {(data?.schedules ?? []).map((sc, i) => (
                  <option key={sc.name} value={i}>
                    {sc.name} ({sc.constituents.length} sleeves)
                  </option>
                ))}
              </select>
            </div>
            <EChartBox option={schedOpt} height={280} />
          </div>

          <div className="col-span-12 xl:col-span-4 term-panel flex flex-col overflow-hidden max-h-[322px]">
            <div className="border-b border-[#222938] bg-[#121722] px-3 py-2 font-mono-num text-[11px] font-semibold uppercase text-slate-200">
              Constituent Allocation Stats ({activeSched.name})
            </div>
            <div className="flex-1 overflow-y-auto">
              <table className="w-full border-collapse font-mono-num text-[11px]">
                <thead className="sticky top-0 bg-[#10141E] text-[10px] uppercase text-slate-400 border-b border-[#222938]">
                  <tr>
                    <th className="px-2.5 py-1.5 text-left">Sleeve</th>
                    <th className="px-2 py-1.5 text-right">Mean%</th>
                    <th className="px-2 py-1.5 text-right">Min–Max%</th>
                    <th className="px-2 py-1.5 text-right">Std%</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1A202E]">
                  {activeSched.summary.map((row) => (
                    <tr key={row.constituent} className="hover:bg-[#161C28]">
                      <td className="px-2.5 py-1 text-slate-200 truncate max-w-[190px]" title={row.constituent}>
                        {row.constituent}
                      </td>
                      <td className="px-2 py-1 text-right font-semibold text-sky-300">{fmt(row.mean_pct, 1)}</td>
                      <td className="px-2 py-1 text-right text-slate-400">
                        {fmt(row.min_pct, 0)}–{fmt(row.max_pct, 0)}
                      </td>
                      <td className="px-2 py-1 text-right text-slate-300">{fmt(row.std_pct, 1)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* Row 3: Sleeve Complementarity Matrix (Correlation & Overlap) */}
      {activeMat && (
        <div className="term-panel p-2.5">
          <div className="mb-1 flex flex-wrap items-center justify-between gap-2 font-mono-num text-[11px]">
            <div>
              <span className="font-semibold text-slate-200 uppercase">
                4. Sleeve Complementarity Matrix (Low Green = Orthogonal Diversification)
              </span>
              <span className="ml-2 text-[10px] text-cyan-300/90">
                Hover/drag right temperature bar to isolate correlation bands
              </span>
            </div>
            <div className="flex items-center gap-1">
              {Object.keys(data?.matrices ?? {}).map((mk) => (
                <button
                  key={mk}
                  onClick={() => setMatKey(mk)}
                  className={`h-5 px-2 rounded-[3px] border text-[10px] uppercase ${
                    matKey === mk
                      ? "bg-sky-500/20 border-sky-400/70 text-sky-300"
                      : "bg-[#0C0F16] border-[#242C3D] text-slate-400"
                  }`}
                >
                  {mk}
                </button>
              ))}
            </div>
          </div>
          <EChartBox option={matOpt} height={470} hideUnmatchedOnVisualMapHover />
        </div>
      )}
    </div>
  );
}
