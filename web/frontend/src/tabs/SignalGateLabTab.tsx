import { useEffect, useMemo, useState } from "react";
import type { EChartsCoreOption } from "echarts";
import { EChartBox } from "../components/EChartBox";
import { api, fmt } from "../lib/api";
import type { GateAlphaResponse, SignalDiagnosticsResponse } from "../lib/types";

interface SignalGateLabTabProps {
  source: string;
  role: string;
}

const CLUSTER_COLORS: Record<string, string> = {
  "Price/ShortMom": "#38BDF8",
  Volatility: "#F59E0B",
  "Price-Volume": "#10B981",
  "SlowMom/Quality": "#A78BFA",
  "Risk/Tail/Micro": "#FB7185",
};

const REGIME_LABELS: Record<string, string> = {
  All: "All Days",
  Bull: "Bull Market",
  Bear: "Bear Market",
  Calm_Bull: "Calm Bull (Bull + Low Vol)",
  Stress_Bear: "Stress Bear (Bear + High Vol)",
  Narrow_Rally: "Narrow Rally (Bull + Low Breadth)",
  Vol_Low: "Low Vol Tercile",
  Vol_Mid: "Mid Vol Tercile",
  Vol_High: "High Vol Tercile",
  Vol_Extreme_Top10: "Extreme Vol (Top 10%)",
  Breadth_High: "High Breadth",
  Breadth_Low: "Low Breadth",
  Dispersion_High: "High Cross-Sec Dispersion",
  Dispersion_Low: "Low Cross-Sec Dispersion",
  Mom_Pos: "Positive Momentum (UMD+)",
  Mom_Neg: "Negative Momentum (UMD−)",
  Mom_Crash: "Momentum Crash (Bottom 10%)",
  Era_PreStall_10_15: "Era: Pre-Stall (2010–2015)",
  Era_Stall_16_19: "Era: Quant Stall (2016–2019)",
  Era_PostCOVID_20_24: "Era: Post-COVID (2020–2024)",
  Euro_2011: "Macro: Euro Crisis (2011)",
  TaperTantrum_2013: "Macro: Taper Tantrum (2013)",
  ChinaOil_15_16: "Macro: China/Oil Selloff (15–16)",
  Volmageddon_2018: "Macro: Volmageddon (2018)",
  COVID_2020: "Macro: COVID Crash (2020)",
  StimulusBoom_20_21: "Macro: Stimulus Boom (20–21)",
  RateShock_2022: "Macro: Rate Shock (2022)",
  AIRally_23_24: "Macro: AI Rally (23–24)",
};

const QUICK_PAIRS: Array<{ label: string; a: string; b: string }> = [
  { label: "Bull vs Bear", a: "Bull", b: "Bear" },
  { label: "Calm Bull vs Stress Bear", a: "Calm_Bull", b: "Stress_Bear" },
  { label: "High Vol vs Low Vol", a: "Vol_High", b: "Vol_Low" },
  { label: "Extreme Vol vs Low", a: "Vol_Extreme_Top10", b: "Vol_Low" },
  { label: "High Disp vs Low Disp", a: "Dispersion_High", b: "Dispersion_Low" },
  { label: "Pre-Stall vs Stall Era", a: "Era_PreStall_10_15", b: "Era_Stall_16_19" },
  { label: "Stall vs Post-COVID Era", a: "Era_Stall_16_19", b: "Era_PostCOVID_20_24" },
  { label: "COVID '20 vs RateShock '22", a: "COVID_2020", b: "RateShock_2022" },
  { label: "MOM+ vs MOM Crash", a: "Mom_Pos", b: "Mom_Crash" },
];

export function SignalGateLabTab({ source, role }: SignalGateLabTabProps) {
  const [sig, setSig] = useState<SignalDiagnosticsResponse | null>(null);
  const [gate, setGate] = useState<GateAlphaResponse | null>(null);
  const [loading, setLoading] = useState(false);

  const [shadeMode, setShadeMode] = useState<"bear" | "highvol" | "eras" | "crises" | "none">("bear");
  const [regimeA, setRegimeA] = useState<string>("Bull");
  const [regimeB, setRegimeB] = useState<string>("Bear");
  const [inspectRegime, setInspectRegime] = useState<string>("Bear");
  const [roleRegime, setRoleRegime] = useState<string>("Era_Stall_16_19");

  useEffect(() => {
    const ac = new AbortController();
    setLoading(true);
    Promise.all([
      api.signalDiagnostics(source, role, ac.signal),
      api.gateAlpha(source, role, ac.signal),
    ])
      .then(([s, g]) => {
        setSig(s);
        setGate(g);
      })
      .catch(() => {})
      .finally(() => setLoading(false));
    return () => ac.abort();
  }, [source, role]);

  // 1. Decile Monotonicity Chart
  const decileOpt: EChartsCoreOption = useMemo(() => {
    if (!sig?.deciles.length) return {};
    return {
      backgroundColor: "#0D1017",
      grid: { left: 52, right: 48, top: 38, bottom: 26 },
      tooltip: {
        trigger: "axis",
        backgroundColor: "#111622",
        borderColor: "#2C374F",
        textStyle: { color: "#E6EDF7", fontFamily: '"JetBrains Mono", monospace', fontSize: 11 },
      },
      legend: { top: 4, right: 8, textStyle: { color: "#8492A6", fontSize: 10 } },
      xAxis: {
        type: "category",
        data: sig.deciles.map((d) => d.decile),
        axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
        axisLine: { lineStyle: { color: "#222938" } },
      },
      yAxis: [
        {
          type: "value",
          name: "AnnRet%",
          nameLocation: "middle",
          nameGap: 36,
          nameTextStyle: { color: "#8492A6", fontSize: 10 },
          splitLine: { lineStyle: { color: "#171D2B" } },
          axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
        },
        {
          type: "value",
          name: "Sharpe",
          nameLocation: "middle",
          nameGap: 34,
          nameTextStyle: { color: "#8492A6", fontSize: 10 },
          splitLine: { show: false },
          axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
        },
      ],
      series: [
        {
          name: "Ann Return (%)",
          type: "bar",
          data: sig.deciles.map((d, i) => ({
            value: d.ann_ret_pct,
            itemStyle: { color: i >= 7 ? "#10B981" : i <= 2 ? "#EF4444" : "#38BDF8" },
          })),
        },
        {
          name: "Sharpe",
          type: "line",
          yAxisIndex: 1,
          smooth: 0.2,
          data: sig.deciles.map((d) => d.sharpe),
          lineStyle: { color: "#F59E0B", width: 2 },
          itemStyle: { color: "#F59E0B" },
        },
      ],
    };
  }, [sig]);

  // 2. Alpha Decay Curve (zero overlap between legend and Y-axis names)
  const decayOpt: EChartsCoreOption = useMemo(() => {
    if (!sig?.alpha_decay.length) return {};
    return {
      backgroundColor: "#0D1017",
      grid: { left: 56, right: 52, top: 42, bottom: 26 },
      tooltip: {
        trigger: "axis",
        backgroundColor: "#111622",
        borderColor: "#2C374F",
        textStyle: { color: "#E6EDF7", fontFamily: '"JetBrains Mono", monospace', fontSize: 11 },
      },
      legend: { top: 4, left: 8, textStyle: { color: "#CBD5E1", fontSize: 10 } },
      xAxis: {
        type: "category",
        data: sig.alpha_decay.map((d) => `Lag ${d.lag}d`),
        axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
        axisLine: { lineStyle: { color: "#222938" } },
      },
      yAxis: [
        {
          type: "value",
          name: "Rank IC",
          nameLocation: "middle",
          nameGap: 42,
          nameTextStyle: { color: "#8492A6", fontSize: 10 },
          splitLine: { lineStyle: { color: "#171D2B" } },
          axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
        },
        {
          type: "value",
          name: "Sharpe",
          nameLocation: "middle",
          nameGap: 36,
          nameTextStyle: { color: "#8492A6", fontSize: 10 },
          splitLine: { show: false },
          axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
        },
      ],
      series: [
        {
          name: "Lag Rank IC",
          type: "bar",
          data: sig.alpha_decay.map((d) => d.rank_ic),
          itemStyle: { color: "rgba(167,139,250,0.65)" },
        },
        {
          name: "Gross Sh",
          type: "line",
          yAxisIndex: 1,
          data: sig.alpha_decay.map((d) => d.gross_sharpe),
          lineStyle: { color: "#F59E0B", width: 2 },
          itemStyle: { color: "#F59E0B" },
        },
        {
          name: "Net@2 Sh",
          type: "line",
          yAxisIndex: 1,
          data: sig.alpha_decay.map((d) => d.net2_sharpe),
          lineStyle: { color: "#38BDF8", width: 2 },
          itemStyle: { color: "#38BDF8" },
        },
      ],
    };
  }, [sig]);

  // 3. Gated Features Multiplier: 5-Cluster Time Series + Causal Regime / Era Shading + Vol20 Overlay
  const gateClusterTsOpt: EChartsCoreOption = useMemo(() => {
    if (!gate?.available) return {};
    const ts = gate.timeseries as GateAlphaResponse["timeseries"] & { era_spans?: Array<[string, string, string]> };
    const snapDate = (d: string) => {
      let best = ts.dates[0];
      for (const wd of ts.dates) {
        if (wd >= d) {
          best = wd;
          break;
        }
        best = wd;
      }
      return best;
    };

    const markAreas: Array<Array<{ xAxis: string; name?: string; itemStyle?: Record<string, string> }>> = [];
    if (shadeMode === "bear") {
      ts.bear_spans.forEach(([s, e]) =>
        markAreas.push([{ xAxis: snapDate(s), itemStyle: { color: "rgba(239,68,68,0.14)" } }, { xAxis: snapDate(e) }]),
      );
    } else if (shadeMode === "highvol") {
      ts.highvol_spans.forEach(([s, e]) =>
        markAreas.push([{ xAxis: snapDate(s), itemStyle: { color: "rgba(245,158,11,0.13)" } }, { xAxis: snapDate(e) }]),
      );
    } else if (shadeMode === "eras" && ts.era_spans) {
      const eraCols = ["rgba(16,185,129,0.08)", "rgba(245,158,11,0.10)", "rgba(56,189,248,0.09)"];
      ts.era_spans.forEach(([label, s, e], i) =>
        markAreas.push([
          { name: label.replace("Era_", ""), xAxis: snapDate(s), itemStyle: { color: eraCols[i % eraCols.length] } },
          { xAxis: snapDate(e) },
        ]),
      );
    } else if (shadeMode === "crises") {
      ts.crisis_spans.forEach(([label, s, e]) =>
        markAreas.push([
          { name: label, xAxis: snapDate(s), itemStyle: { color: "rgba(56,189,248,0.14)" } },
          { xAxis: snapDate(e) },
        ]),
      );
    }

    const series: Array<Record<string, unknown>> = gate.clusters.map((c, idx) => ({
      name: c,
      type: "line",
      data: ts.clusters[c],
      smooth: 0.2,
      showSymbol: false,
      lineStyle: { color: CLUSTER_COLORS[c] ?? "#38BDF8", width: 1.8 },
      itemStyle: { color: CLUSTER_COLORS[c] ?? "#38BDF8" },
      ...(idx === 0
        ? {
            markLine: {
              silent: true,
              symbol: "none",
              lineStyle: { color: "#475569", type: "dashed", width: 1 },
              data: [{ yAxis: 1.0 }],
            },
            markArea: {
              silent: true,
              label: { color: "#7DD3FC", fontSize: 9, fontFamily: '"JetBrains Mono", monospace' },
              data: markAreas,
            },
          }
        : {}),
    }));

    series.push({
      name: "Mkt Vol20 (%)",
      type: "line",
      yAxisIndex: 1,
      data: ts.vol20_ann,
      showSymbol: false,
      lineStyle: { color: "rgba(148,163,184,0.35)", width: 1, type: "dotted" },
      areaStyle: { color: "rgba(148,163,184,0.06)" },
      itemStyle: { color: "#94A3B8" },
    });

    return {
      backgroundColor: "#0D1017",
      grid: { left: 54, right: 54, top: 48, bottom: 48 },
      tooltip: {
        trigger: "axis",
        backgroundColor: "#111622",
        borderColor: "#2C374F",
        textStyle: { color: "#E6EDF7", fontFamily: '"JetBrains Mono", monospace', fontSize: 11 },
      },
      legend: {
        top: 4,
        left: 8,
        textStyle: { color: "#CBD5E1", fontSize: 10, fontFamily: '"JetBrains Mono", monospace' },
      },
      xAxis: {
        type: "category",
        data: ts.dates,
        axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
        axisLine: { lineStyle: { color: "#222938" } },
      },
      yAxis: [
        {
          type: "value",
          name: "Gate α",
          nameLocation: "middle",
          nameGap: 36,
          nameTextStyle: { color: "#8492A6", fontSize: 10 },
          scale: true,
          splitLine: { lineStyle: { color: "#171D2B" } },
          axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
        },
        {
          type: "value",
          name: "Vol20%",
          nameLocation: "middle",
          nameGap: 36,
          nameTextStyle: { color: "#64748B", fontSize: 10 },
          splitLine: { show: false },
          axisLabel: { color: "#64748B", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
        },
      ],
      dataZoom: [
        { type: "inside", xAxisIndex: 0 },
        {
          type: "slider",
          xAxisIndex: 0,
          height: 16,
          bottom: 6,
          borderColor: "#222938",
          backgroundColor: "#0A0D13",
          fillerColor: "rgba(56,189,248,0.16)",
        },
      ],
      series,
    };
  }, [gate, shadeMode]);

  // 4. Regime-Conditioned Gate Multiplier Delta (α - 1.0) Comparison across ANY two Eras/Regimes
  const regimeCompOpt: EChartsCoreOption = useMemo(() => {
    if (!gate?.available) return {};
    const mA = gate.regime_cluster_means[regimeA] ?? {};
    const mB = gate.regime_cluster_means[regimeB] ?? {};
    return {
      backgroundColor: "#0D1017",
      grid: { left: 118, right: 20, top: 34, bottom: 40 },
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "shadow" },
        backgroundColor: "#111622",
        borderColor: "#2C374F",
        textStyle: { color: "#E6EDF7", fontFamily: '"JetBrains Mono", monospace', fontSize: 11 },
      },
      legend: {
        top: 4,
        right: 8,
        textStyle: { color: "#CBD5E1", fontSize: 10, fontFamily: '"JetBrains Mono", monospace' },
      },
      xAxis: {
        type: "value",
        name: "Δα = E[α|regime] − 1.0",
        nameLocation: "middle",
        nameGap: 24,
        nameTextStyle: { color: "#8492A6", fontSize: 10 },
        splitLine: { lineStyle: { color: "#171D2B" } },
        axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
      },
      yAxis: {
        type: "category",
        data: gate.clusters,
        axisLabel: { color: "#CBD5E1", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
        axisLine: { lineStyle: { color: "#222938" } },
      },
      series: [
        {
          name: `${regimeA} (n=${gate.regime_day_counts[regimeA] ?? 0})`,
          type: "bar",
          data: gate.clusters.map((c) => (mA[c] !== null && mA[c] !== undefined ? +(mA[c]! - 1.0).toFixed(4) : 0)),
          itemStyle: { color: "#38BDF8" },
        },
        {
          name: `${regimeB} (n=${gate.regime_day_counts[regimeB] ?? 0})`,
          type: "bar",
          data: gate.clusters.map((c) => (mB[c] !== null && mB[c] !== undefined ? +(mB[c]! - 1.0).toFixed(4) : 0)),
          itemStyle: { color: "#F59E0B" },
        },
      ],
    };
  }, [gate, regimeA, regimeB]);

  // 5. Cross-Role Gate Cluster Comparison across ALL Regimes & Structural Eras
  const roleCompOpt: EChartsCoreOption = useMemo(() => {
    if (!gate?.available) return {};
    const roles = Object.keys(gate.role_comparison);
    const palette = ["#38BDF8", "#10B981", "#A78BFA", "#F59E0B"];
    return {
      backgroundColor: "#0D1017",
      grid: { left: 118, right: 20, top: 34, bottom: 30 },
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "shadow" },
        backgroundColor: "#111622",
        borderColor: "#2C374F",
        textStyle: { color: "#E6EDF7", fontFamily: '"JetBrains Mono", monospace', fontSize: 11 },
      },
      legend: { top: 4, right: 8, textStyle: { color: "#CBD5E1", fontSize: 10, fontFamily: '"JetBrains Mono", monospace' } },
      xAxis: {
        type: "value",
        min: 0.7,
        max: 1.35,
        splitLine: { lineStyle: { color: "#171D2B" } },
        axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
      },
      yAxis: {
        type: "category",
        data: gate.clusters,
        axisLabel: { color: "#CBD5E1", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
        axisLine: { lineStyle: { color: "#222938" } },
      },
      series: roles.map((r, i) => ({
        name: r,
        type: "bar",
        data: gate.clusters.map((c) => gate.role_comparison[r]?.[roleRegime]?.[c] ?? 1.0),
        itemStyle: { color: palette[i % palette.length] },
        markLine:
          i === 0
            ? { silent: true, symbol: "none", lineStyle: { color: "#475569", type: "dashed" }, data: [{ xAxis: 1.0 }] }
            : undefined,
      })),
    };
  }, [gate, roleRegime]);

  // 6. 34-Feature × Time Heatmap with hover-hide & draggable temperature range filter
  const heatmapOpt: EChartsCoreOption = useMemo(() => {
    if (!gate?.available) return {};
    return {
      backgroundColor: "#0D1017",
      grid: { left: 148, right: 64, top: 18, bottom: 32 },
      tooltip: {
        position: "top",
        backgroundColor: "#111622",
        borderColor: "#2C374F",
        textStyle: { color: "#E6EDF7", fontFamily: '"JetBrains Mono", monospace', fontSize: 11 },
        formatter: (p: unknown) => {
          const d = (p as { value: [number, number, number] }).value;
          return `${gate.heatmap.dates[d[0]]} · <b>${gate.heatmap.features[d[1]]}</b><br/>α = <b>${d[2].toFixed(3)}</b> (${d[2] >= 1 ? "+" : ""}${((d[2] - 1) * 100).toFixed(1)}%)`;
        },
      },
      xAxis: {
        type: "category",
        data: gate.heatmap.dates,
        axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 9 },
        axisLine: { lineStyle: { color: "#222938" } },
      },
      yAxis: {
        type: "category",
        data: gate.heatmap.features,
        axisLabel: { color: "#CBD5E1", fontFamily: '"JetBrains Mono", monospace', fontSize: 9 },
        axisLine: { lineStyle: { color: "#222938" } },
      },
      visualMap: {
        min: 0.65,
        max: 1.45,
        calculable: true,
        hoverLink: true,
        orient: "vertical",
        right: 6,
        top: "center",
        itemHeight: 200,
        textStyle: { color: "#8492A6", fontSize: 9, fontFamily: '"JetBrains Mono", monospace' },
        inRange: {
          color: ["#1E3A8A", "#1E293B", "#0F172A", "#065F46", "#10B981", "#34D399"],
        },
        outOfRange: {
          color: ["rgba(9,11,16,0.02)"],
          opacity: 0.02,
        },
      },
      series: [
        {
          name: "Gate α",
          type: "heatmap",
          data: gate.heatmap.values,
          emphasis: {
            itemStyle: { opacity: 1, borderColor: "#E6EDF7", borderWidth: 1 },
          },
        },
      ],
    };
  }, [gate]);

  const featureRankList = useMemo(() => {
    if (!gate?.available) return [];
    const fm = gate.regime_feature_means[inspectRegime] ?? {};
    const allM = gate.regime_feature_means["All"] ?? {};
    return gate.features
      .map((f) => ({
        feature: f,
        alpha: fm[f] ?? 1.0,
        vsNeutral: (fm[f] ?? 1.0) - 1.0,
        vsAll: (fm[f] ?? 1.0) - (allM[f] ?? 1.0),
      }))
      .sort((a, b) => b.alpha - a.alpha);
  }, [gate, inspectRegime]);

  const regimeKeys = gate?.regime_keys ?? [];

  return (
    <div className="flex flex-col gap-3">
      {/* Top IC Summary Banner */}
      <div className="term-panel px-3 py-2 flex flex-wrap items-center justify-between gap-2 font-mono-num text-[11px]">
        <div className="flex flex-wrap items-center gap-4">
          <span className="font-semibold text-sky-300 uppercase">Signal & MASTER Market Gate Lab · {role}</span>
          {sig && (
            <>
              <span><span className="text-slate-500">Mean IC </span><span className="text-emerald-400 font-semibold">{fmt(sig.ic_summary.mean_ic, 4)}</span></span>
              <span><span className="text-slate-500">Ann ICIR </span><span className="text-sky-300">{fmt(sig.ic_summary.icir_ann, 2)}</span></span>
              <span><span className="text-slate-500">IC Hit% </span><span>{fmt(sig.ic_summary.hit_rate_pct, 1, "%")}</span></span>
              <span><span className="text-slate-500">Days </span><span>{sig.ic_summary.n_days}</span></span>
            </>
          )}
        </div>
        <span className="text-[10px] text-emerald-300/90">
          26 Causal Regimes & Eras (lag-1 expanding quantiles, zero look-ahead) · α = 34·softmax(Linear(M_t)/τ)
        </span>
      </div>

      {loading && (
        <div className="term-panel p-4 text-center font-mono-num text-xs text-sky-300">
          Loading signal diagnostics & MASTER gate multipliers...
        </div>
      )}

      {/* Row 1: Signal Quality */}
      <div className="grid grid-cols-12 gap-3">
        <div className="col-span-12 lg:col-span-6 term-panel p-2.5">
          <div className="mb-1 flex items-center justify-between font-mono-num text-[11px]">
            <span className="font-semibold text-slate-200 uppercase">Decile Monotonicity (D1 Short → D10 Long)</span>
            <span className="text-[10px] text-slate-400">Annualized Return % & Sharpe</span>
          </div>
          <EChartBox option={decileOpt} height={225} />
        </div>
        <div className="col-span-12 lg:col-span-6 term-panel p-2.5">
          <div className="mb-1 flex items-center justify-between font-mono-num text-[11px]">
            <span className="font-semibold text-slate-200 uppercase">Alpha Decay & Horizon Persistence</span>
            <span className="text-[10px] text-slate-400">Lag Rank IC vs Gross/Net@2 Sharpe</span>
          </div>
          <EChartBox option={decayOpt} height={225} />
        </div>
      </div>

      {/* Row 2: MASTER Market Gate 5-Cluster Time Series with Shading */}
      {gate?.available && (
        <>
          <div className="term-panel p-2.5">
            <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 font-mono-num text-[11px]">
              <span className="font-semibold text-slate-200 uppercase">
                MASTER Market Gate Multipliers (5 Feature Clusters Over Time · α = 1.0 Neutral)
              </span>
              <div className="flex items-center gap-1 text-[10px]">
                <span className="text-slate-500 mr-1">Shade:</span>
                {(
                  [
                    ["bear", "Bear"],
                    ["highvol", "High Vol"],
                    ["eras", "3 Structural Eras"],
                    ["crises", "Macro Episodes"],
                    ["none", "Off"],
                  ] as const
                ).map(([id, lbl]) => (
                  <button
                    key={id}
                    onClick={() => setShadeMode(id)}
                    className={`h-5 px-2 rounded-[3px] border ${
                      shadeMode === id
                        ? "bg-sky-500/20 border-sky-400/70 text-sky-300"
                        : "bg-[#0C0F16] border-[#242C3D] text-slate-400"
                    }`}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            </div>
            <EChartBox option={gateClusterTsOpt} height={275} />
          </div>

          {/* Row 3: Expanded Regime/Era Comparison + Cross-Role Comparison */}
          <div className="grid grid-cols-12 gap-3">
            <div className="col-span-12 lg:col-span-6 term-panel p-2.5">
              <div className="mb-1.5 flex flex-wrap items-center justify-between gap-1.5 font-mono-num text-[11px]">
                <span className="font-semibold text-slate-200 uppercase">Regime Shift: Gate Δα vs 1.0</span>
                <div className="flex flex-wrap items-center gap-1">
                  <select value={regimeA} onChange={(e) => setRegimeA(e.target.value)} className="term-input h-6 px-1.5 text-[10px] max-w-[155px]">
                    {regimeKeys.map((rk) => (
                      <option key={rk} value={rk}>{REGIME_LABELS[rk] ?? rk} ({gate.regime_day_counts[rk] ?? 0}d)</option>
                    ))}
                  </select>
                  <span className="text-slate-500 text-[10px]">vs</span>
                  <select value={regimeB} onChange={(e) => setRegimeB(e.target.value)} className="term-input h-6 px-1.5 text-[10px] max-w-[155px]">
                    {regimeKeys.map((rk) => (
                      <option key={rk} value={rk}>{REGIME_LABELS[rk] ?? rk} ({gate.regime_day_counts[rk] ?? 0}d)</option>
                    ))}
                  </select>
                </div>
              </div>
              <div className="mb-1.5 flex flex-wrap gap-1 font-mono-num text-[9px]">
                {QUICK_PAIRS.map((qp) => (
                  <button
                    key={qp.label}
                    onClick={() => {
                      setRegimeA(qp.a);
                      setRegimeB(qp.b);
                    }}
                    className={`px-1.5 py-0.5 rounded-[3px] border ${
                      regimeA === qp.a && regimeB === qp.b
                        ? "bg-sky-500/20 border-sky-400/60 text-sky-300"
                        : "bg-[#0C0F16] border-[#1F2737] text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {qp.label}
                  </button>
                ))}
              </div>
              <EChartBox option={regimeCompOpt} height={225} />
            </div>

            <div className="col-span-12 lg:col-span-6 term-panel p-2.5">
              <div className="mb-1.5 flex flex-wrap items-center justify-between gap-1 font-mono-num text-[11px]">
                <span className="font-semibold text-slate-200 uppercase">Cross-Role Gate Profile (1d vs 5d Models)</span>
                <select
                  value={roleRegime}
                  onChange={(e) => setRoleRegime(e.target.value)}
                  className="term-input h-6 px-2 text-[10px] max-w-[230px]"
                >
                  {regimeKeys.map((rk) => (
                    <option key={rk} value={rk}>
                      {REGIME_LABELS[rk] ?? rk} ({gate.regime_day_counts[rk] ?? 0}d)
                    </option>
                  ))}
                </select>
              </div>
              <div className="mb-1.5 flex flex-wrap gap-1 font-mono-num text-[9px]">
                {[
                  "All",
                  "Era_PreStall_10_15",
                  "Era_Stall_16_19",
                  "Era_PostCOVID_20_24",
                  "Calm_Bull",
                  "Stress_Bear",
                  "Vol_Extreme_Top10",
                  "COVID_2020",
                  "RateShock_2022",
                  "AIRally_23_24",
                ]
                  .filter((rk) => regimeKeys.includes(rk))
                  .map((rk) => (
                    <button
                      key={rk}
                      onClick={() => setRoleRegime(rk)}
                      className={`px-1.5 py-0.5 rounded-[3px] border ${
                        roleRegime === rk
                          ? "bg-violet-500/20 border-violet-400/60 text-violet-300"
                          : "bg-[#0C0F16] border-[#1F2737] text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      {rk.replace("Era_", "")}
                    </button>
                  ))}
              </div>
              <EChartBox option={roleCompOpt} height={225} />
            </div>
          </div>

          {/* Row 4: 34-Feature Heatmap (Hover/Drag Temperature Bar Hides Non-Matching Cells) */}
          <div className="grid grid-cols-12 gap-3">
            <div className="col-span-12 xl:col-span-8 term-panel p-2.5">
              <div className="mb-1 flex items-center justify-between font-mono-num text-[11px]">
                <span className="font-semibold text-slate-200 uppercase">
                  34-Feature Gate Multiplier Heatmap (Monthly Mean α_t · Grouped by Cluster)
                </span>
                <span className="text-[10px] text-cyan-300/90">
                  Hover or drag right temperature bar to isolate matching cells (hides others)
                </span>
              </div>
              <EChartBox option={heatmapOpt} height={470} hideUnmatchedOnVisualMapHover />
            </div>

            <div className="col-span-12 xl:col-span-4 term-panel flex flex-col overflow-hidden max-h-[512px]">
              <div className="flex items-center justify-between border-b border-[#222938] bg-[#121722] px-3 py-2 font-mono-num text-[11px]">
                <span className="font-semibold text-slate-200 uppercase">Feature Ranking by Regime</span>
                <select
                  value={inspectRegime}
                  onChange={(e) => setInspectRegime(e.target.value)}
                  className="term-input h-6 px-2 text-[10px] max-w-[185px]"
                >
                  {regimeKeys.map((rk) => (
                    <option key={rk} value={rk}>
                      {REGIME_LABELS[rk] ?? rk} ({gate.regime_day_counts[rk] ?? 0}d)
                    </option>
                  ))}
                </select>
              </div>
              <div className="flex-1 overflow-y-auto">
                <table className="w-full border-collapse font-mono-num text-[11px]">
                  <thead className="sticky top-0 bg-[#10141E] text-[10px] uppercase text-slate-400 border-b border-[#222938]">
                    <tr>
                      <th className="px-2.5 py-1.5 text-left">Feature</th>
                      <th className="px-2 py-1.5 text-right">Mean α</th>
                      <th className="px-2 py-1.5 text-right">vs 1.0</th>
                      <th className="px-2 py-1.5 text-right">vs All</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1A202E]">
                    {featureRankList.map((row) => (
                      <tr key={row.feature} className="hover:bg-[#161C28]">
                        <td className="px-2.5 py-1 text-slate-200">{row.feature}</td>
                        <td className="px-2 py-1 text-right font-semibold text-slate-100">{row.alpha.toFixed(3)}</td>
                        <td className={`px-2 py-1 text-right ${row.vsNeutral >= 0 ? "text-emerald-400" : "text-rose-400"}`}>
                          {row.vsNeutral >= 0 ? "+" : ""}
                          {(row.vsNeutral * 100).toFixed(1)}%
                        </td>
                        <td className={`px-2 py-1 text-right ${row.vsAll >= 0 ? "text-sky-300" : "text-amber-300"}`}>
                          {row.vsAll >= 0 ? "+" : ""}
                          {row.vsAll.toFixed(3)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
