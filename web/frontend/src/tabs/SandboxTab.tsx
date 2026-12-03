import { useEffect, useMemo, useState } from "react";
import type { EChartsCoreOption } from "echarts";
import { Play } from "lucide-react";
import { EChartBox } from "../components/EChartBox";
import { api, fmt } from "../lib/api";
import type { SandboxResponse } from "../lib/types";

interface SandboxTabProps {
  source: string;
  role: string;
  sleeve: string;
}

export function SandboxTab({ source, role, sleeve }: SandboxTabProps) {
  const [mode, setMode] = useState<"sleeve_cost" | "signal_builder">("sleeve_cost");
  const [costBps, setCostBps] = useState(8.0);
  const [impactEta, setImpactEta] = useState(0.10);
  const [bookM, setBookM] = useState(20);
  const [borrowPct, setBorrowPct] = useState(0.5);
  const [useImpact, setUseImpact] = useState(true);

  const [topQ, setTopQ] = useState(0.10);
  const [emaHl, setEmaHl] = useState(5);
  const [holdDays, setHoldDays] = useState(5);

  const [res, setRes] = useState<SandboxResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const runSim = (signal?: AbortSignal) => {
    setLoading(true);
    setErr(null);
    api
      .runSandbox(
        {
          source,
          mode,
          sleeve,
          role,
          cost_bps: costBps,
          impact_eta: impactEta,
          book_size: bookM * 1_000_000,
          borrow_ann: borrowPct / 100,
          use_impact: useImpact,
          top_q: topQ,
          ema_halflife: emaHl,
          hold_days: holdDays,
        },
        signal,
      )
      .then((r) => setRes(r))
      .catch((e) => {
        if (e.name !== "AbortError") setErr(String(e));
      })
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    const ac = new AbortController();
    runSim(ac.signal);
    return () => ac.abort();
    // Initial run on source/sleeve/mode change; parameter slider changes run on button click or Enter
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [source, role, sleeve, mode]);

  const navOpt: EChartsCoreOption = useMemo(() => {
    if (!res) return {};
    return {
      backgroundColor: "#0D1017",
      grid: { left: 48, right: 20, top: 32, bottom: 26 },
      tooltip: {
        trigger: "axis",
        backgroundColor: "#111622",
        borderColor: "#2C374F",
        textStyle: { color: "#E6EDF7", fontFamily: '"JetBrains Mono", monospace', fontSize: 11 },
      },
      legend: { top: 4, left: 8, textStyle: { color: "#CBD5E1", fontSize: 10, fontFamily: '"JetBrains Mono", monospace' } },
      xAxis: {
        type: "category",
        data: res.dates,
        axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
      },
      yAxis: {
        type: "value",
        scale: true,
        splitLine: { lineStyle: { color: "#171D2B" } },
        axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
      },
      series: [
        {
          name: res.baseline_label,
          type: "line",
          data: res.nav_baseline,
          showSymbol: false,
          lineStyle: { color: "#94A3B8", width: 1.6, type: "dashed" },
          itemStyle: { color: "#94A3B8" },
        },
        {
          name: res.whatif_label,
          type: "line",
          data: res.nav_whatif,
          showSymbol: false,
          lineStyle: { color: "#38BDF8", width: 2.2 },
          itemStyle: { color: "#38BDF8" },
        },
      ],
    };
  }, [res]);

  const ddOpt: EChartsCoreOption = useMemo(() => {
    if (!res) return {};
    return {
      backgroundColor: "#0D1017",
      grid: { left: 48, right: 20, top: 24, bottom: 26 },
      tooltip: {
        trigger: "axis",
        backgroundColor: "#111622",
        borderColor: "#2C374F",
        textStyle: { color: "#E6EDF7", fontFamily: '"JetBrains Mono", monospace', fontSize: 11 },
      },
      xAxis: {
        type: "category",
        data: res.dates,
        axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
      },
      yAxis: {
        type: "value",
        name: "DD %",
        nameTextStyle: { color: "#8492A6", fontSize: 10 },
        splitLine: { lineStyle: { color: "#171D2B" } },
        axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
      },
      series: [
        {
          name: "Baseline DD%",
          type: "line",
          data: res.dd_baseline,
          showSymbol: false,
          lineStyle: { color: "#94A3B8", width: 1.2, type: "dashed" },
        },
        {
          name: "What-If DD%",
          type: "line",
          data: res.dd_whatif,
          showSymbol: false,
          lineStyle: { color: "#EF4444", width: 1.8 },
          areaStyle: { color: "rgba(239,68,68,0.18)" },
        },
      ],
    };
  }, [res]);

  const kpiPairs: Array<[string, keyof SandboxResponse["baseline_kpis"], string, boolean]> = [
    ["Gross Sharpe", "gross_sharpe", "", true],
    ["Net Sharpe", "net_sharpe", "", true],
    ["All-In Sharpe", "allin_sharpe", "", true],
    ["All-In CAGR", "cagr_allin_pct", "%", true],
    ["Max Drawdown", "mdd_allin_pct", "%", false],
    ["1-Way Turnover", "daily_1way_pct", "%/d", false],
    ["Breakeven Cost", "breakeven_bps", " bps", true],
  ];

  return (
    <div className="grid grid-cols-12 gap-3 items-start">
      {/* Left Interactive Parameter Rail */}
      <aside className="col-span-12 lg:col-span-3 term-panel p-3 flex flex-col gap-3 font-mono-num text-[11px]">
        <div>
          <div className="text-xs font-semibold uppercase text-sky-300">What-If Simulator</div>
          <div className="text-[10px] text-slate-400 mt-0.5">
            Direct execution via `qam.portfolio.simulator._backtest`
          </div>
        </div>

        {/* Mode Switcher */}
        <div className="grid grid-cols-2 gap-1.5">
          {(
            [
              ["sleeve_cost", "Sleeve Cost Stress"],
              ["signal_builder", "Signal -> Book"],
            ] as const
          ).map(([m, lbl]) => (
            <button
              key={m}
              onClick={() => setMode(m)}
              className={`h-7 rounded-[3px] border text-[11px] ${
                mode === m
                  ? "bg-sky-500/20 border-sky-400/70 text-sky-300 font-semibold"
                  : "bg-[#0C0F16] border-[#242C3D] text-slate-400"
              }`}
            >
              {lbl}
            </button>
          ))}
        </div>

        {/* Cost & Impact Knobs */}
        <div className="space-y-2.5 border-t border-[#222938] pt-2.5">
          <div>
            <div className="flex justify-between text-slate-300">
              <span>Linear Cost (bps)</span>
              <span className="text-sky-300 font-semibold">{costBps.toFixed(1)} bps</span>
            </div>
            <input
              type="range"
              min={0}
              max={20}
              step={0.5}
              value={costBps}
              onChange={(e) => setCostBps(Number(e.target.value))}
              className="w-full accent-sky-400"
            />
          </div>

          <div>
            <div className="flex justify-between text-slate-300">
              <span>Market Impact η</span>
              <span className="text-sky-300 font-semibold">{impactEta.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0}
              max={0.30}
              step={0.01}
              value={impactEta}
              onChange={(e) => setImpactEta(Number(e.target.value))}
              className="w-full accent-sky-400"
            />
          </div>

          <div>
            <div className="flex justify-between text-slate-300">
              <span>Book Size ($M)</span>
              <span className="text-sky-300 font-semibold">${bookM}M</span>
            </div>
            <input
              type="range"
              min={5}
              max={100}
              step={5}
              value={bookM}
              onChange={(e) => setBookM(Number(e.target.value))}
              className="w-full accent-sky-400"
            />
          </div>

          <div>
            <div className="flex justify-between text-slate-300">
              <span>Short Borrow (%/yr)</span>
              <span className="text-sky-300 font-semibold">{borrowPct.toFixed(2)}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={3.0}
              step={0.1}
              value={borrowPct}
              onChange={(e) => setBorrowPct(Number(e.target.value))}
              className="w-full accent-sky-400"
            />
          </div>

          <label className="flex items-center gap-2 text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={useImpact}
              onChange={(e) => setUseImpact(e.target.checked)}
              className="accent-sky-400"
            />
            <span>Include √ADV market impact</span>
          </label>
        </div>

        {/* Signal Builder Knobs */}
        {mode === "signal_builder" && (
          <div className="space-y-2.5 border-t border-[#222938] pt-2.5">
            <div className="text-[10px] uppercase text-emerald-300">Signal Construction ({role})</div>
            <div>
              <div className="flex justify-between text-slate-300">
                <span>Top / Bottom Quantile</span>
                <span className="text-emerald-300 font-semibold">{Math.round(topQ * 100)}%</span>
              </div>
              <input
                type="range"
                min={0.05}
                max={0.25}
                step={0.05}
                value={topQ}
                onChange={(e) => setTopQ(Number(e.target.value))}
                className="w-full accent-emerald-400"
              />
            </div>

            <div>
              <div className="flex justify-between text-slate-300">
                <span>Causal Signal EMA Halflife</span>
                <span className="text-emerald-300 font-semibold">{emaHl}d</span>
              </div>
              <input
                type="range"
                min={0}
                max={15}
                step={1}
                value={emaHl}
                onChange={(e) => setEmaHl(Number(e.target.value))}
                className="w-full accent-emerald-400"
              />
            </div>

            <div>
              <div className="flex justify-between text-slate-300">
                <span>Overlapping Hold Days</span>
                <span className="text-emerald-300 font-semibold">{holdDays}d</span>
              </div>
              <input
                type="range"
                min={1}
                max={10}
                step={1}
                value={holdDays}
                onChange={(e) => setHoldDays(Number(e.target.value))}
                className="w-full accent-emerald-400"
              />
            </div>
          </div>
        )}

        <button
          disabled={loading}
          onClick={() => runSim()}
          className="inline-flex h-8 items-center justify-center gap-1.5 rounded bg-sky-500/25 border border-sky-400/70 text-sky-200 font-semibold hover:bg-sky-500/35 disabled:opacity-50"
        >
          <Play className="h-3.5 w-3.5" />
          {loading ? "Simulating..." : "Run Backtest"}
        </button>
      </aside>

      {/* Right Comparison View */}
      <section className="col-span-12 lg:col-span-9 flex flex-col gap-3">
        {err && <div className="term-panel p-3 font-mono-num text-xs text-rose-400">{err}</div>}

        {/* KPI Delta Strip */}
        {res && (
          <div className="grid grid-cols-2 sm:grid-cols-4 xl:grid-cols-7 gap-2 font-mono-num">
            {kpiPairs.map(([label, key, suf, higherBetter]) => {
              const bv = res.baseline_kpis[key];
              const wv = res.whatif_kpis[key];
              const delta = bv !== null && wv !== null ? wv - bv : null;
              const good = delta === null ? null : higherBetter ? delta >= 0 : delta <= 0;
              return (
                <div key={key} className="term-panel p-2">
                  <div className="text-[9px] uppercase text-slate-500">{label}</div>
                  <div className="text-sm font-bold text-slate-100 mt-0.5">{fmt(wv, 2, suf)}</div>
                  <div className="flex items-center justify-between text-[10px] mt-0.5">
                    <span className="text-slate-500">base {fmt(bv, 2)}</span>
                    {delta !== null && (
                      <span className={good ? "text-emerald-400" : "text-rose-400"}>
                        {delta >= 0 ? "+" : ""}
                        {delta.toFixed(2)}
                      </span>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}

        {/* Comparison Charts */}
        <div className="term-panel p-2.5">
          <div className="mb-1 font-mono-num text-[11px] font-semibold uppercase text-slate-200">
            All-In Cumulative NAV: Baseline vs What-If
          </div>
          <EChartBox option={navOpt} height={310} />
        </div>

        <div className="term-panel p-2.5">
          <div className="mb-1 font-mono-num text-[11px] font-semibold uppercase text-slate-200">
            All-In Underwater Drawdown (%)
          </div>
          <EChartBox option={ddOpt} height={210} />
        </div>
      </section>
    </div>
  );
}
