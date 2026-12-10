import { useEffect, useMemo, useState } from "react";
import { Play } from "lucide-react";
import { SyncedMultiPaneChart, type ChartPaneSpec } from "../components/SyncedMultiPaneChart";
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
  const [logScale, setLogScale] = useState(false);
  const [hoverIdx, setHoverIdx] = useState<number>(-1);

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
      .then((r) => {
        setRes(r);
        setHoverIdx(r.dates.length - 1);
      })
      .catch((e) => {
        if (e.name !== "AbortError") setErr(String(e));
      })
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    if (!sleeve && mode === "sleeve_cost") {
      setMode("signal_builder");
      return;
    }
    const ac = new AbortController();
    runSim(ac.signal);
    return () => ac.abort();
    // Initial run on source/sleeve/mode change; parameter slider changes run on button click or Enter
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [source, role, sleeve, mode]);

  const panes: ChartPaneSpec[] = useMemo(() => {
    if (!res || res.dates.length === 0) return [];
    const navSeries: ChartPaneSpec["series"] = [
      { id: "wi_net", label: "What-If All-In", type: "line", data: res.nav_whatif, color: "#38BDF8", lineWidth: 2, formatValue: (v) => `${fmt(v, 3)}x` },
      ...(res.nav_gross_whatif
        ? [{ id: "wi_gross", label: "What-If Gross", type: "line" as const, data: res.nav_gross_whatif, color: "#F59E0B", lineWidth: 1 as const, lineStyle: 2 as const, formatValue: (v: number | null | undefined) => `${fmt(v, 3)}x` }]
        : []),
      { id: "base_net", label: "Baseline", type: "line", data: res.nav_baseline, color: "#94A3B8", lineWidth: 1, lineStyle: 2, formatValue: (v) => `${fmt(v, 3)}x` },
    ];

    const ddSeries: ChartPaneSpec["series"] = [
      {
        id: "dd_wi",
        label: "What-If DD%",
        type: "area",
        data: res.dd_whatif,
        color: "#EF4444",
        areaTopColor: "rgba(239,68,68,0.03)",
        areaBottomColor: "rgba(239,68,68,0.34)",
        invertFilledArea: true,
        lineWidth: 2,
        formatValue: (v) => fmt(v, 2, "%"),
      },
      ...(res.dd_gross_whatif
        ? [{ id: "dd_wg", label: "Gross DD%", type: "line" as const, data: res.dd_gross_whatif, color: "#F59E0B", lineWidth: 1 as const, lineStyle: 2 as const, formatValue: (v: number | null | undefined) => fmt(v, 2, "%") }]
        : []),
      { id: "dd_base", label: "Baseline DD%", type: "line", data: res.dd_baseline, color: "#94A3B8", lineWidth: 1, lineStyle: 2, formatValue: (v) => fmt(v, 2, "%") },
    ];

    const shSeries: ChartPaneSpec["series"] = [
      ...(res.sharpe_gross_whatif
        ? [{ id: "sh_wg", label: "Gross 63d", type: "line" as const, data: res.sharpe_gross_whatif, color: "#F59E0B", lineWidth: 1 as const, lineStyle: 2 as const, formatValue: (v: number | null | undefined) => fmt(v, 2) }]
        : []),
      {
        id: "sh_wi",
        label: "What-If Net",
        type: "line",
        data: res.sharpe_whatif,
        color: "#38BDF8",
        lineWidth: 2,
        formatValue: (v) => fmt(v, 2),
        priceLines: [
          { price: 0, color: "#334155", lineStyle: 2 },
          { price: 1, color: "rgba(16,185,129,0.45)", lineStyle: 2 },
        ],
      },
      { id: "sh_base", label: "Baseline", type: "line", data: res.sharpe_baseline, color: "#94A3B8", lineWidth: 1, lineStyle: 2, formatValue: (v) => fmt(v, 2) },
    ];

    const out: ChartPaneSpec[] = [
      { id: "nav", title: "1. Cumulative NAV", stretch: 2.0, logScale, series: navSeries },
      { id: "dd", title: "2. Underwater Drawdown (%)", stretch: 1.15, series: ddSeries },
      { id: "sh", title: "3. 63d Rolling Sharpe (Net vs Gross)", stretch: 1.3, series: shSeries },
    ];

    if (res.turn_whatif?.length) {
      out.push({
        id: "turn",
        title: "4. Daily 1-Way Turnover (%)",
        stretch: 1.15,
        series: [
          { id: "turn_w", label: "Daily", type: "histogram", data: res.turn_whatif, color: "rgba(56,189,248,0.32)", formatValue: (v) => fmt(v, 2, "%") },
          ...(res.turn_whatif_roll21
            ? [{ id: "turn_wma", label: "What-If 21d MA", type: "line" as const, data: res.turn_whatif_roll21, color: "#38BDF8", lineWidth: 2 as const, formatValue: (v: number | null | undefined) => fmt(v, 2, "%") }]
            : []),
          ...(res.turn_baseline
            ? [{ id: "turn_b", label: "Baseline", type: "line" as const, data: res.turn_baseline, color: "#94A3B8", lineWidth: 1 as const, lineStyle: 2 as const, formatValue: (v: number | null | undefined) => fmt(v, 2, "%") }]
            : []),
        ],
      });
    }
    return out;
  }, [res, logScale]);

  const hi = res && res.dates.length > 0 ? Math.min(Math.max(0, hoverIdx >= 0 ? hoverIdx : res.dates.length - 1), res.dates.length - 1) : -1;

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
        <div className="text-xs font-semibold uppercase text-sky-300" title="Direct execution via qam.portfolio.simulator._backtest">
          What-If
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

        {/* Synchronized Date HUD + Scale Toggle */}
        <div className="term-panel px-3 py-1 bg-[#0F1420]/95 flex items-center justify-between gap-2 font-mono-num text-[11px] border-sky-500/30">
          <span className="font-bold text-sky-300">{res && hi >= 0 ? res.dates[hi] : "—"}</span>
          <button
            onClick={() => setLogScale((v) => !v)}
            className={`h-5 px-2 rounded-[3px] border text-[10px] ${
              logScale ? "bg-sky-500/20 border-sky-400/70 text-sky-300" : "bg-[#0C0F16] border-[#242C3D] text-slate-400"
            }`}
          >
            {logScale ? "LOG" : "LIN"}
          </button>
        </div>

        {/* Single Multi-Pane Vertically Synchronized Performance Stack */}
        <div className="term-panel relative overflow-hidden">
          {loading && (
            <div className="absolute inset-0 z-20 flex items-center justify-center bg-[#090B10]/75 font-mono-num text-sm text-sky-300">
              ⟳
            </div>
          )}
          {res && panes.length > 0 && (
            <SyncedMultiPaneChart dates={res.dates} panes={panes} height={680} onHoverIndex={setHoverIdx} />
          )}
        </div>
      </section>
    </div>
  );
}
