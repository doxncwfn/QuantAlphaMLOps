import { useEffect, useMemo, useState } from "react";
import { Activity, ChevronDown, ChevronUp, FlaskConical, Plus, ShieldAlert, Sliders } from "lucide-react";
import { EnsembleBuilderPanel } from "../components/EnsembleBuilderPanel";
import { SyncedMultiPaneChart, type ChartPaneSpec } from "../components/SyncedMultiPaneChart";
import { SandboxTab } from "./SandboxTab";
import { api, fmt } from "../lib/api";
import type { LabTimeseriesResponse, LeaderboardRow } from "../lib/types";

interface StrategyLabTabProps {
  source: string;
  role: string;
  sleeve: string;
  onSelectSleeve: (sleeve: string) => void;
}

const WINDOWS = ["21", "63", "126", "252", "expanding"] as const;

interface HoverState {
  idx: number;
  date: string;
}

export function StrategyLabTab({ source, role, sleeve, onSelectSleeve }: StrategyLabTabProps) {
  const [labMode, setLabMode] = useState<"single" | "ensemble" | "sandbox">("single");
  const [incomingSleeve, setIncomingSleeve] = useState<{ source: string; sleeve: string; tick: number } | null>(null);
  const [windowVal, setWindowVal] = useState<string>("63");
  const [sharpeMode, setSharpeMode] = useState<"rolling" | "daily_bps">("rolling");
  const [logScale, setLogScale] = useState(false);
  const [showMkt, setShowMkt] = useState(true);
  const [showTailIc, setShowTailIc] = useState(false);
  const [showBoard, setShowBoard] = useState(false);
  const [sortKey, setSortKey] = useState<keyof LeaderboardRow>("net5_sharpe");

  const [ts, setTs] = useState<LabTimeseriesResponse | null>(null);
  const [rows, setRows] = useState<LeaderboardRow[]>([]);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [hover, setHover] = useState<HoverState | null>(null);

  useEffect(() => {
    const ac = new AbortController();
    api
      .leaderboard(source, ac.signal)
      .then((r) => setRows(r.rows))
      .catch(() => {});
    return () => ac.abort();
  }, [source]);

  useEffect(() => {
    if (!sleeve) {
      setTs(null);
      setErr(null);
      setLoading(false);
      return;
    }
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

  const panes: ChartPaneSpec[] = useMemo(() => {
    if (!ts || ts.dates.length === 0) return [];
    const navSeries: ChartPaneSpec["series"] = [
      { id: "nav_g", label: "Gross", type: "line", data: ts.nav_gross, color: "#F59E0B", lineWidth: 1, lineStyle: 2, formatValue: (v) => `${fmt(v, 3)}x` },
      { id: "nav_n2", label: "Net@2", type: "line", data: ts.nav_net2, color: "#94A3B8", lineWidth: 1, formatValue: (v) => `${fmt(v, 3)}x` },
      { id: "nav_n5", label: "Net@5", type: "line", data: ts.nav_net5, color: "#38BDF8", lineWidth: 2, formatValue: (v) => `${fmt(v, 3)}x` },
      { id: "nav_a5", label: "AllIn@5", type: "line", data: ts.nav_allin5, color: "#10B981", lineWidth: 1, formatValue: (v) => `${fmt(v, 3)}x` },
    ];
    if (showMkt) {
      navSeries.push({ id: "nav_mkt", label: "Mkt", type: "line", data: ts.nav_mkt, color: "#64748B", lineWidth: 1, lineStyle: 1, formatValue: (v) => `${fmt(v, 3)}x` });
    }

    const sharpeSeries: ChartPaneSpec["series"] =
      sharpeMode === "rolling"
        ? [
            { id: "sh_g", label: "Gross", type: "line", data: ts.sharpe_gross, color: "#F59E0B", lineWidth: 1, lineStyle: 2, formatValue: (v) => fmt(v, 2) },
            {
              id: "sh_n5",
              label: "Net@5",
              type: "line",
              data: ts.sharpe_net5,
              color: "#38BDF8",
              lineWidth: 2,
              formatValue: (v) => fmt(v, 2),
              priceLines: [
                { price: 0, color: "#334155", lineStyle: 2 },
                { price: 1, color: "rgba(16,185,129,0.45)", lineStyle: 2 },
              ],
            },
          ]
        : [
            {
              id: "daily_bps",
              label: "Net@5 bps",
              type: "histogram",
              data: ts.daily_net5_bps,
              color: "rgba(16,185,129,0.75)",
              negColor: "rgba(239,68,68,0.75)",
              formatValue: (v) => fmt(v, 1, " bps"),
            },
          ];

    const icSeries: ChartPaneSpec["series"] = [
      {
        id: "ic_d",
        label: "Daily",
        type: "histogram",
        data: ts.ic_daily,
        color: "rgba(16,185,129,0.45)",
        negColor: "rgba(239,68,68,0.45)",
        formatValue: (v) => fmt(v, 4),
      },
      { id: "ic_ma", label: "21d MA", type: "line", data: ts.ic_roll21, color: "#A78BFA", lineWidth: 2, formatValue: (v) => fmt(v, 4) },
    ];
    if (showTailIc && ts.tail_ic.length > 0) {
      icSeries.push({ id: "ic_tail", label: "Tail", type: "line", data: ts.tail_ic, color: "#38BDF8", lineWidth: 1, formatValue: (v) => fmt(v, 4) });
    }

    return [
      {
        id: "nav",
        title: "1. Cumulative NAV",
        stretch: 2.0,
        logScale,
        series: navSeries,
      },
      {
        id: "sharpe",
        title:
          sharpeMode === "rolling"
            ? `2. ${windowVal === "expanding" ? "Expanding" : `${windowVal}d Rolling`} Sharpe`
            : "2. Daily Return (bps)",
        stretch: 1.35,
        series: sharpeSeries,
      },
      {
        id: "dd",
        title: "3. Underwater Drawdown (%)",
        stretch: 1.15,
        series: [
          { id: "dd_g", label: "Gross", type: "line", data: ts.dd_gross, color: "#F59E0B", lineWidth: 1, lineStyle: 2, formatValue: (v) => fmt(v, 2, "%") },
          {
            id: "dd_n5",
            label: "Net@5",
            type: "area",
            data: ts.dd_net5,
            color: "#EF4444",
            areaTopColor: "rgba(239,68,68,0.03)",
            areaBottomColor: "rgba(239,68,68,0.38)",
            invertFilledArea: true,
            lineWidth: 2,
            formatValue: (v) => fmt(v, 2, "%"),
          },
        ],
      },
      {
        id: "ic",
        title: `4. Daily Rank IC (${role})`,
        stretch: 1.15,
        series: icSeries,
      },
      {
        id: "turn",
        title: "5. Daily 1-Way Turnover (%)",
        stretch: 1.2,
        series: [
          { id: "turn_d", label: "Daily", type: "histogram", data: ts.turn_1way, color: "rgba(56,189,248,0.35)", formatValue: (v) => fmt(v, 2, "%") },
          {
            id: "turn_ma",
            label: "21d MA",
            type: "line",
            data: ts.turn_roll21,
            color: "#38BDF8",
            lineWidth: 2,
            formatValue: (v) => fmt(v, 2, "%"),
            priceLines: [{ price: 30, color: "rgba(245,158,11,0.55)", lineStyle: 2, axisLabelVisible: true, title: "30%" }],
          },
        ],
      },
    ];
  }, [ts, logScale, showMkt, sharpeMode, windowVal, showTailIc, role]);

  const sortedRows = useMemo(() => {
    return [...rows].sort((a, b) => {
      const av = Number(a[sortKey] ?? -9999);
      const bv = Number(b[sortKey] ?? -9999);
      return bv - av;
    });
  }, [rows, sortKey]);

  const hi = hover && ts && hover.idx < ts.dates.length ? hover.idx : (ts ? ts.dates.length - 1 : -1);

  const sendToEnsemble = (sl: string) => {
    setIncomingSleeve({ source, sleeve: sl, tick: Date.now() });
    setLabMode("ensemble");
  };

  return (
    <div className="flex flex-col gap-2.5">
      {/* Unified Mode Switcher Bar */}
      <div className="flex items-center justify-between gap-2 font-mono-num text-[11px]">
        <div className="inline-flex rounded-[4px] border border-[#222938] bg-[#0B0E14] p-0.5 gap-0.5">
          <button
            onClick={() => setLabMode("single")}
            className={`inline-flex h-6 items-center gap-1.5 rounded-[3px] px-2.5 text-[11px] transition-colors ${
              labMode === "single"
                ? "bg-[#171E2E] text-sky-300 border border-sky-500/40 font-semibold"
                : "text-slate-400 hover:text-slate-200 border border-transparent"
            }`}
          >
            <Activity className="h-3.5 w-3.5" /> Single Sleeve
          </button>
          <button
            onClick={() => setLabMode("ensemble")}
            className={`inline-flex h-6 items-center gap-1.5 rounded-[3px] px-2.5 text-[11px] transition-colors ${
              labMode === "ensemble"
                ? "bg-[#171E2E] text-sky-300 border border-sky-500/40 font-semibold"
                : "text-slate-400 hover:text-slate-200 border border-transparent"
            }`}
          >
            <FlaskConical className="h-3.5 w-3.5" /> Ensemble Builder
          </button>
          <button
            onClick={() => setLabMode("sandbox")}
            className={`inline-flex h-6 items-center gap-1.5 rounded-[3px] px-2.5 text-[11px] transition-colors ${
              labMode === "sandbox"
                ? "bg-[#171E2E] text-sky-300 border border-sky-500/40 font-semibold"
                : "text-slate-400 hover:text-slate-200 border border-transparent"
            }`}
          >
            <Sliders className="h-3.5 w-3.5" /> What-If Sandbox
          </button>
        </div>
        {labMode === "single" && sleeve && (
          <button
            onClick={() => sendToEnsemble(sleeve)}
            title="Add active sleeve to Ensemble Builder pool"
            className="inline-flex h-6 items-center gap-1 rounded-[3px] border border-emerald-500/40 bg-emerald-500/10 px-2 text-[10px] text-emerald-300 hover:bg-emerald-500/20"
          >
            <Plus className="h-3 w-3" /> To Ensemble
          </button>
        )}
      </div>

      {/* Keep EnsembleBuilderPanel mounted (hidden when in other modes) to preserve pins & pool */}
      <div className={labMode === "ensemble" ? "block" : "hidden"}>
        <EnsembleBuilderPanel activeSource={source} incomingSleeve={incomingSleeve} />
      </div>

      {labMode === "sandbox" && <SandboxTab source={source} role={role} sleeve={sleeve} />}

      {labMode === "single" && !sleeve && (
        <div className="term-panel p-4 flex flex-wrap items-center justify-between gap-3 font-mono-num text-xs">
          <div className="text-slate-300">
            No saved weight sleeves in <span className="text-sky-300 font-semibold">{source}</span>. Signal predictions are available in{" "}
            <span className="text-slate-100">What-If Sandbox</span> (Signal-to-Book) or <span className="text-slate-100">Ensemble Builder</span>.
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={() => setLabMode("sandbox")}
              className="h-7 rounded-[3px] border border-sky-500/50 bg-sky-500/15 px-3 text-[11px] text-sky-300 hover:bg-sky-500/25"
            >
              Open Signal Sandbox
            </button>
            <button
              onClick={() => setLabMode("ensemble")}
              className="h-7 rounded-[3px] border border-emerald-500/50 bg-emerald-500/15 px-3 text-[11px] text-emerald-300 hover:bg-emerald-500/25"
            >
              Open Ensemble Builder
            </button>
          </div>
        </div>
      )}

      {labMode === "single" && sleeve && (
        <>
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
              <div className="flex flex-wrap items-center gap-3 mt-1 font-mono-num text-[11px]">
                <span title="Gross Sharpe"><span className="text-slate-500">G </span><span className="text-amber-300">{fmt(ts.kpis.gross_sharpe, 2)}</span></span>
                <span title="Net@5 Sharpe"><span className="text-slate-500">N5 </span><span className="text-sky-300 font-semibold">{fmt(ts.kpis.net5_sharpe, 2)}</span></span>
                <span title="All-In@5 Sharpe"><span className="text-slate-500">AI </span><span className="text-emerald-400">{fmt(ts.kpis.allin5_sharpe, 2)}</span></span>
                <span title="Max Drawdown @5bp"><span className="text-slate-500">DD </span><span className="text-rose-400">-{fmt(ts.kpis.mdd5_pct, 1, "%")}</span></span>
                <span title="Daily 1-Way Turnover"><span className="text-slate-500">1W </span><span>{fmt(ts.kpis.daily_1way_pct, 1, "%")}</span></span>
                <span title="Breakeven Cost"><span className="text-slate-500">BE </span><span className="text-emerald-300">{fmt(ts.kpis.breakeven_bps, 1, "bp")}</span></span>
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

      {/* Sticky Synchronized Date/Regime HUD */}
      <div className="sticky top-0 z-20 term-panel px-3 py-1 bg-[#0F1420]/95 backdrop-blur flex flex-wrap items-center justify-between gap-2 font-mono-num text-[11px] border-sky-500/30">
        {ts && hi >= 0 ? (
          <div className="flex flex-wrap items-center gap-2.5">
            <span className="font-bold text-sky-300">{ts.dates[hi]}</span>
            <span className="rounded bg-[#1B2233] px-1.5 py-0.5 text-[10px] text-slate-300">{ts.folds[hi] || "—"}</span>
            <span className="rounded bg-[#192231] px-1.5 py-0.5 text-[10px] text-cyan-300">{ts.regimes[hi] || "—"}</span>
            <span className="text-[10px] text-slate-400">EFF_N {fmt(ts.eff_n[hi], 0)}</span>
          </div>
        ) : (
          <span className="text-slate-500">—</span>
        )}
      </div>

      {/* Single Multi-Pane Vertically Synchronized Chart Stack (Stock Explorer pattern) */}
      <div className="term-panel relative overflow-hidden">
        {loading && (
          <div className="absolute inset-0 z-20 flex items-center justify-center bg-[#090B10]/75 font-mono-num text-sm text-sky-300">
            ⟳
          </div>
        )}
        {err && <div className="p-3 font-mono-num text-xs text-rose-400">{err}</div>}
        {ts && panes.length > 0 && (
          <SyncedMultiPaneChart
            dates={ts.dates}
            panes={panes}
            height={740}
            onHoverIndex={(i) => setHover({ idx: i, date: ts.dates[i] })}
          />
        )}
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
        </>
      )}
    </div>
  );
}
