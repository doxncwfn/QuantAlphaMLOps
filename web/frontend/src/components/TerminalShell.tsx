import { useEffect, useRef, useState } from "react";
import {
  Activity,
  Box,
  CandlestickChart,
  Cpu,
  GitBranch,
  Layers,
  Network,
  Search,
  ShieldAlert,
  Sliders,
} from "lucide-react";
import { api } from "../lib/api";
import type { SleeveMeta, SourceInfo, StockSearchItem, TabId } from "../lib/types";

interface TerminalShellProps {
  sources: SourceInfo[];
  activeSource: string;
  onSourceChange: (id: string) => void;
  activeRole: string;
  onRoleChange: (role: string) => void;
  activeSleeve: string;
  onSleeveChange: (sleeve: string) => void;
  activeTab: TabId;
  onTabChange: (tab: TabId) => void;
  onJumpStock: (stock: StockSearchItem) => void;
  children: React.ReactNode;
}

const TABS: Array<{ id: TabId; label: string; keyNum: string; icon: typeof CandlestickChart }> = [
  { id: "stock", label: "Stock Explorer", keyNum: "1", icon: CandlestickChart },
  { id: "lab", label: "Strategy Lab", keyNum: "2", icon: Activity },
  { id: "rankings", label: "Ranking Path", keyNum: "3", icon: GitBranch },
  { id: "box3d", label: "3D Day Box", keyNum: "4", icon: Box },
  { id: "signal_gate", label: "Signal & Gate Alpha", keyNum: "5", icon: Cpu },
  { id: "attribution", label: "Risk & Factors", keyNum: "6", icon: Layers },
  { id: "sleeves", label: "Sleeves & Tranches", keyNum: "7", icon: Network },
  { id: "sandbox", label: "What-If Sandbox", keyNum: "8", icon: Sliders },
];

export function TerminalShell({
  sources,
  activeSource,
  onSourceChange,
  activeRole,
  onRoleChange,
  activeSleeve,
  onSleeveChange,
  activeTab,
  onTabChange,
  onJumpStock,
  children,
}: TerminalShellProps) {
  const srcObj = sources.find((s) => s.id === activeSource) ?? sources[0];
  const sleeveObj: SleeveMeta | undefined = srcObj?.sleeves.find((s) => s.name === activeSleeve);

  const [query, setQuery] = useState("");
  const [results, setResults] = useState<StockSearchItem[]>([]);
  const [openSearch, setOpenSearch] = useState(false);
  const inputRef = useRef<HTMLInputElement | null>(null);

  // Keyboard shortcuts: `/` focuses symbol jump, `1`-`7` switches tabs when not typing
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      const typing = tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA";
      if (e.key === "/" && !typing) {
        e.preventDefault();
        inputRef.current?.focus();
        setOpenSearch(true);
      } else if (e.key === "Escape") {
        setOpenSearch(false);
        inputRef.current?.blur();
      } else if (!typing && !e.metaKey && !e.ctrlKey && !e.altKey) {
        const idx = Number(e.key) - 1;
        if (idx >= 0 && idx < TABS.length) {
          onTabChange(TABS[idx].id);
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onTabChange]);

  useEffect(() => {
    if (!openSearch) return;
    const ac = new AbortController();
    const timer = setTimeout(() => {
      api
        .searchStocks(query, 12, ac.signal)
        .then((r) => setResults(r.items))
        .catch(() => {});
    }, 100);
    return () => {
      clearTimeout(timer);
      ac.abort();
    };
  }, [query, openSearch]);

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-[#090B10] text-[#E6EDF7]">
      {/* Slim Institutional Top Bar */}
      <header className="flex h-11 shrink-0 items-center justify-between gap-3 border-b border-[#222938] bg-[#0D1017] px-3">
        <div className="flex items-center gap-3 min-w-0">
          <div className="flex items-center gap-1.5 pr-2 border-r border-[#222938]">
            <span className="inline-block h-2 w-2 rounded-full bg-emerald-400 shadow-[0_0_8px_#10b981]" />
            <span className="font-mono-num text-xs font-semibold tracking-wider text-slate-100">
              QAM<span className="text-sky-400">//</span>LAB
            </span>
          </div>

          {/* Dataset Source */}
          <label className="flex items-center gap-1.5 text-[11px] text-slate-400 shrink-0">
            <span className="uppercase tracking-wider">SRC</span>
            <select
              value={activeSource}
              onChange={(e) => onSourceChange(e.target.value)}
              className="term-input h-7 px-2 font-mono-num text-[11px] w-[220px] truncate"
            >
              {sources.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.label}
                </option>
              ))}
            </select>
          </label>

          {/* Model Role */}
          <div className="flex items-center gap-1">
            <span className="text-[11px] uppercase tracking-wider text-slate-400 mr-0.5">ROLE</span>
            {(srcObj?.roles ?? ["raw_t1"]).map((r) => (
              <button
                key={r}
                onClick={() => onRoleChange(r)}
                className={`h-6 px-2 rounded-[3px] font-mono-num text-[11px] border transition-colors ${
                  activeRole === r
                    ? "bg-sky-500/20 border-sky-400/70 text-sky-300"
                    : "bg-[#0C0F16] border-[#242C3D] text-slate-400 hover:text-slate-200"
                }`}
              >
                {r}
              </button>
            ))}
          </div>

          {/* Active Sleeve */}
          <label className="flex items-center gap-1.5 text-[11px] text-slate-400 min-w-0">
            <span className="uppercase tracking-wider">SLEEVE</span>
            <select
              value={activeSleeve}
              onChange={(e) => onSleeveChange(e.target.value)}
              className="term-input h-7 px-2 font-mono-num text-[11px] max-w-[250px]"
            >
              {(srcObj?.sleeves ?? []).map((sl) => (
                <option key={sl.name} value={sl.name}>
                  {sl.name}
                </option>
              ))}
            </select>
          </label>

          {/* Validity Warning Badges */}
          {sleeveObj?.oos_tuned && (
            <span
              title={sleeveObj.oos_reason ?? "Constants fixed after reading OOS results"}
              className="inline-flex items-center gap-1 rounded-[3px] border border-amber-500/40 bg-amber-500/10 px-1.5 py-0.5 font-mono-num text-[10px] font-medium text-amber-300 shrink-0"
            >
              <ShieldAlert className="h-3 w-3" /> OOS_TUNED
            </span>
          )}
          {sleeveObj?.oos_selected && (
            <span
              title={sleeveObj.oos_reason ?? "Selected on OOS performance"}
              className="inline-flex items-center gap-1 rounded-[3px] border border-rose-500/40 bg-rose-500/10 px-1.5 py-0.5 font-mono-num text-[10px] font-medium text-rose-300 shrink-0"
            >
              <ShieldAlert className="h-3 w-3" /> OOS_SELECTED
            </span>
          )}
        </div>

        {/* Quick Symbol Jump */}
        <div className="relative w-56 shrink-0">
          <Search className="pointer-events-none absolute left-2 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-slate-500" />
          <input
            ref={inputRef}
            value={query}
            onFocus={() => setOpenSearch(true)}
            onBlur={() => setTimeout(() => setOpenSearch(false), 160)}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Jump ticker / PERMNO  (/)"
            className="term-input h-7 w-full pl-7 pr-2 font-mono-num text-[11px]"
          />
          {openSearch && results.length > 0 && (
            <div className="absolute right-0 top-8 z-50 w-80 max-h-72 overflow-y-auto rounded border border-[#2A3347] bg-[#121620] shadow-2xl">
              {results.map((it) => (
                <button
                  key={it.security_id}
                  onMouseDown={(e) => {
                    e.preventDefault();
                    onJumpStock(it);
                    setOpenSearch(false);
                    setQuery("");
                  }}
                  className="flex w-full items-center justify-between gap-2 border-b border-[#1D2332] px-2.5 py-1.5 text-left hover:bg-[#1A2130]"
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5">
                      <span className="font-mono-num text-xs font-semibold text-sky-300">{it.ticker}</span>
                      <span className="font-mono-num text-[10px] text-slate-500">#{it.security_id}</span>
                    </div>
                    <div className="truncate text-[11px] text-slate-400">{it.comnam}</div>
                  </div>
                  <span className="shrink-0 rounded bg-[#1A202E] px-1.5 py-0.5 font-mono-num text-[10px] text-slate-400">
                    {it.sector.split("_")[0]}
                  </span>
                </button>
              ))}
            </div>
          )}
        </div>
      </header>

      {/* 7-Tab Navigation Rail */}
      <nav className="flex h-9 shrink-0 items-center gap-1 border-b border-[#222938] bg-[#0B0E14] px-3 overflow-x-auto">
        {TABS.map((t) => {
          const Icon = t.icon;
          const active = activeTab === t.id;
          return (
            <button
              key={t.id}
              onClick={() => onTabChange(t.id)}
              className={`flex h-7 items-center gap-1.5 rounded-[3px] px-2.5 text-xs font-medium transition-colors whitespace-nowrap ${
                active
                  ? "bg-[#171E2E] text-sky-300 border border-sky-500/40"
                  : "text-slate-400 hover:text-slate-200 hover:bg-[#121722] border border-transparent"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              <span>{t.label}</span>
              <span className="font-mono-num text-[10px] text-slate-600">{t.keyNum}</span>
            </button>
          );
        })}
      </nav>

      {/* Workspace Viewport */}
      <main className="flex-1 overflow-y-auto p-3">{children}</main>
    </div>
  );
}
