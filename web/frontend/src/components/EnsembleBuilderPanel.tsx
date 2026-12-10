import { useEffect, useMemo, useState } from "react";
import type { EChartsCoreOption } from "echarts";
import { Check, ChevronDown, ChevronRight, Copy, FlaskConical, Pin, Play, Plus, Sparkles, X } from "lucide-react";
import { EChartBox } from "./EChartBox";
import { SyncedMultiPaneChart, type ChartPaneSpec } from "./SyncedMultiPaneChart";
import { api, fmt } from "../lib/api";
import type {
  AllocMethod,
  AllocationSpec,
  OverlaySpec,
  PlaygroundCatalogResponse,
  PlaygroundMemberSpec,
  PlaygroundPreset,
  PlaygroundRequestPayload,
  PlaygroundResponse,
  PlaygroundRule,
  ScoreRoleWeight,
} from "../lib/types";

interface EnsembleBuilderPanelProps {
  activeSource: string;
  incomingSleeve?: { source: string; sleeve: string; tick: number } | null;
}

interface PinnedRun {
  id: string;
  color: string;
  label: string;
  res: PlaygroundResponse;
}

const PIN_COLORS = ["#A78BFA", "#F59E0B", "#EC4899", "#22D3EE"];
const STACK_COLORS = [
  "#38BDF8",
  "#10B981",
  "#F59E0B",
  "#A78BFA",
  "#FB7185",
  "#22D3EE",
  "#818CF8",
  "#34D399",
  "#F97316",
  "#E879F9",
];

let uidCounter = 100;
const nextId = (prefix: string) => `${prefix}_${++uidCounter}`;

export function EnsembleBuilderPanel({ activeSource, incomingSleeve }: EnsembleBuilderPanelProps) {
  const [catalog, setCatalog] = useState<PlaygroundCatalogResponse | null>(null);
  const [openAlloc, setOpenAlloc] = useState(false);
  const [openOverlay, setOpenOverlay] = useState(false);
  const [bottomTab, setBottomTab] = useState<"schedule" | "constituents">("schedule");

  // Builder state
  const [recipeName, setRecipeName] = useState("Custom Ensemble");
  const [baseSource, setBaseSource] = useState(activeSource);
  const [members, setMembers] = useState<PlaygroundMemberSpec[]>([]);
  const [alloc, setAlloc] = useState<AllocationSpec>({
    method: "erc",
    cov_estimator: "ledoit_wolf",
    window_mode: "expanding",
    roll_window: 126,
    rebal_freq: 21,
    warmup: 252,
    purge: 6,
    w_max: 0.45,
    ema_alpha: 0.5,
    hyst_tau: 0.0,
    l2_reg: 0.1,
  });
  const [overlay, setOverlay] = useState<OverlaySpec>({
    exec_mode: "none",
    band_bps: 10.0,
    partial_gamma: 0.35,
    max_daily_1way_pct: 15.0,
    max_single_w_pct: 5.0,
    max_gross: 2.0,
    vol_target_enabled: false,
    target_vol_pct: 9.0,
    dd_brake_enabled: false,
    dd_start_pct: 3.5,
  });
  const [costBps, setCostBps] = useState(5.0);
  const [useImpact, setUseImpact] = useState(true);
  const [oosOnly, setOosOnly] = useState(true);
  const [logScale, setLogScale] = useState(false);

  // Pool Adder sub-tabs
  const [adderTab, setAdderTab] = useState<"sleeves" | "rules" | "blend">("sleeves");
  const [crossVersion, setCrossVersion] = useState(true);
  const [sleeveFilter, setSleeveFilter] = useState("");

  // Rule Builder draft
  const [ruleSource, setRuleSource] = useState(activeSource);
  const [ruleRole, setRuleRole] = useState("");
  const [ruleKind, setRuleKind] = useState<PlaygroundRule>("top10_HOLD5");
  const [ruleTopQ, setRuleTopQ] = useState(0.1);
  const [ruleHold, setRuleHold] = useState(5);

  // Method B Score Blend draft
  const [blendNorm, setBlendNorm] = useState<"rank" | "zscore">("rank");
  const [blendRule, setBlendRule] = useState<PlaygroundRule>("top10_HOLD5");
  const [blendHold, setBlendHold] = useState(5);
  const [blendWeights, setBlendWeights] = useState<Record<string, number>>({});

  // Run & Compare state
  const [res, setRes] = useState<PlaygroundResponse | null>(null);
  const [pinned, setPinned] = useState<PinnedRun[]>([]);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [hoverIdx, setHoverIdx] = useState<number>(-1);

  const buildPayload = (
    override?: Partial<PlaygroundRequestPayload>,
  ): PlaygroundRequestPayload => ({
    name: recipeName,
    base_source: baseSource,
    members,
    allocation: alloc,
    overlay,
    cost_bps: costBps,
    impact_eta: 0.1,
    book_size: 20_000_000,
    borrow_ann: 0.005,
    use_impact: useImpact,
    oos_only: oosOnly,
    ...override,
  });

  const executeRun = (payload: PlaygroundRequestPayload, signal?: AbortSignal) => {
    if (!payload.members.length) {
      setErr("Add at least 1 strategy member to run the ensemble.");
      return;
    }
    setLoading(true);
    setErr(null);
    api
      .runPlayground(payload, signal)
      .then((out) => {
        setRes(out);
        setHoverIdx(out.dates.length - 1);
      })
      .catch((e) => {
        if (e.name !== "AbortError") setErr(String(e));
      })
      .finally(() => setLoading(false));
  };

  const applyPreset = (preset: PlaygroundPreset, autoRun = true) => {
    const p = preset.payload;
    setRecipeName(p.name);
    setBaseSource(p.base_source);
    setMembers(p.members.map((m) => ({ ...m })));
    setAlloc({
      cov_estimator: "ledoit_wolf",
      window_mode: "expanding",
      roll_window: 126,
      rebal_freq: 21,
      warmup: 252,
      purge: 6,
      w_max: 0.5,
      ema_alpha: 0.5,
      hyst_tau: 0.0,
      l2_reg: 0.1,
      ...p.allocation,
    });
    setOverlay({
      band_bps: 10.0,
      partial_gamma: 0.35,
      max_daily_1way_pct: 15.0,
      max_single_w_pct: 5.0,
      max_gross: 2.0,
      vol_target_enabled: false,
      target_vol_pct: 9.0,
      dd_brake_enabled: false,
      dd_start_pct: 3.5,
      ...p.overlay,
    });
    setCostBps(p.cost_bps);
    setOosOnly(p.oos_only);
    if (autoRun) executeRun(p);
  };

  // Load catalog + auto-run first preset on mount
  useEffect(() => {
    const ac = new AbortController();
    api
      .playgroundCatalog(ac.signal)
      .then((cat) => {
        setCatalog(cat);
        const defaultSrc =
          cat.sources.find((s) => s.id === activeSource) ??
          cat.sources.find((s) => s.roles.length > 0) ??
          cat.sources[0];
        if (defaultSrc) {
          setBaseSource((prev) => prev || defaultSrc.id);
          setRuleSource((prev) => prev || defaultSrc.id);
          setRuleRole((prev) => prev || defaultSrc.roles[0] || "");
        }
        // Initialize default blend weights for all roles across sources
        const bw: Record<string, number> = {};
        cat.sources.forEach((s) => {
          s.roles.forEach((r) => {
            bw[`${s.id}::${r}`] = defaultSrc && s.id === defaultSrc.id ? 1 : 0;
          });
        });
        setBlendWeights(bw);
        if (cat.presets.length > 0) {
          applyPreset(cat.presets[0], true);
        }
      })
      .catch((e) => {
        if (e.name !== "AbortError") setErr(String(e));
      });
    return () => ac.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Sync activeSource changes from top bar into Rule/Base source selectors
  useEffect(() => {
    if (!activeSource) return;
    setBaseSource(activeSource);
    setRuleSource(activeSource);
    const s = catalog?.sources.find((x) => x.id === activeSource);
    if (s && s.roles.length > 0 && !s.roles.includes(ruleRole)) {
      setRuleRole(s.roles[0]);
    }
  }, [activeSource, catalog, ruleRole]);

  // Append sleeve sent from Single Sleeve mode
  useEffect(() => {
    if (!incomingSleeve?.sleeve) return;
    addWeightSleeve(incomingSleeve.source, incomingSleeve.sleeve);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [incomingSleeve?.tick]);

  // Available weight-backed sleeves from active source or all sources (cross-version)
  const availableSleeves = useMemo(() => {
    if (!catalog) return [];
    const srcs = crossVersion ? catalog.sources : catalog.sources.filter((s) => s.id === baseSource);
    const q = sleeveFilter.trim().toLowerCase();
    const out: Array<{ source: string; sleeve: string; group: string }> = [];
    for (const s of srcs) {
      for (const sl of s.sleeves) {
        if (!sl.has_weights) continue;
        if (q && !sl.name.toLowerCase().includes(q) && !s.id.toLowerCase().includes(q)) continue;
        out.push({ source: s.id, sleeve: sl.name, group: sl.group });
      }
    }
    return out;
  }, [catalog, crossVersion, baseSource, sleeveFilter]);

  const ruleRoles = useMemo(() => {
    const s = catalog?.sources.find((x) => x.id === ruleSource) ?? catalog?.sources[0];
    return s?.roles ?? ["raw_t1"];
  }, [catalog, ruleSource]);

  const addWeightSleeve = (srcId: string, sleeveName: string) => {
    if (members.length >= 12) return;
    if (members.some((m) => m.kind === "weight_sleeve" && m.source === srcId && m.sleeve === sleeveName)) return;
    setMembers((prev) => [
      ...prev,
      {
        id: nextId("sl"),
        label: srcId === baseSource ? sleeveName : `${srcId}:${sleeveName}`,
        kind: "weight_sleeve",
        source: srcId,
        sleeve: sleeveName,
        static_weight: 1.0,
      },
    ]);
  };

  const addRuleSleeve = () => {
    if (members.length >= 12) return;
    const lbl = `${ruleSource === baseSource ? "" : `${ruleSource}:`}${ruleRole}__${ruleKind}${ruleKind === "top10_HOLD5" ? `(${ruleHold}d)` : ""}`;
    setMembers((prev) => [
      ...prev,
      {
        id: nextId("rl"),
        label: lbl,
        kind: "rule_sleeve",
        source: ruleSource,
        role: ruleRole,
        rule: ruleKind,
        top_q: ruleTopQ,
        buf_exit_q: Math.min(0.45, ruleTopQ * 2),
        hold_days: ruleHold,
        static_weight: 1.0,
      },
    ]);
  };

  const addScoreBlend = () => {
    if (members.length >= 12) return;
    const chosen: ScoreRoleWeight[] = Object.entries(blendWeights)
      .filter(([, w]) => w > 0)
      .map(([k, weight]) => {
        const [source, role] = k.split("::");
        return { source, role, weight };
      });
    if (!chosen.length) return;
    const tag = chosen.map((c) => c.role).join("+");
    setMembers((prev) => [
      ...prev,
      {
        id: nextId("bl"),
        label: `Blend(${blendNorm}:${tag})__${blendRule}`,
        kind: "score_blend",
        source: baseSource,
        norm: blendNorm,
        blend_roles: chosen,
        rule: blendRule,
        top_q: 0.1,
        buf_exit_q: 0.2,
        hold_days: blendHold,
        static_weight: 1.0,
      },
    ]);
  };

  const pinCurrent = () => {
    if (!res) return;
    setPinned((prev) => {
      const next = prev.length >= 4 ? prev.slice(1) : [...prev];
      const used = new Set(next.map((x) => x.color));
      const col = PIN_COLORS.find((c) => !used.has(c)) ?? PIN_COLORS[next.length % PIN_COLORS.length];
      return [
        ...next,
        {
          id: nextId("pin"),
          color: col,
          label: `${res.name} [${res.allocator}]`,
          res,
        },
      ];
    });
  };

  const copyRecipeJson = () => {
    navigator.clipboard?.writeText(JSON.stringify(buildPayload(), null, 2)).catch(() => {});
    setCopied(true);
    setTimeout(() => setCopied(false), 1400);
  };

  // --- Vertically Synchronized Multi-Pane Performance Stack (NAV + DD + 63d Sharpe Net/Gross + Netting Turnover) ---
  const perfPanes: ChartPaneSpec[] = useMemo(() => {
    if (!res || res.dates.length === 0) return [];

    const alignPinned = (p: PinnedRun, arr: Array<number | null>) => {
      const m = new Map<string, number | null>();
      p.res.dates.forEach((d, i) => m.set(d, arr[i]));
      return res.dates.map((d) => m.get(d) ?? null);
    };

    const navSeries: ChartPaneSpec["series"] = [
      { id: "ens_net", label: `Net@${res.cost_bps}bp`, type: "line", data: res.nav_ens, color: "#38BDF8", lineWidth: 2, formatValue: (v) => `${fmt(v, 3)}x` },
      ...(res.nav_gross
        ? [{ id: "ens_gross", label: "Gross", type: "line" as const, data: res.nav_gross, color: "#F59E0B", lineWidth: 1 as const, lineStyle: 2 as const, formatValue: (v: number | null | undefined) => `${fmt(v, 3)}x` }]
        : []),
      { id: "ew_net", label: "EW Netted", type: "line", data: res.nav_ew, color: "#94A3B8", lineWidth: 1, lineStyle: 2, formatValue: (v) => `${fmt(v, 3)}x` },
      { id: "best", label: "Best Single", type: "line", data: res.nav_best, color: "#10B981", lineWidth: 1, lineStyle: 1, formatValue: (v) => `${fmt(v, 3)}x` },
      ...pinned.map((p, i) => ({
        id: `pin_nav_${p.id}`,
        label: `Pin${i + 1}`,
        type: "line" as const,
        data: alignPinned(p, p.res.nav_ens),
        color: p.color,
        lineWidth: 2 as const,
        formatValue: (v: number | null | undefined) => `${fmt(v, 3)}x`,
      })),
    ];

    const ddSeries: ChartPaneSpec["series"] = [
      {
        id: "dd_ens",
        label: "Active DD%",
        type: "area",
        data: res.dd_ens,
        color: "#EF4444",
        areaTopColor: "rgba(239,68,68,0.03)",
        areaBottomColor: "rgba(239,68,68,0.34)",
        invertFilledArea: true,
        lineWidth: 2,
        formatValue: (v) => fmt(v, 2, "%"),
      },
      ...(res.dd_gross
        ? [{ id: "dd_gross", label: "Gross DD%", type: "line" as const, data: res.dd_gross, color: "#F59E0B", lineWidth: 1 as const, lineStyle: 2 as const, formatValue: (v: number | null | undefined) => fmt(v, 2, "%") }]
        : []),
      { id: "dd_ew", label: "EW DD%", type: "line", data: res.dd_ew, color: "#94A3B8", lineWidth: 1, lineStyle: 2, formatValue: (v) => fmt(v, 2, "%") },
      ...pinned.map((p, i) => ({
        id: `pin_dd_${p.id}`,
        label: `Pin${i + 1}`,
        type: "line" as const,
        data: alignPinned(p, p.res.dd_ens),
        color: p.color,
        lineWidth: 1 as const,
        formatValue: (v: number | null | undefined) => fmt(v, 2, "%"),
      })),
    ];

    const shSeries: ChartPaneSpec["series"] = [
      ...(res.sharpe63_gross
        ? [{ id: "sh_gross", label: "Gross 63d", type: "line" as const, data: res.sharpe63_gross, color: "#F59E0B", lineWidth: 1 as const, lineStyle: 2 as const, formatValue: (v: number | null | undefined) => fmt(v, 2) }]
        : []),
      {
        id: "sh_net",
        label: "Net 63d",
        type: "line",
        data: res.sharpe63_ens,
        color: "#38BDF8",
        lineWidth: 2,
        formatValue: (v) => fmt(v, 2),
        priceLines: [
          { price: 0, color: "#334155", lineStyle: 2 },
          { price: 1, color: "rgba(16,185,129,0.45)", lineStyle: 2 },
        ],
      },
      { id: "sh_ew", label: "EW 63d", type: "line", data: res.sharpe63_ew, color: "#94A3B8", lineWidth: 1, lineStyle: 2, formatValue: (v) => fmt(v, 2) },
      ...pinned.map((p, i) => ({
        id: `pin_sh_${p.id}`,
        label: `Pin${i + 1}`,
        type: "line" as const,
        data: alignPinned(p, p.res.sharpe63_ens),
        color: p.color,
        lineWidth: 1 as const,
        formatValue: (v: number | null | undefined) => fmt(v, 2),
      })),
    ];

    const out: ChartPaneSpec[] = [
      { id: "nav", title: "1. Cumulative NAV", stretch: 2.1, logScale, series: navSeries },
      { id: "dd", title: "2. Underwater Drawdown (%)", stretch: 1.15, series: ddSeries },
      { id: "sh", title: "3. 63d Rolling Sharpe (Net vs Gross)", stretch: 1.3, series: shSeries },
    ];

    if (res.turn_netted?.length) {
      out.push({
        id: "turn",
        title: `4. Daily 1-Way Turnover & Internal Netting (−${fmt(res.netting.netting_savings_pct, 1)}%)`,
        stretch: 1.2,
        series: [
          { id: "t_net_d", label: "Netted Daily", type: "histogram", data: res.turn_netted, color: "rgba(56,189,248,0.30)", formatValue: (v) => fmt(v, 2, "%") },
          ...(res.turn_unnetted_roll21
            ? [{ id: "t_unnet_ma", label: "Unnetted 21d", type: "line" as const, data: res.turn_unnetted_roll21, color: "#F59E0B", lineWidth: 1 as const, lineStyle: 2 as const, formatValue: (v: number | null | undefined) => fmt(v, 2, "%") }]
            : []),
          ...(res.turn_netted_roll21
            ? [{ id: "t_net_ma", label: "Netted 21d", type: "line" as const, data: res.turn_netted_roll21, color: "#38BDF8", lineWidth: 2 as const, formatValue: (v: number | null | undefined) => fmt(v, 2, "%") }]
            : []),
        ],
      });
    }
    return out;
  }, [res, pinned, logScale]);

  const schedOpt: EChartsCoreOption = useMemo(() => {
    if (!res?.schedule.labels.length) return {};
    return {
      backgroundColor: "#0D1017",
      grid: { left: 48, right: 16, top: 40, bottom: 24 },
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
        data: res.schedule.dates,
        axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 9 },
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
        axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 9 },
      },
      series: res.schedule.labels.map((lbl, i) => ({
        name: lbl,
        type: "line",
        stack: "alloc",
        smooth: 0.15,
        showSymbol: false,
        areaStyle: { opacity: 0.72 },
        lineStyle: { width: 1 },
        color: STACK_COLORS[i % STACK_COLORS.length],
        data: res.schedule.series[lbl],
      })),
    };
  }, [res]);

  const hi = res && res.dates.length > 0 ? Math.min(Math.max(0, hoverIdx >= 0 ? hoverIdx : res.dates.length - 1), res.dates.length - 1) : -1;

  const isDynamicAlloc = alloc.method !== "static_ew" && alloc.method !== "static_custom";
  const dVsEw =
    res && res.kpis.net_custom_sharpe !== null && res.ew_kpis.net_custom_sharpe !== null
      ? res.kpis.net_custom_sharpe - res.ew_kpis.net_custom_sharpe
      : null;
  const dVsBest =
    res && res.kpis.net_custom_sharpe !== null && res.best_constituent.net_sharpe !== null
      ? res.kpis.net_custom_sharpe - res.best_constituent.net_sharpe
      : null;

  return (
    <div className="grid grid-cols-12 gap-3 items-start">
      {/* LEFT BUILDER RAIL */}
      <aside className="col-span-12 lg:col-span-4 xl:col-span-3 term-panel p-3 flex flex-col gap-3 font-mono-num text-[11px]">
        <div className="flex items-center justify-between border-b border-[#222938] pb-2">
          <div className="flex items-center gap-1.5" title="qam causal ensemble engine">
            <FlaskConical className="h-4 w-4 text-sky-400" />
            <span className="text-xs font-semibold uppercase text-sky-300">Playground</span>
          </div>
        </div>

        {/* Starter Presets */}
        <div>
          <div className="mb-1 flex items-center gap-1 text-[10px] uppercase text-slate-400">
            <Sparkles className="h-3 w-3 text-amber-400" /> Starter Recipes
          </div>
          <div className="grid grid-cols-2 gap-1.5">
            {(catalog?.presets ?? []).map((p) => (
              <button
                key={p.id}
                onClick={() => applyPreset(p, true)}
                title={p.description}
                className="rounded-[3px] border border-[#242C3D] bg-[#0C0F16] px-2 py-1 text-left text-[10px] text-slate-300 hover:border-sky-400/60 hover:text-sky-200 truncate"
              >
                {p.name}
              </button>
            ))}
          </div>
        </div>

        {/* Recipe Name */}
        <label className="flex flex-col gap-1">
          <span className="text-[10px] uppercase text-slate-400">Recipe Name</span>
          <input
            value={recipeName}
            onChange={(e) => setRecipeName(e.target.value)}
            className="term-input h-7 px-2 text-[11px]"
          />
        </label>

        {/* 1. Strategy Pool Adder */}
        <div className="border-t border-[#222938] pt-2.5 space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-[10px] uppercase font-semibold text-slate-300">
              1. Strategy Pool ({members.length}/12)
            </span>
            <div className="flex gap-1 text-[10px]">
              {(
                [
                  ["sleeves", "Sleeves"],
                  ["rules", "Rules"],
                  ["blend", "Method B"],
                ] as const
              ).map(([id, lbl]) => (
                <button
                  key={id}
                  onClick={() => setAdderTab(id)}
                  className={`px-1.5 py-0.5 rounded-[3px] border ${
                    adderTab === id
                      ? "bg-sky-500/20 border-sky-400/70 text-sky-300"
                      : "bg-[#0C0F16] border-[#242C3D] text-slate-400"
                  }`}
                >
                  {lbl}
                </button>
              ))}
            </div>
          </div>

          {adderTab === "sleeves" && (
            <div className="space-y-1.5">
              <div className="flex items-center gap-1.5">
                <input
                  value={sleeveFilter}
                  onChange={(e) => setSleeveFilter(e.target.value)}
                  placeholder="Filter saved sleeves..."
                  className="term-input h-6 flex-1 px-2 text-[10px]"
                />
                <label className="flex items-center gap-1 text-[10px] text-slate-400 whitespace-nowrap cursor-pointer">
                  <input
                    type="checkbox"
                    checked={crossVersion}
                    onChange={(e) => setCrossVersion(e.target.checked)}
                    className="accent-sky-400"
                  />
                  All sources
                </label>
              </div>
              <div className="max-h-36 overflow-y-auto rounded border border-[#1E2534] bg-[#0A0D13] divide-y divide-[#171D2B]">
                {availableSleeves.map((it) => {
                  const added = members.some(
                    (m) => m.kind === "weight_sleeve" && m.source === it.source && m.sleeve === it.sleeve,
                  );
                  return (
                    <button
                      key={`${it.source}:${it.sleeve}`}
                      disabled={added || members.length >= 12}
                      onClick={() => addWeightSleeve(it.source, it.sleeve)}
                      className="flex w-full items-center justify-between px-2 py-1 text-left text-[10px] hover:bg-[#161C28] disabled:opacity-40"
                    >
                      <span className="truncate text-slate-200">
                        <span className="text-sky-400/80 mr-1">[{it.source}]</span>
                        {it.sleeve}
                      </span>
                      <Plus className="h-3 w-3 text-emerald-400 shrink-0 ml-1" />
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {adderTab === "rules" && (
            <div className="space-y-1.5 rounded border border-[#1E2534] bg-[#0A0D13] p-2">
              <div className="grid grid-cols-2 gap-1.5">
                <select
                  value={ruleSource}
                  onChange={(e) => {
                    const ns = e.target.value;
                    setRuleSource(ns);
                    const s = catalog?.sources.find((x) => x.id === ns);
                    if (s?.roles[0]) setRuleRole(s.roles[0]);
                  }}
                  className="term-input h-6 px-1.5 text-[10px]"
                >
                  {(catalog?.sources ?? []).map((s) => (
                    <option key={s.id} value={s.id}>{s.id}</option>
                  ))}
                </select>
                <select
                  value={ruleRole}
                  onChange={(e) => setRuleRole(e.target.value)}
                  className="term-input h-6 px-1.5 text-[10px]"
                >
                  {ruleRoles.map((r) => (
                    <option key={r} value={r}>{r}</option>
                  ))}
                </select>
              </div>
              <div className="grid grid-cols-3 gap-1.5">
                <select
                  value={ruleKind}
                  onChange={(e) => setRuleKind(e.target.value as PlaygroundRule)}
                  className="term-input col-span-2 h-6 px-1.5 text-[10px]"
                >
                  {(catalog?.rules ?? ["rank_RAW", "top10_RAW", "top10_Buf10_20", "top10_HOLD5"]).map((r) => (
                    <option key={r} value={r}>{r}</option>
                  ))}
                </select>
                <input
                  type="number"
                  min={1}
                  max={20}
                  value={ruleHold}
                  disabled={ruleKind !== "top10_HOLD5"}
                  onChange={(e) => setRuleHold(Math.max(1, Math.min(20, Number(e.target.value) || 5)))}
                  title="Overlapping Hold Days"
                  className="term-input h-6 px-1.5 text-[10px] disabled:opacity-40"
                />
              </div>
              <div className="flex items-center justify-between text-[10px] text-slate-400">
                <span>Quantile q={Math.round(ruleTopQ * 100)}%</span>
                <input
                  type="range"
                  min={0.05}
                  max={0.25}
                  step={0.05}
                  value={ruleTopQ}
                  onChange={(e) => setRuleTopQ(Number(e.target.value))}
                  className="w-24 accent-emerald-400"
                />
              </div>
              <button
                disabled={members.length >= 12}
                onClick={addRuleSleeve}
                className="w-full h-6 rounded-[3px] border border-emerald-500/50 bg-emerald-500/15 text-[10px] text-emerald-300 hover:bg-emerald-500/25"
              >
                + Add Rule Sleeve to Pool
              </button>
            </div>
          )}

          {adderTab === "blend" && (
            <div className="space-y-1.5 rounded border border-[#1E2534] bg-[#0A0D13] p-2">
              <div className="flex items-center justify-between gap-1.5">
                <span className="text-[10px] text-slate-400">Norm:</span>
                {(["rank", "zscore"] as const).map((nm) => (
                  <button
                    key={nm}
                    onClick={() => setBlendNorm(nm)}
                    className={`flex-1 h-5 rounded-[3px] border text-[10px] ${
                      blendNorm === nm
                        ? "bg-violet-500/20 border-violet-400/70 text-violet-300"
                        : "bg-[#0C0F16] border-[#242C3D] text-slate-400"
                    }`}
                  >
                    {nm}
                  </button>
                ))}
              </div>
              <div className="max-h-28 overflow-y-auto space-y-1">
                {Object.entries(blendWeights).map(([k, w]) => {
                  const [srcId, role] = k.split("::");
                  return (
                    <div key={k} className="flex items-center justify-between gap-2 text-[10px]">
                      <span className="truncate text-slate-300">
                        <span className="text-slate-500">{srcId}:</span>
                        {role}
                      </span>
                      <div className="flex items-center gap-1">
                        <input
                          type="range"
                          min={0}
                          max={3}
                          step={0.5}
                          value={w}
                          onChange={(e) => setBlendWeights((prev) => ({ ...prev, [k]: Number(e.target.value) }))}
                          className="w-16 accent-violet-400"
                        />
                        <span className="w-6 text-right text-violet-300">{w.toFixed(1)}</span>
                      </div>
                    </div>
                  );
                })}
              </div>
              <div className="grid grid-cols-3 gap-1.5">
                <select
                  value={blendRule}
                  onChange={(e) => setBlendRule(e.target.value as PlaygroundRule)}
                  className="term-input col-span-2 h-6 px-1.5 text-[10px]"
                >
                  {(catalog?.rules ?? ["rank_RAW", "top10_RAW", "top10_Buf10_20", "top10_HOLD5"]).map((r) => (
                    <option key={r} value={r}>{r}</option>
                  ))}
                </select>
                <input
                  type="number"
                  min={1}
                  max={20}
                  value={blendHold}
                  disabled={blendRule !== "top10_HOLD5"}
                  onChange={(e) => setBlendHold(Math.max(1, Math.min(20, Number(e.target.value) || 5)))}
                  className="term-input h-6 px-1.5 text-[10px] disabled:opacity-40"
                />
              </div>
              <button
                disabled={members.length >= 12}
                onClick={addScoreBlend}
                className="w-full h-6 rounded-[3px] border border-violet-500/50 bg-violet-500/15 text-[10px] text-violet-300 hover:bg-violet-500/25"
              >
                + Add Method B Blend to Pool
              </button>
            </div>
          )}

          {/* Active Pool Chips */}
          <div className="space-y-1 max-h-40 overflow-y-auto">
            {members.map((m, idx) => {
              const badgeColor =
                m.kind === "weight_sleeve"
                  ? "text-sky-300 bg-sky-500/15"
                  : m.kind === "rule_sleeve"
                    ? "text-emerald-300 bg-emerald-500/15"
                    : "text-violet-300 bg-violet-500/15";
              const tag = m.kind === "weight_sleeve" ? "SLV" : m.kind === "rule_sleeve" ? "RULE" : "BLND";
              return (
                <div
                  key={m.id}
                  className="flex flex-col gap-1 rounded border border-[#1E2534] bg-[#0C1018] px-2 py-1"
                >
                  <div className="flex items-center justify-between gap-1">
                    <div className="flex items-center gap-1.5 min-w-0">
                      <span className={`px-1 py-0.2 rounded text-[9px] font-semibold ${badgeColor}`}>{tag}</span>
                      <span className="truncate text-[10px] text-slate-200" title={m.label ?? m.sleeve ?? m.id}>
                        {m.label ?? m.sleeve ?? m.id}
                      </span>
                    </div>
                    <X
                      className="h-3 w-3 text-slate-500 hover:text-rose-400 cursor-pointer shrink-0"
                      onClick={() => setMembers((prev) => prev.filter((_, i) => i !== idx))}
                    />
                  </div>
                  {alloc.method === "static_custom" && (
                    <div className="flex items-center gap-2 text-[10px]">
                      <span className="text-slate-500">w:</span>
                      <input
                        type="range"
                        min={0}
                        max={10}
                        step={0.5}
                        value={m.static_weight ?? 1}
                        onChange={(e) => {
                          const v = Number(e.target.value);
                          setMembers((prev) => prev.map((it, i) => (i === idx ? { ...it, static_weight: v } : it)));
                        }}
                        className="flex-1 accent-sky-400"
                      />
                      <span className="w-7 text-right text-sky-300">{(m.static_weight ?? 1).toFixed(1)}</span>
                    </div>
                  )}
                </div>
              );
            })}
            {members.length === 0 && (
              <div className="text-center py-2 text-[10px] text-slate-500">
                Pool empty — pick sleeves, rules, or a preset above.
              </div>
            )}
          </div>
        </div>

        {/* 2. Allocation Method (collapsible accordion) */}
        <div className="border-t border-[#222938] pt-2">
          <button
            onClick={() => setOpenAlloc((v) => !v)}
            className="flex w-full items-center justify-between text-[10px] uppercase font-semibold text-slate-300 hover:text-sky-300"
          >
            <span className="inline-flex items-center gap-1">
              {openAlloc ? <ChevronDown className="h-3 w-3" /> : <ChevronRight className="h-3 w-3" />}
              2. Allocator
            </span>
            <span className="font-normal text-sky-300/90 normal-case">
              {alloc.method}
              {isDynamicAlloc ? ` · ${alloc.rebal_freq}d` : ""}
            </span>
          </button>
          {openAlloc && (
            <div className="mt-2 space-y-2">
              <div className="grid grid-cols-2 gap-1">
                {(catalog?.allocators ?? []).map((al) => (
                  <button
                    key={al.id}
                    onClick={() => setAlloc((prev) => ({ ...prev, method: al.id as AllocMethod }))}
                    className={`h-6 px-1.5 rounded-[3px] border text-[10px] truncate ${
                      alloc.method === al.id
                        ? "bg-sky-500/20 border-sky-400/70 text-sky-300 font-semibold"
                        : "bg-[#0C0F16] border-[#242C3D] text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {al.label}
                  </button>
                ))}
              </div>

          {isDynamicAlloc && (
            <div className="grid grid-cols-2 gap-1.5 rounded border border-[#1E2534] bg-[#0A0D13] p-2 text-[10px]">
              <label className="flex flex-col gap-0.5 text-slate-400">
                <span>Covariance</span>
                <select
                  value={alloc.cov_estimator}
                  onChange={(e) => setAlloc((p) => ({ ...p, cov_estimator: e.target.value as "ledoit_wolf" | "corr_shrink" }))}
                  className="term-input h-6 px-1 text-[10px]"
                >
                  <option value="ledoit_wolf">Ledoit-Wolf</option>
                  <option value="corr_shrink">CorrShrink 0.3</option>
                </select>
              </label>
              <label className="flex flex-col gap-0.5 text-slate-400">
                <span>Window</span>
                <select
                  value={alloc.window_mode === "expanding" ? "expanding" : String(alloc.roll_window)}
                  onChange={(e) =>
                    setAlloc((p) =>
                      e.target.value === "expanding"
                        ? { ...p, window_mode: "expanding" }
                        : { ...p, window_mode: "rolling", roll_window: Number(e.target.value) },
                    )
                  }
                  className="term-input h-6 px-1 text-[10px]"
                >
                  <option value="expanding">Expanding</option>
                  <option value="63">Rolling 63d</option>
                  <option value="126">Rolling 126d</option>
                  <option value="252">Rolling 252d</option>
                </select>
              </label>
              <label className="flex flex-col gap-0.5 text-slate-400">
                <span>Rebal Freq</span>
                <select
                  value={alloc.rebal_freq}
                  onChange={(e) => setAlloc((p) => ({ ...p, rebal_freq: Number(e.target.value) }))}
                  className="term-input h-6 px-1 text-[10px]"
                >
                  <option value={5}>5d (Weekly)</option>
                  <option value={21}>21d (Monthly)</option>
                  <option value={63}>63d (Quarterly)</option>
                </select>
              </label>
              <label className="flex flex-col gap-0.5 text-slate-400">
                <span>Max Cap ({Math.round((alloc.w_max ?? 0.5) * 100)}%)</span>
                <input
                  type="range"
                  min={0.25}
                  max={1.0}
                  step={0.05}
                  value={alloc.w_max ?? 0.5}
                  onChange={(e) => setAlloc((p) => ({ ...p, w_max: Number(e.target.value) }))}
                  className="accent-sky-400 mt-1"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-slate-400">
                <span>EMA α ({(alloc.ema_alpha ?? 0.5).toFixed(2)})</span>
                <input
                  type="range"
                  min={0.15}
                  max={1.0}
                  step={0.05}
                  value={alloc.ema_alpha ?? 0.5}
                  onChange={(e) => setAlloc((p) => ({ ...p, ema_alpha: Number(e.target.value) }))}
                  className="accent-sky-400 mt-1"
                />
              </label>
              <label className="flex flex-col gap-0.5 text-slate-400">
                <span>Hyst τ ({(alloc.hyst_tau ?? 0).toFixed(3)})</span>
                <input
                  type="range"
                  min={0}
                  max={0.1}
                  step={0.005}
                  value={alloc.hyst_tau ?? 0}
                  onChange={(e) => setAlloc((p) => ({ ...p, hyst_tau: Number(e.target.value) }))}
                  className="accent-sky-400 mt-1"
                />
              </label>
            </div>
          )}
            </div>
          )}
        </div>

        {/* 3. Overlays & Backtest Costs (collapsible accordion) */}
        <div className="border-t border-[#222938] pt-2 text-[10px]">
          <button
            onClick={() => setOpenOverlay((v) => !v)}
            className="flex w-full items-center justify-between text-[10px] uppercase font-semibold text-slate-300 hover:text-sky-300"
          >
            <span className="inline-flex items-center gap-1">
              {openOverlay ? <ChevronDown className="h-3 w-3" /> : <ChevronRight className="h-3 w-3" />}
              3. Overlays & Costs
            </span>
            <span className="font-normal text-sky-300/90 normal-case">
              {costBps.toFixed(1)}bp{overlay.exec_mode !== "none" ? ` · ${overlay.exec_mode}` : ""}{oosOnly ? " · OOS" : ""}
            </span>
          </button>
          {openOverlay && (
            <div className="mt-2 space-y-2">
              <label className="flex flex-col gap-0.5 text-slate-400">
                <span>Execution Smoother</span>
                <select
                  value={overlay.exec_mode}
              onChange={(e) =>
                setOverlay((p) => ({ ...p, exec_mode: e.target.value as OverlaySpec["exec_mode"] }))
              }
              className="term-input h-6 px-1.5 text-[10px]"
            >
              <option value="none">None (Pure Netted Book)</option>
              <option value="l1_band">L1 No-Trade Band</option>
              <option value="partial_rebal">Partial Rebalance (GP γ)</option>
              <option value="turnover_throttle">Daily Turnover Throttle</option>
            </select>
          </label>

          {overlay.exec_mode === "l1_band" && (
            <div className="flex justify-between items-center text-slate-300">
              <span>Band: {(overlay.band_bps ?? 10).toFixed(0)} bps</span>
              <input
                type="range"
                min={2}
                max={40}
                step={1}
                value={overlay.band_bps ?? 10}
                onChange={(e) => setOverlay((p) => ({ ...p, band_bps: Number(e.target.value) }))}
                className="w-28 accent-sky-400"
              />
            </div>
          )}
          {overlay.exec_mode === "partial_rebal" && (
            <div className="flex justify-between items-center text-slate-300">
              <span>Gamma γ: {(overlay.partial_gamma ?? 0.35).toFixed(2)}</span>
              <input
                type="range"
                min={0.1}
                max={0.9}
                step={0.05}
                value={overlay.partial_gamma ?? 0.35}
                onChange={(e) => setOverlay((p) => ({ ...p, partial_gamma: Number(e.target.value) }))}
                className="w-28 accent-sky-400"
              />
            </div>
          )}
          {overlay.exec_mode === "turnover_throttle" && (
            <div className="flex justify-between items-center text-slate-300">
              <span>Max 1-Way: {(overlay.max_daily_1way_pct ?? 15).toFixed(0)}%/d</span>
              <input
                type="range"
                min={3}
                max={35}
                step={1}
                value={overlay.max_daily_1way_pct ?? 15}
                onChange={(e) => setOverlay((p) => ({ ...p, max_daily_1way_pct: Number(e.target.value) }))}
                className="w-28 accent-sky-400"
              />
            </div>
          )}

          <div className="grid grid-cols-2 gap-1.5">
            <label className="flex items-center gap-1.5 text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={overlay.vol_target_enabled ?? false}
                onChange={(e) => setOverlay((p) => ({ ...p, vol_target_enabled: e.target.checked }))}
                className="accent-sky-400"
              />
              <span>VolTgt ({overlay.target_vol_pct ?? 9}%)</span>
            </label>
            <label className="flex items-center gap-1.5 text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={overlay.dd_brake_enabled ?? false}
                onChange={(e) => setOverlay((p) => ({ ...p, dd_brake_enabled: e.target.checked }))}
                className="accent-sky-400"
              />
              <span>DD Brake ({overlay.dd_start_pct ?? 3.5}%)</span>
            </label>
          </div>

          <div className="flex justify-between items-center text-slate-300">
            <span>Linear Cost: <b className="text-sky-300">{costBps.toFixed(1)} bps</b></span>
            <input
              type="range"
              min={0}
              max={15}
              step={0.5}
              value={costBps}
              onChange={(e) => setCostBps(Number(e.target.value))}
              className="w-28 accent-sky-400"
            />
          </div>

          <div className="flex items-center justify-between text-slate-400">
            <label className="flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={oosOnly}
                onChange={(e) => setOosOnly(e.target.checked)}
                className="accent-sky-400"
              />
              <span>OOS Only (skip warmup)</span>
            </label>
            <label className="flex items-center gap-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={useImpact}
                onChange={(e) => setUseImpact(e.target.checked)}
                className="accent-sky-400"
              />
              <span>√ADV Impact</span>
            </label>
          </div>
            </div>
          )}
        </div>

        {/* Action Buttons */}
        <div className="flex flex-col gap-1.5 pt-1">
          <button
            disabled={loading || members.length === 0}
            onClick={() => executeRun(buildPayload())}
            className="inline-flex h-8 items-center justify-center gap-1.5 rounded bg-sky-500/25 border border-sky-400/70 text-sky-200 font-semibold hover:bg-sky-500/35 disabled:opacity-50"
          >
            <Play className="h-3.5 w-3.5" />
            {loading ? "Run ⟳" : "Run"}
          </button>
          <div className="grid grid-cols-2 gap-1.5">
            <button
              disabled={!res}
              onClick={pinCurrent}
              className="inline-flex h-7 items-center justify-center gap-1 rounded-[3px] border border-violet-500/50 bg-violet-500/15 text-[10px] text-violet-200 hover:bg-violet-500/25 disabled:opacity-40"
            >
              <Pin className="h-3 w-3" /> Pin ({pinned.length}/4)
            </button>
            <button
              onClick={copyRecipeJson}
              className="inline-flex h-7 items-center justify-center gap-1 rounded-[3px] border border-[#242C3D] bg-[#0C0F16] text-[10px] text-slate-300 hover:border-sky-400/50"
            >
              {copied ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
              {copied ? "Copied JSON" : "Copy Recipe"}
            </button>
          </div>
        </div>
      </aside>

      {/* RIGHT DIAGNOSTIC BOARD */}
      <section className="col-span-12 lg:col-span-8 xl:col-span-9 flex flex-col gap-3 min-w-0">
        {err && <div className="term-panel p-3 font-mono-num text-xs text-rose-400">{err}</div>}

        {/* Pinned Compare Rack */}
        {pinned.length > 0 && (
          <div className="term-panel px-2.5 py-1.5 flex flex-wrap items-center gap-1.5 font-mono-num text-[10px]">
            <span className="uppercase text-slate-400 font-semibold mr-1">Pins ({pinned.length}/4):</span>
            {pinned.map((p, idx) => (
              <div
                key={p.id}
                title={`${p.label} · DD ${fmt(p.res.kpis.mdd_pct, 1, "%")} · Net −${fmt(p.res.netting.netting_savings_pct, 0, "%")}`}
                className="flex items-center gap-1.5 rounded border border-[#252E42] bg-[#0C1018] px-2 py-0.5"
              >
                <span className="h-2 w-2 rounded-full shrink-0" style={{ backgroundColor: p.color }} />
                <span className="text-slate-200 font-semibold">Pin{idx + 1}</span>
                <span className="text-sky-300">{fmt(p.res.kpis.net_custom_sharpe, 2)}</span>
                <X
                  className="h-3 w-3 text-slate-500 hover:text-white cursor-pointer"
                  onClick={() => setPinned((prev) => prev.filter((x) => x.id !== p.id))}
                />
              </div>
            ))}
          </div>
        )}

        {/* Compact 5-Card KPI Strip */}
        {res && (
          <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 font-mono-num">
            <div
              className="term-panel p-2"
              title={`vs Best Single (${res.best_constituent.label}): ${dVsBest !== null ? `${dVsBest >= 0 ? "+" : ""}${dVsBest.toFixed(2)}` : "—"}`}
            >
              <div className="text-[9px] uppercase text-slate-500">Net@{res.cost_bps}bp Sh</div>
              <div className="text-base font-bold text-sky-300 mt-0.5">{fmt(res.kpis.net_custom_sharpe, 2)}</div>
              <div className={`text-[9px] mt-0.5 ${dVsEw !== null && dVsEw >= 0 ? "text-emerald-400" : "text-rose-400"}`}>
                vsEW {dVsEw !== null ? `${dVsEw >= 0 ? "+" : ""}${dVsEw.toFixed(2)}` : "—"}
              </div>
            </div>
            <div className="term-panel p-2" title={`Breakeven: ${fmt(res.kpis.breakeven_bps, 1, " bps")}`}>
              <div className="text-[9px] uppercase text-slate-500">All-In Sh</div>
              <div className="text-base font-bold text-emerald-400 mt-0.5">{fmt(res.kpis.allin_sharpe, 2)}</div>
              <div className="text-[9px] text-slate-500 mt-0.5">Gross {fmt(res.kpis.gross_sharpe, 2)}</div>
            </div>
            <div className="term-panel p-2" title={`Div Ratio: ${fmt(res.kpis.diversification_ratio, 2, "x")} · Eff N: ${fmt(res.kpis.eff_n, 0)}`}>
              <div className="text-[9px] uppercase text-slate-500">Net CAGR</div>
              <div className="text-base font-bold text-slate-100 mt-0.5">{fmt(res.kpis.cagr_pct, 2, "%")}</div>
              <div className="text-[9px] text-slate-500 mt-0.5">Vol {fmt(res.kpis.ann_vol_pct, 1, "%")}</div>
            </div>
            <div className="term-panel p-2">
              <div className="text-[9px] uppercase text-slate-500">Max DD</div>
              <div className="text-base font-bold text-rose-400 mt-0.5">−{fmt(res.kpis.mdd_pct, 2, "%")}</div>
              <div className="text-[9px] text-slate-500 mt-0.5">EW −{fmt(res.ew_kpis.mdd_pct, 2, "%")}</div>
            </div>
            <div className="term-panel p-2" title={`Annualized cost saved: +${fmt(res.netting.bps_saved_ann, 0, " bp/yr")}`}>
              <div className="text-[9px] uppercase text-slate-500">Netted 1W</div>
              <div className="text-base font-bold text-slate-100 mt-0.5">{fmt(res.netting.netted_1way_pct, 2, "%")}</div>
              <div className="text-[9px] text-emerald-400 mt-0.5">
                −{fmt(res.netting.netting_savings_pct, 1, "%")} (+{fmt(res.netting.bps_saved_ann, 0, "bp")})
              </div>
            </div>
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

        {/* Single Multi-Pane Vertically Synchronized Performance Stack (NAV + DD + 63d Sharpe + Netting Turnover) */}
        <div className="term-panel relative overflow-hidden">
          {loading && (
            <div className="absolute inset-0 z-20 flex items-center justify-center bg-[#090B10]/75 font-mono-num text-sm text-sky-300">
              ⟳
            </div>
          )}
          {res && perfPanes.length > 0 && (
            <SyncedMultiPaneChart dates={res.dates} panes={perfPanes} height={700} onHoverIndex={setHoverIdx} />
          )}
        </div>

        {/* Tabbed Secondary Drawer: Alloc Schedule | Constituents */}
        <div className="term-panel overflow-hidden">
          <div className="flex items-center justify-between border-b border-[#222938] bg-[#121722] px-2.5 py-1.5 font-mono-num text-[11px]">
            <div className="flex items-center gap-1">
              <button
                onClick={() => setBottomTab("schedule")}
                className={`h-6 px-2.5 rounded-[3px] border text-[10px] uppercase ${
                  bottomTab === "schedule"
                    ? "bg-sky-500/20 border-sky-400/70 text-sky-300 font-semibold"
                    : "bg-[#0C0F16] border-[#242C3D] text-slate-400 hover:text-slate-200"
                }`}
              >
                Alloc Schedule
              </button>
              <button
                onClick={() => setBottomTab("constituents")}
                className={`h-6 px-2.5 rounded-[3px] border text-[10px] uppercase ${
                  bottomTab === "constituents"
                    ? "bg-sky-500/20 border-sky-400/70 text-sky-300 font-semibold"
                    : "bg-[#0C0F16] border-[#242C3D] text-slate-400 hover:text-slate-200"
                }`}
              >
                Constituents ({res?.constituents.length ?? 0})
              </button>
            </div>
            <span className="text-[10px] text-slate-400">
              {res?.allocator ?? "—"}
              {res && (
                <span className="text-emerald-400 ml-2">
                  Div {fmt(res.kpis.diversification_ratio, 2, "x")} · EffN {fmt(res.kpis.eff_n, 0)}
                </span>
              )}
            </span>
          </div>

          {bottomTab === "schedule" ? (
            <div className="p-2">
              <EChartBox option={schedOpt} height={215} />
            </div>
          ) : (
            res && (
              <div className="overflow-x-auto">
                <table className="w-full border-collapse font-mono-num text-[11px]">
                  <thead className="bg-[#10141E] text-[10px] uppercase text-slate-400 border-b border-[#222938]">
                    <tr>
                      <th className="px-2.5 py-1.5 text-left">Constituent</th>
                      <th className="px-2 py-1.5 text-left">Kind</th>
                      <th className="px-2 py-1.5 text-left">Source</th>
                      <th className="px-2 py-1.5 text-right">Alloc%</th>
                      <th className="px-2 py-1.5 text-right">Net Sh</th>
                      <th className="px-2 py-1.5 text-right">All-In</th>
                      <th className="px-2 py-1.5 text-right">MaxDD</th>
                      <th className="px-2 py-1.5 text-right">1-Way</th>
                      <th className="px-2 py-1.5 text-right">Corr</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1A202E]">
                    {res.constituents.map((c) => (
                      <tr key={c.id} className="hover:bg-[#161C28]">
                        <td className="px-2.5 py-1 font-medium text-slate-100 whitespace-nowrap">{c.label}</td>
                        <td className="px-2 py-1 text-slate-400">{c.kind}</td>
                        <td className="px-2 py-1 text-sky-400/90">{c.source}</td>
                        <td className="px-2 py-1 text-right font-semibold text-sky-300">{fmt(c.mean_alloc_pct, 1, "%")}</td>
                        <td className="px-2 py-1 text-right">{fmt(c.net_sharpe, 2)}</td>
                        <td className="px-2 py-1 text-right text-emerald-400">{fmt(c.allin_sharpe, 2)}</td>
                        <td className="px-2 py-1 text-right text-rose-400">−{fmt(c.mdd_pct, 2, "%")}</td>
                        <td className="px-2 py-1 text-right">{fmt(c.daily_1way_pct, 2, "%")}</td>
                        <td className="px-2 py-1 text-right text-violet-300">{fmt(c.corr_to_ens, 2)}</td>
                      </tr>
                    ))}
                    <tr className="bg-sky-500/10 font-semibold border-t border-sky-500/30">
                      <td className="px-2.5 py-1.5 text-sky-300">{res.name} (Netted)</td>
                      <td className="px-2 py-1.5 text-sky-300">{res.allocator}</td>
                      <td className="px-2 py-1.5 text-slate-400">netted</td>
                      <td className="px-2 py-1.5 text-right text-sky-300">100.0%</td>
                      <td className="px-2 py-1.5 text-right text-sky-300">{fmt(res.kpis.net_custom_sharpe, 2)}</td>
                      <td className="px-2 py-1.5 text-right text-emerald-400">{fmt(res.kpis.allin_sharpe, 2)}</td>
                      <td className="px-2 py-1.5 text-right text-rose-400">−{fmt(res.kpis.mdd_pct, 2, "%")}</td>
                      <td className="px-2 py-1.5 text-right text-emerald-300">{fmt(res.netting.netted_1way_pct, 2, "%")}</td>
                      <td className="px-2 py-1.5 text-right text-slate-400">1.00</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            )
          )}
        </div>
      </section>
    </div>
  );
}
