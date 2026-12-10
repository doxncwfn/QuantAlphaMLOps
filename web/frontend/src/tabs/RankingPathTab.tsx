import { useEffect, useMemo, useState } from "react";
import type { ECharts, EChartsCoreOption } from "echarts";
import { Box, Plus, Search, X } from "lucide-react";
import { EChartBox } from "../components/EChartBox";
import { api, fmt } from "../lib/api";
import type { RankPathResponse, StockSearchItem } from "../lib/types";

interface RankingPathTabProps {
  source: string;
  role: string;
  sleeve: string;
  pinnedIds: number[];
  onPinnedChange: (ids: number[]) => void;
  onInspectDate3D: (date: string) => void;
}

const LONG_PALETTE = ["#10B981", "#34D399", "#38BDF8", "#22D3EE", "#2DD4BF", "#60A5FA", "#A78BFA", "#818CF8"];
const SHORT_PALETTE = ["#EF4444", "#FB7185", "#F97316", "#F59E0B", "#E879F9", "#F43F5E", "#FB923C", "#EC4899"];

const MACRO_JUMPS = [
  { label: "Latest", end: "" },
  { label: "RateShock '22", end: "2022-07-15" },
  { label: "COVID '20", end: "2020-04-30" },
  { label: "Volmag '18", end: "2019-01-15" },
  { label: "Euro '11", end: "2011-11-30" },
];

export function RankingPathTab({
  source,
  role,
  sleeve,
  pinnedIds,
  onPinnedChange,
  onInspectDate3D,
}: RankingPathTabProps) {
  const [mode, setMode] = useState<"top_bot" | "movers" | "custom">("top_bot");
  const [viewSeries, setViewSeries] = useState<"pred" | "real" | "both">("both");
  const [scale, setScale] = useState<"rank" | "pct">("rank");
  const [winDays, setWinDays] = useState<number>(63);
  const [startDate, setStartDate] = useState<string>("");
  const [endDate, setEndDate] = useState<string>("");
  const [topK, setTopK] = useState<number>(5);
  const [botK, setBotK] = useState<number>(5);
  const [focusedSid, setFocusedSid] = useState<number | null>(null);
  const [hoveredSid, setHoveredSid] = useState<number | null>(null);
  const [hiddenIds, setHiddenIds] = useState<number[]>([]);
  const [hoveredDate, setHoveredDate] = useState<string | null>(null);
  const [chartHeight, setChartHeight] = useState<number>(600);
  const [splitPct, setSplitPct] = useState<number>(54);

  const [data, setData] = useState<RankPathResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  // Quick stock pin search
  const [pinQ, setPinQ] = useState("");
  const [pinHits, setPinHits] = useState<StockSearchItem[]>([]);
  const [pinOpen, setPinOpen] = useState(false);

  useEffect(() => {
    if (!pinOpen) return;
    const ac = new AbortController();
    const t = setTimeout(() => {
      api
        .searchStocks(pinQ, 10, ac.signal)
        .then((r) => setPinHits(r.items))
        .catch(() => {});
    }, 100);
    return () => {
      clearTimeout(t);
      ac.abort();
    };
  }, [pinQ, pinOpen]);

  useEffect(() => {
    const ac = new AbortController();
    setLoading(true);
    setErr(null);
    api
      .rankPaths(
        {
          source,
          role,
          sleeve,
          start: startDate || undefined,
          end: endDate || undefined,
          days: startDate ? undefined : winDays,
          mode: mode === "custom" && pinnedIds.length === 0 ? "top_bot" : mode,
          top_k: topK,
          bot_k: botK,
          ids: pinnedIds.length > 0 ? pinnedIds.join(",") : undefined,
        },
        ac.signal,
      )
      .then((res) => {
        setData(res);
        setHoveredDate(res.anchor_date);
      })
      .catch((e) => {
        if (e.name !== "AbortError") setErr(String(e));
      })
      .finally(() => setLoading(false));
    return () => ac.abort();
  }, [source, role, sleeve, startDate, endDate, mode, topK, botK, pinnedIds, winDays]);

  const visibleSeries = useMemo(
    () => (data ? data.series.filter((s) => !hiddenIds.includes(s.security_id)) : []),
    [data, hiddenIds],
  );

  const activeSid = focusedSid ?? hoveredSid;

  const option: EChartsCoreOption = useMemo(() => {
    if (!data || data.dates.length === 0) return {};
    const eSeries: Array<Record<string, unknown>> = [];
    let longIdx = 0;
    let shortIdx = 0;

    visibleSeries.forEach((s) => {
      const color =
        s.leg === "long"
          ? LONG_PALETTE[longIdx++ % LONG_PALETTE.length]
          : SHORT_PALETTE[shortIdx++ % SHORT_PALETTE.length];
      const isFocused = activeSid === null || activeSid === s.security_id;
      const isActiveExact = activeSid === s.security_id;
      const baseOpacity = isFocused ? 0.95 : 0.1;
      const lineW = isActiveExact ? 2.8 : 1.7;

      const predArr = scale === "rank" ? s.pred_rank : s.pred_pct;
      const realArr = scale === "rank" ? s.real_rank : s.real_pct;

      if (viewSeries === "pred" || viewSeries === "both") {
        eSeries.push({
          name: `${s.ticker} (Pred)`,
          type: "line",
          xAxisIndex: 0,
          yAxisIndex: 0,
          data: predArr,
          smooth: 0.2,
          showSymbol: false,
          symbolSize: 5,
          lineStyle: { color, width: lineW, opacity: baseOpacity },
          itemStyle: { color },
          z: isActiveExact ? 6 : isFocused ? 3 : 1,
        });
      }
      if (viewSeries === "real" || (viewSeries === "both" && (isActiveExact || visibleSeries.length <= 8))) {
        eSeries.push({
          name: `${s.ticker} (Real)`,
          type: "line",
          xAxisIndex: 0,
          yAxisIndex: 0,
          data: realArr,
          smooth: 0.15,
          showSymbol: false,
          symbolSize: 4,
          lineStyle: {
            color,
            width: viewSeries === "real" ? lineW : isActiveExact ? 1.8 : 1.2,
            type: "dashed",
            opacity: viewSeries === "real" ? baseOpacity : isActiveExact ? 0.8 : isFocused ? 0.35 : 0.06,
          },
          itemStyle: { color },
          z: isActiveExact ? 5 : 2,
        });
      }
      // Bottom synced grid: Rank Error (Pred - Real)
      const errArr = s.pred_rank.map((pr, i) =>
        pr !== null && s.real_rank[i] !== null ? Math.round((pr - s.real_rank[i]!) * 10) / 10 : null,
      );
      eSeries.push({
        name: `${s.ticker} (Err)`,
        type: "line",
        xAxisIndex: 1,
        yAxisIndex: 1,
        data: errArr,
        smooth: 0.15,
        showSymbol: false,
        lineStyle: {
          color,
          width: isActiveExact ? 2.5 : 1.2,
          opacity: isFocused ? 0.92 : 0.1,
        },
        itemStyle: { color },
        z: isActiveExact ? 6 : isFocused ? 3 : 1,
      });
    });

    const maxRank = Math.max(...data.n_universe, 100);
    const botTop = splitPct + 11;
    const botHeight = Math.max(14, 88 - botTop);

    return {
      backgroundColor: "#0D1017",
      animationDuration: 140,
      axisPointer: {
        link: [{ xAxisIndex: "all" }],
        lineStyle: { color: "#38BDF8", type: "dashed" },
      },
      grid: [
        { left: 64, right: 24, top: 24, height: `${splitPct}%` },
        { left: 64, right: 24, top: `${botTop}%`, height: `${botHeight}%` },
      ],
      tooltip: {
        trigger: "axis",
        backgroundColor: "#0F1420",
        borderColor: "#2C374F",
        padding: [6, 8],
        textStyle: { color: "#E6EDF7", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
        axisPointer: { type: "line", lineStyle: { color: "#38BDF8", type: "dashed" } },
        formatter: (params: unknown) => {
          const arr = Array.isArray(params) ? params : [];
          if (!arr.length) return "";
          const di = (arr[0] as { dataIndex: number }).dataIndex;
          const dStr = data.dates[di];
          setHoveredDate(dStr);
          const nU = data.n_universe[di] ?? "";
          const shown = visibleSeries
            .filter((s) => focusedSid === null || s.security_id === focusedSid)
            .slice(0, 12);
          const rows = shown
            .map((s) => {
              const pr = s.pred_rank[di];
              const rr = s.real_rank[di];
              const err = pr !== null && rr !== null ? Math.round(pr - rr) : null;
              const sc = s.score[di];
              const r1 = s.ret1d_pct[di];
              const wt = s.weight_pct[di];
              const hit =
                r1 !== null && pr !== null && nU
                  ? (pr <= nU / 2 && r1 > 0) || (pr > nU / 2 && r1 < 0)
                  : null;
              const dot = s.leg === "long" ? "#10B981" : "#EF4444";
              const hl = activeSid === s.security_id ? "background:rgba(56,189,248,0.16);" : "";
              return `<tr style="${hl}">
                <td style="padding:1px 6px 1px 2px;white-space:nowrap"><span style="color:${dot}">●</span> <b>${s.ticker}</b></td>
                <td style="padding:1px 6px;text-align:right;font-weight:600">#${pr ?? "—"}</td>
                <td style="padding:1px 6px;text-align:right;color:#CBD5E1">#${rr ?? "—"}</td>
                <td style="padding:1px 6px;text-align:right;color:${err !== null && Math.abs(err) > 200 ? "#F59E0B" : "#94A3B8"}">${err !== null ? (err > 0 ? `+${err}` : err) : "—"}</td>
                <td style="padding:1px 6px;text-align:right;color:#A78BFA">${fmt(sc, 2)}</td>
                <td style="padding:1px 6px;text-align:right;color:${(r1 ?? 0) >= 0 ? "#10B981" : "#EF4444"}">${fmt(r1, 2, "%")}</td>
                <td style="padding:1px 6px;text-align:right;color:#94A3B8">${wt !== null ? fmt(wt, 2, "%") : "—"}</td>
                <td style="padding:1px 2px;text-align:center">${hit === null ? "" : hit ? '<span style="color:#10B981">✓</span>' : '<span style="color:#EF4444">✗</span>'}</td>
              </tr>`;
            })
            .join("");
          return `<div>
            <div style="display:flex;justify-content:space-between;gap:12px;border-bottom:1px solid #242E42;padding-bottom:3px;margin-bottom:3px">
              <b style="color:#38BDF8">${dStr}</b>
              <span style="color:#8492A6">N=${nU} · click → 3D</span>
            </div>
            <table style="border-collapse:collapse;font-variant-numeric:tabular-nums">
              <thead>
                <tr style="color:#64748B;font-size:9px;border-bottom:1px solid #1C2333">
                  <th style="text-align:left;padding:0 6px 2px 2px">STK</th>
                  <th style="text-align:right;padding:0 6px 2px">PRED</th>
                  <th style="text-align:right;padding:0 6px 2px">REAL</th>
                  <th style="text-align:right;padding:0 6px 2px">ERR</th>
                  <th style="text-align:right;padding:0 6px 2px">SC</th>
                  <th style="text-align:right;padding:0 6px 2px">RET1D</th>
                  <th style="text-align:right;padding:0 6px 2px">WT</th>
                  <th style="padding:0 2px 2px"></th>
                </tr>
              </thead>
              <tbody>${rows}</tbody>
            </table>
          </div>`;
        },
      },
      xAxis: [
        {
          type: "category",
          gridIndex: 0,
          data: data.dates,
          axisLine: { lineStyle: { color: "#222938" } },
          axisLabel: { show: false },
          axisTick: { show: false },
        },
        {
          type: "category",
          gridIndex: 1,
          data: data.dates,
          axisLine: { lineStyle: { color: "#222938" } },
          axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
        },
      ],
      yAxis: [
        {
          type: "value",
          gridIndex: 0,
          inverse: scale === "rank",
          min: scale === "rank" ? 1 : 0,
          max: scale === "rank" ? maxRank : 100,
          name: scale === "rank" ? "Rank" : "Pct %",
          nameLocation: "middle",
          nameGap: 44,
          nameTextStyle: { color: "#8492A6", fontSize: 10, fontFamily: '"JetBrains Mono", monospace' },
          splitLine: { lineStyle: { color: "#171D2B" } },
          axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
        },
        {
          type: "value",
          gridIndex: 1,
          name: "Pred−Real",
          nameLocation: "middle",
          nameGap: 44,
          nameTextStyle: { color: "#8492A6", fontSize: 10, fontFamily: '"JetBrains Mono", monospace' },
          splitLine: { lineStyle: { color: "#171D2B" } },
          axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 9 },
        },
      ],
      dataZoom: [
        { type: "inside", xAxisIndex: [0, 1] },
        {
          type: "slider",
          xAxisIndex: [0, 1],
          height: 16,
          bottom: 6,
          borderColor: "#222938",
          backgroundColor: "#0A0D13",
          fillerColor: "rgba(56,189,248,0.16)",
          textStyle: { color: "#8492A6", fontSize: 10 },
        },
      ],
      series: eSeries,
    };
  }, [data, visibleSeries, viewSeries, scale, focusedSid, activeSid, splitPct]);

  const handleZrClick = (chart: ECharts, x: number, y: number) => {
    if (!data || data.dates.length === 0) return;
    if (!chart.containPixel("grid", [x, y])) return;
    const coord = chart.convertFromPixel({ seriesIndex: 0 }, [x, y]);
    if (!coord) return;
    const di = Math.max(0, Math.min(data.dates.length - 1, Math.round(coord[0])));
    const clickedDate = data.dates[di];
    if (clickedDate) onInspectDate3D(clickedDate);
  };

  return (
    <div className="flex flex-col gap-2.5">
      {/* Grouped Control Bar */}
      <div className="term-panel px-2.5 py-1.5 flex flex-wrap items-center justify-between gap-2 font-mono-num text-[11px]">
        {/* Group 1: View & Cohort */}
        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-[3px] border border-[#242C3D] bg-[#0A0D13] p-0.5">
            {(
              [
                ["both", "Both"],
                ["pred", "Pred"],
                ["real", "Real"],
              ] as const
            ).map(([id, lbl]) => (
              <button
                key={id}
                onClick={() => setViewSeries(id)}
                className={`h-5 px-2 rounded-[2px] text-[10px] ${
                  viewSeries === id ? "bg-sky-500/25 text-sky-300 font-semibold" : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>

          <div className="inline-flex rounded-[3px] border border-[#242C3D] bg-[#0A0D13] p-0.5">
            {(["rank", "pct"] as const).map((sc) => (
              <button
                key={sc}
                onClick={() => setScale(sc)}
                className={`h-5 px-2 rounded-[2px] text-[10px] ${
                  scale === sc ? "bg-violet-500/25 text-violet-300 font-semibold" : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {sc === "rank" ? "#" : "%"}
              </button>
            ))}
          </div>

          <div className="inline-flex items-center gap-1">
            <select
              value={mode}
              onChange={(e) => setMode(e.target.value as "top_bot" | "movers" | "custom")}
              title="Stock cohort"
              className="term-input h-6 px-1.5 text-[10px]"
            >
              <option value="top_bot">Top/Bot</option>
              <option value="movers">Movers</option>
              <option value="custom">Pinned</option>
            </select>
            {mode !== "custom" && (
              <select
                value={topK}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  setTopK(v);
                  setBotK(v);
                }}
                title="Legs per side"
                className="term-input h-6 px-1.5 text-[10px]"
              >
                {[3, 5, 8, 10].map((v) => (
                  <option key={v} value={v}>
                    {v}+{v}
                  </option>
                ))}
              </select>
            )}
          </div>
        </div>

        {/* Group 2: Time Window, Range & Era */}
        <div className="flex flex-wrap items-center gap-1.5">
          <div className="inline-flex rounded-[3px] border border-[#242C3D] bg-[#0A0D13] p-0.5">
            {[20, 63, 126, 252].map((w) => (
              <button
                key={w}
                onClick={() => {
                  setStartDate("");
                  setWinDays(w);
                }}
                className={`h-5 px-1.5 rounded-[2px] text-[10px] ${
                  !startDate && winDays === w ? "bg-sky-500/25 text-sky-300 font-semibold" : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {w}d
              </button>
            ))}
          </div>

          <div className="inline-flex items-center gap-1">
            <input
              type="date"
              aria-label="Start date"
              title="Start date"
              value={startDate || data?.dates[0] || ""}
              min={data?.date_min ?? undefined}
              max={endDate || data?.anchor_date || data?.date_max || undefined}
              onChange={(e) => setStartDate(e.target.value)}
              className="term-input h-6 px-1.5 text-[10px]"
            />
            <span className="text-slate-500">→</span>
            <input
              type="date"
              aria-label="End date"
              title="End date"
              value={endDate || data?.anchor_date || ""}
              min={startDate || data?.date_min || undefined}
              max={data?.date_max ?? undefined}
              onChange={(e) => setEndDate(e.target.value)}
              className="term-input h-6 px-1.5 text-[10px]"
            />
          </div>

          <select
            value={MACRO_JUMPS.some((j) => j.end === endDate) ? endDate : "__custom"}
            onChange={(e) => {
              if (e.target.value === "__custom") return;
              setStartDate("");
              setEndDate(e.target.value);
            }}
            title="Jump to macro episode"
            className="term-input h-6 px-1.5 text-[10px]"
          >
            {MACRO_JUMPS.map((j) => (
              <option key={j.label} value={j.end}>
                {j.label}
              </option>
            ))}
            {!MACRO_JUMPS.some((j) => j.end === endDate) && <option value="__custom">Custom</option>}
          </select>

          {hoveredDate && (
            <button
              onClick={() => onInspectDate3D(hoveredDate)}
              className="inline-flex h-6 items-center gap-1 rounded-[3px] border border-cyan-500/50 bg-cyan-500/15 px-2 text-[10px] text-cyan-200 hover:bg-cyan-500/25 font-semibold"
            >
              <Box className="h-3 w-3" /> 3D @ {hoveredDate}
            </button>
          )}
        </div>
      </div>

      {/* Stock Pin Bar + Focus/Remove Chips */}
      <div className="term-panel px-3 py-1.5 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="font-mono-num text-[10px] uppercase text-slate-500 mr-1">
            Stocks (click=isolate, ×=remove):
          </span>
          <button
            onClick={() => setFocusedSid(null)}
            className={`h-5 px-2 rounded-[3px] font-mono-num text-[10px] border ${
              focusedSid === null
                ? "bg-sky-500/20 border-sky-400/60 text-sky-300"
                : "bg-[#0C0F16] border-[#242C3D] text-slate-400"
            }`}
          >
            ALL ({visibleSeries.length})
          </button>
          {visibleSeries.map((s) => {
            const pinned = pinnedIds.includes(s.security_id);
            const focused = focusedSid === s.security_id;
            return (
              <span
                key={s.security_id}
                className={`inline-flex items-center gap-1 h-5 px-1.5 rounded-[3px] font-mono-num text-[10px] border cursor-pointer ${
                  focused
                    ? "bg-sky-500/25 border-sky-400 text-sky-200"
                    : s.leg === "long"
                      ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300 hover:bg-emerald-500/20"
                      : "bg-rose-500/10 border-rose-500/30 text-rose-300 hover:bg-rose-500/20"
                }`}
                onClick={() => setFocusedSid((cur) => (cur === s.security_id ? null : s.security_id))}
              >
                {s.ticker}
                <X
                  className={`h-2.5 w-2.5 ${pinned ? "text-amber-300" : "text-slate-400"} hover:text-white`}
                  onClick={(e) => {
                    e.stopPropagation();
                    if (focusedSid === s.security_id) setFocusedSid(null);
                    if (pinned) {
                      onPinnedChange(pinnedIds.filter((id) => id !== s.security_id));
                    } else {
                      setHiddenIds((prev) => (prev.includes(s.security_id) ? prev : [...prev, s.security_id]));
                    }
                  }}
                />
              </span>
            );
          })}
          {hiddenIds.length > 0 && (
            <button
              onClick={() => setHiddenIds([])}
              className="h-5 px-2 rounded-[3px] font-mono-num text-[10px] border border-amber-500/40 bg-amber-500/10 text-amber-300 hover:bg-amber-500/20"
            >
              Restore {hiddenIds.length} hidden
            </button>
          )}
        </div>

        {/* Pin Additional Stock */}
        <div className="relative w-48">
          <Search className="pointer-events-none absolute left-2 top-1/2 h-3 w-3 -translate-y-1/2 text-slate-500" />
          <input
            value={pinQ}
            onFocus={() => setPinOpen(true)}
            onBlur={() => setTimeout(() => setPinOpen(false), 160)}
            onChange={(e) => setPinQ(e.target.value)}
            placeholder="Add stock to path..."
            className="term-input h-6 w-full pl-6 pr-2 font-mono-num text-[11px]"
          />
          {pinOpen && pinHits.length > 0 && (
            <div className="absolute right-0 top-7 z-40 w-64 max-h-56 overflow-y-auto rounded border border-[#2A3347] bg-[#121620] shadow-xl">
              {pinHits.map((it) => (
                <button
                  key={it.security_id}
                  onMouseDown={(e) => {
                    e.preventDefault();
                    setHiddenIds((prev) => prev.filter((id) => id !== it.security_id));
                    if (!pinnedIds.includes(it.security_id)) {
                      onPinnedChange([...pinnedIds, it.security_id]);
                    }
                    setPinQ("");
                    setPinOpen(false);
                  }}
                  className="flex w-full items-center justify-between px-2 py-1 text-left font-mono-num text-[11px] hover:bg-[#1B2233]"
                >
                  <span className="text-sky-300 font-semibold">{it.ticker}</span>
                  <span className="truncate text-[10px] text-slate-400 mx-2">{it.comnam}</span>
                  <Plus className="h-3 w-3 text-emerald-400 shrink-0" />
                </button>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Main Ranking Path Canvas (with draggable split & height handles) */}
      <div className="term-panel relative overflow-hidden p-1">
        {loading && (
          <div className="absolute inset-0 z-10 flex items-center justify-center bg-[#090B10]/70 font-mono-num text-sm text-sky-300">
            ⟳
          </div>
        )}
        {err && <div className="p-3 font-mono-num text-xs text-rose-400">{err}</div>}
        <EChartBox
          option={option}
          height={chartHeight}
          onZrClick={handleZrClick}
          onSeriesHover={(name) => {
            if (!name) {
              setHoveredSid(null);
              return;
            }
            const ticker = name.split(" (")[0];
            const found = visibleSeries.find((s) => s.ticker === ticker);
            setHoveredSid(found ? found.security_id : null);
          }}
        />
        {/* Draggable horizontal divider between Rank & Error panes */}
        <div
          title="Drag to resize Rank vs Error height"
          style={{ top: `calc(${splitPct + 7}% )` }}
          onPointerDown={(e) => {
            e.preventDefault();
            const startY = e.clientY;
            const startPct = splitPct;
            const onMove = (ev: PointerEvent) => {
              const dy = ev.clientY - startY;
              setSplitPct(Math.max(25, Math.min(70, Math.round(startPct + (dy / chartHeight) * 100))));
            };
            const onUp = () => {
              window.removeEventListener("pointermove", onMove);
              window.removeEventListener("pointerup", onUp);
            };
            window.addEventListener("pointermove", onMove);
            window.addEventListener("pointerup", onUp);
          }}
          className="absolute left-16 right-6 z-20 h-2 -translate-y-1/2 cursor-row-resize flex items-center justify-center group"
        >
          <div className="h-[2px] w-full bg-[#222938]/70 group-hover:bg-sky-400/80 transition-colors" />
        </div>
        {/* Draggable bottom edge to resize total chart height */}
        <div
          title="Drag to resize total chart height"
          onPointerDown={(e) => {
            e.preventDefault();
            const startY = e.clientY;
            const startH = chartHeight;
            const onMove = (ev: PointerEvent) => {
              setChartHeight(Math.max(400, Math.min(960, Math.round(startH + (ev.clientY - startY)))));
            };
            const onUp = () => {
              window.removeEventListener("pointermove", onMove);
              window.removeEventListener("pointerup", onUp);
            };
            window.addEventListener("pointermove", onMove);
            window.addEventListener("pointerup", onUp);
          }}
          className="h-2.5 w-full cursor-ns-resize flex items-center justify-center bg-[#0D1017] hover:bg-sky-500/15 transition-colors"
        >
          <div className="h-[2px] w-12 rounded bg-[#2B3548]" />
        </div>
      </div>
    </div>
  );
}
