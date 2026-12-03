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
  const [viewSeries, setViewSeries] = useState<"pred" | "real" | "both" | "error">("both");
  const [scale, setScale] = useState<"rank" | "pct">("rank");
  const [winDays, setWinDays] = useState<number>(63);
  const [endDate, setEndDate] = useState<string>("");
  const [topK, setTopK] = useState<number>(5);
  const [botK, setBotK] = useState<number>(5);
  const [focusedSid, setFocusedSid] = useState<number | null>(null);
  const [hiddenIds, setHiddenIds] = useState<number[]>([]);
  const [hoveredDate, setHoveredDate] = useState<string | null>(null);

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

  const startDate = useMemo(() => {
    if (!endDate) return undefined;
    const dt = new Date(endDate);
    if (Number.isNaN(dt.getTime())) return undefined;
    dt.setDate(dt.getDate() - Math.round(winDays * 1.48));
    return dt.toISOString().slice(0, 10);
  }, [endDate, winDays]);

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
          start: startDate,
          end: endDate || undefined,
          mode: mode === "custom" && pinnedIds.length === 0 ? "top_bot" : mode,
          top_k: topK,
          bot_k: botK,
          ids: pinnedIds.length > 0 ? pinnedIds.join(",") : undefined,
        },
        ac.signal,
      )
      .then((res) => {
        // Trim client-side to exact requested trading-day count when endDate is empty
        if (!endDate && res.dates.length > winDays) {
          const cut = res.dates.length - winDays;
          res = {
            ...res,
            dates: res.dates.slice(cut),
            n_universe: res.n_universe.slice(cut),
            series: res.series.map((s) => ({
              ...s,
              pred_rank: s.pred_rank.slice(cut),
              real_rank: s.real_rank.slice(cut),
              pred_pct: s.pred_pct.slice(cut),
              real_pct: s.real_pct.slice(cut),
              score: s.score.slice(cut),
              ret1d_pct: s.ret1d_pct.slice(cut),
              weight_pct: s.weight_pct.slice(cut),
            })),
          };
        }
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
      const isFocused = focusedSid === null || focusedSid === s.security_id;
      const baseOpacity = isFocused ? 0.95 : 0.14;
      const lineW = focusedSid === s.security_id ? 2.6 : 1.7;

      const predArr = scale === "rank" ? s.pred_rank : s.pred_pct;
      const realArr = scale === "rank" ? s.real_rank : s.real_pct;

      if (viewSeries === "pred" || viewSeries === "both") {
        eSeries.push({
          name: `${s.ticker} (Pred)`,
          type: "line",
          data: predArr,
          smooth: 0.2,
          showSymbol: false,
          symbolSize: 5,
          lineStyle: { color, width: lineW, opacity: baseOpacity },
          itemStyle: { color },
          emphasis: { focus: "series", lineStyle: { width: 3 } },
          z: isFocused ? 4 : 1,
        });
      }
      if (viewSeries === "real" || (viewSeries === "both" && (focusedSid === s.security_id || visibleSeries.length <= 8))) {
        eSeries.push({
          name: `${s.ticker} (Real)`,
          type: "line",
          data: realArr,
          smooth: 0.15,
          showSymbol: false,
          symbolSize: 4,
          lineStyle: {
            color,
            width: viewSeries === "real" ? lineW : 1.3,
            type: "dashed",
            opacity: viewSeries === "real" ? baseOpacity : isFocused ? 0.55 : 0.08,
          },
          itemStyle: { color },
          z: 2,
        });
      }
      if (viewSeries === "error") {
        const errArr = s.pred_rank.map((pr, i) =>
          pr !== null && s.real_rank[i] !== null ? Math.round((pr - s.real_rank[i]!) * 10) / 10 : null,
        );
        eSeries.push({
          name: `${s.ticker} (Pred-Real)`,
          type: "line",
          data: errArr,
          smooth: 0.15,
          showSymbol: false,
          lineStyle: { color, width: lineW, opacity: baseOpacity },
          itemStyle: { color },
        });
      }
    });

    const maxRank = Math.max(...data.n_universe, 100);

    return {
      backgroundColor: "#0D1017",
      animationDuration: 220,
      grid: { left: 64, right: 24, top: 36, bottom: 56 },
      tooltip: {
        trigger: "axis",
        backgroundColor: "#111622",
        borderColor: "#2C374F",
        textStyle: { color: "#E6EDF7", fontFamily: '"JetBrains Mono", monospace', fontSize: 11 },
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
          const lines = shown.map((s) => {
            const pr = s.pred_rank[di];
            const rr = s.real_rank[di];
            const sc = s.score[di];
            const r1 = s.ret1d_pct[di];
            const wt = s.weight_pct[di];
            const hit =
              r1 !== null && pr !== null && nU
                ? (pr <= nU / 2 && r1 > 0) || (pr > nU / 2 && r1 < 0)
                : null;
            const dot = s.leg === "long" ? "#10B981" : "#EF4444";
            return `<div style="display:flex;justify-content:space-between;gap:12px;line-height:1.5">
              <span><span style="color:${dot}">●</span> <b>${s.ticker}</b></span>
              <span>Pred <b>#${pr ?? "—"}</b> · Sc <b style="color:#A78BFA">${fmt(sc, 2)}</b> · Real #${rr ?? "—"} · Ret <b style="color:${(r1 ?? 0) >= 0 ? "#10B981" : "#EF4444"}">${fmt(r1, 2, "%")}</b>${wt !== null ? ` · W ${fmt(wt, 2, "%")}` : ""}${hit === null ? "" : hit ? ' <span style="color:#10B981">✓</span>' : ' <span style="color:#EF4444">✗</span>'}</span>
            </div>`;
          });
          return `<div style="min-width:340px">
            <div style="display:flex;justify-content:space-between;border-bottom:1px solid #242E42;padding-bottom:4px;margin-bottom:4px">
              <b style="color:#38BDF8">${dStr}</b>
              <span style="color:#8492A6">N=${nU} · Click chart -> 3D Box</span>
            </div>
            ${lines.join("")}
          </div>`;
        },
      },
      xAxis: {
        type: "category",
        data: data.dates,
        axisLine: { lineStyle: { color: "#222938" } },
        axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
      },
      yAxis: {
        type: "value",
        inverse: viewSeries !== "error" && scale === "rank",
        min: viewSeries === "error" ? undefined : scale === "rank" ? 1 : 0,
        max: viewSeries === "error" ? undefined : scale === "rank" ? maxRank : 100,
        name: viewSeries === "error" ? "Pred − Real" : scale === "rank" ? "Rank" : "Pct %",
        nameLocation: "middle",
        nameGap: 44,
        nameTextStyle: { color: "#8492A6", fontSize: 10, fontFamily: '"JetBrains Mono", monospace' },
        splitLine: { lineStyle: { color: "#171D2B" } },
        axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
      },
      dataZoom: [
        { type: "inside", xAxisIndex: 0 },
        {
          type: "slider",
          xAxisIndex: 0,
          height: 18,
          bottom: 8,
          borderColor: "#222938",
          backgroundColor: "#0A0D13",
          fillerColor: "rgba(56,189,248,0.16)",
          textStyle: { color: "#8492A6", fontSize: 10 },
        },
      ],
      series: eSeries,
    };
  }, [data, visibleSeries, viewSeries, scale, focusedSid]);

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
      {/* Control Bar */}
      <div className="term-panel px-3 py-2 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2 font-mono-num text-[11px]">
          <span className="text-slate-500 uppercase text-[10px]">Path:</span>
          {(
            [
              ["both", "Pred + Real"],
              ["pred", "Predicted"],
              ["real", "Realized"],
              ["error", "Rank Error"],
            ] as const
          ).map(([id, lbl]) => (
            <button
              key={id}
              onClick={() => setViewSeries(id)}
              className={`h-6 px-2 rounded-[3px] border ${
                viewSeries === id
                  ? "bg-sky-500/20 border-sky-400/70 text-sky-300"
                  : "bg-[#0C0F16] border-[#242C3D] text-slate-400 hover:text-slate-200"
              }`}
            >
              {lbl}
            </button>
          ))}

          <span className="text-slate-600">|</span>
          {(["rank", "pct"] as const).map((sc) => (
            <button
              key={sc}
              onClick={() => setScale(sc)}
              className={`h-6 px-2 rounded-[3px] border ${
                scale === sc
                  ? "bg-violet-500/20 border-violet-400/70 text-violet-300"
                  : "bg-[#0C0F16] border-[#242C3D] text-slate-400"
              }`}
            >
              {sc === "rank" ? "#1..#N" : "Pct %"}
            </button>
          ))}

          <span className="text-slate-600">|</span>
          {(
            [
              ["top_bot", "Top/Bot"],
              ["movers", "Top Movers"],
              ["custom", "Pinned Only"],
            ] as const
          ).map(([m, lbl]) => (
            <button
              key={m}
              onClick={() => setMode(m)}
              className={`h-6 px-2 rounded-[3px] border ${
                mode === m
                  ? "bg-emerald-500/15 border-emerald-400/60 text-emerald-300"
                  : "bg-[#0C0F16] border-[#242C3D] text-slate-400"
              }`}
            >
              {lbl}
            </button>
          ))}

          {mode !== "custom" && (
            <label className="flex items-center gap-1 text-slate-400 ml-1">
              <span>K</span>
              <select
                value={topK}
                onChange={(e) => {
                  const v = Number(e.target.value);
                  setTopK(v);
                  setBotK(v);
                }}
                className="term-input h-6 px-1.5 text-[11px]"
              >
                {[3, 5, 8, 10].map((v) => (
                  <option key={v} value={v}>
                    {v}+{v}
                  </option>
                ))}
              </select>
            </label>
          )}
        </div>

        {/* Date Window & Macro Jumps */}
        <div className="flex flex-wrap items-center gap-1.5 font-mono-num text-[11px]">
          {[20, 63, 126, 252].map((w) => (
            <button
              key={w}
              onClick={() => setWinDays(w)}
              className={`h-6 px-2 rounded-[3px] border ${
                winDays === w
                  ? "bg-sky-500/20 border-sky-400/70 text-sky-300"
                  : "bg-[#0C0F16] border-[#242C3D] text-slate-400"
              }`}
            >
              {w}d
            </button>
          ))}
          <input
            type="date"
            value={endDate}
            onChange={(e) => setEndDate(e.target.value)}
            className="term-input h-6 px-2 text-[11px]"
          />
          {MACRO_JUMPS.map((j) => (
            <button
              key={j.label}
              onClick={() => setEndDate(j.end)}
              className="h-6 px-2 rounded-[3px] border border-[#242C3D] bg-[#0C0F16] text-slate-400 hover:text-sky-300 hover:border-sky-500/40"
            >
              {j.label}
            </button>
          ))}
          {hoveredDate && (
            <button
              onClick={() => onInspectDate3D(hoveredDate)}
              className="inline-flex h-6 items-center gap-1 rounded-[3px] border border-cyan-500/60 bg-cyan-500/20 px-2.5 text-cyan-200 hover:bg-cyan-500/30 font-semibold"
            >
              <Box className="h-3.5 w-3.5" /> Open 3D Box ({hoveredDate})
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

      {/* Main Ranking Path Canvas */}
      <div className="term-panel relative overflow-hidden p-1">
        {loading && (
          <div className="absolute inset-0 z-10 flex items-center justify-center bg-[#090B10]/70 font-mono-num text-xs text-sky-300">
            Computing daily cross-sectional rank paths...
          </div>
        )}
        {err && <div className="p-3 font-mono-num text-xs text-rose-400">{err}</div>}
        <div className="pointer-events-none absolute right-6 top-2 z-10 rounded bg-[#0D1017]/90 border border-[#222938] px-2 py-0.5 font-mono-num text-[10px] text-slate-400">
          Solid = Predicted Rank · Dashed = Realized Return Rank · <span className="text-cyan-300">Click any day → 3D Box</span>
        </div>
        <EChartBox option={option} height={540} onZrClick={handleZrClick} />
      </div>
    </div>
  );
}
