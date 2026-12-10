import { useEffect, useMemo, useRef, useState } from "react";
import type { EChartsCoreOption } from "echarts";
import { ArrowUpRight, Network, Pause, Play, Search } from "lucide-react";
import { EChartBox } from "../components/EChartBox";
import { PanelHeader } from "../components/PanelHeader";
import { PeerConstellation3D } from "../components/PeerConstellation3D";
import { api, fmt } from "../lib/api";
import type { PeerInfluenceItem, PeerInfluenceResponse, StockSearchItem } from "../lib/types";

interface PeerInfluenceTabProps {
  source: string;
  role: string;
  securityId: number;
  onSelectStockId: (sid: number) => void;
  onOpenStock: (sid: number) => void;
  onSwitchSource: (srcId: string) => void;
}

const REGIME_LABELS: Record<string, string> = {
  All: "All",
  Bull: "Bull",
  Bear: "Bear",
  Calm_Bull: "Calm Bull",
  Stress_Bear: "Stress Bear",
  Narrow_Rally: "Narrow Rally",
  Vol_Low: "Low Vol",
  Vol_Mid: "Mid Vol",
  Vol_High: "High Vol",
  Vol_Extreme_Top10: "Extreme Vol",
  Breadth_High: "High Breadth",
  Breadth_Low: "Low Breadth",
  Dispersion_High: "High Disp",
  Dispersion_Low: "Low Disp",
  Mom_Pos: "MOM+",
  Mom_Neg: "MOM−",
  Mom_Crash: "MOM Crash",
  Era_PreStall_10_15: "Pre-Stall 10–15",
  Era_Stall_16_19: "Stall 16–19",
  Era_PostCOVID_20_24: "Post-COVID 20–24",
  Euro_2011: "Euro '11",
  TaperTantrum_2013: "Taper '13",
  ChinaOil_15_16: "China/Oil 15–16",
  Volmageddon_2018: "Volmag '18",
  COVID_2020: "COVID '20",
  StimulusBoom_20_21: "Stimulus 20–21",
  RateShock_2022: "RateShock '22",
  AIRally_23_24: "AI Rally 23–24",
};

export function PeerInfluenceTab({
  source,
  role,
  securityId,
  onSelectStockId,
  onOpenStock,
  onSwitchSource,
}: PeerInfluenceTabProps) {
  const [winDays, setWinDays] = useState<number>(252); // 0 = All
  const [regime, setRegime] = useState<string>("All");
  const [topK, setTopK] = useState<number>(15);
  const [hideHubs, setHideHubs] = useState<boolean>(false);
  const [metric, setMetric] = useState<"attn" | "infl">("attn");
  const [topChartMode, setTopChartMode] = useState<"heatmap" | "stream">("heatmap");
  const [timeIdx, setTimeIdx] = useState<number | null>(null);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [playSpeed, setPlaySpeed] = useState<1 | 2>(1);
  const [leftTab, setLeftTab] = useState<"network" | "posneg">("network");
  const [rightTab, setRightTab] = useState<"table" | "scatter" | "sectors">("table");
  const [sortCol, setSortCol] = useState<"attn_pct" | "signed_infl" | "ret_corr" | "active_days_pct">("attn_pct");

  const [data, setData] = useState<PeerInfluenceResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  // Target stock quick search
  const [q, setQ] = useState("");
  const [hits, setHits] = useState<StockSearchItem[]>([]);
  const [openQ, setOpenQ] = useState(false);
  const searchInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!openQ) return;
    const ac = new AbortController();
    const t = setTimeout(() => {
      api
        .searchStocks(q, 10, ac.signal)
        .then((r) => setHits(r.items))
        .catch(() => {});
    }, 90);
    return () => {
      clearTimeout(t);
      ac.abort();
    };
  }, [q, openQ]);

  useEffect(() => {
    setTimeIdx(null);
    setIsPlaying(false);
    const ac = new AbortController();
    setLoading(true);
    setErr(null);
    api
      .peerInfluence(
        {
          source,
          role,
          security_id: securityId,
          days: winDays > 0 ? winDays : 5000,
          regime,
          top_k: 20,
          hide_hubs: hideHubs,
        },
        ac.signal,
      )
      .then((res) => setData(res))
      .catch((e) => {
        if (e.name !== "AbortError") setErr(String(e));
      })
      .finally(() => setLoading(false));
    return () => ac.abort();
  }, [source, role, securityId, winDays, regime, hideHubs]);

  const activePeers = useMemo(() => (data?.peers ?? []).slice(0, topK), [data, topK]);

  const totalBuckets = data?.timeline?.dates.length ?? 0;

  // Auto-advance time scrubber when playing
  useEffect(() => {
    if (!isPlaying || totalBuckets === 0) return;
    const ms = playSpeed === 2 ? 180 : 360;
    const id = window.setInterval(() => {
      setTimeIdx((prev) => {
        if (prev === null || prev >= totalBuckets - 1) return 0;
        return prev + 1;
      });
    }, ms);
    return () => window.clearInterval(id);
  }, [isPlaying, playSpeed, totalBuckets]);

  // True dynamic per-date peers for the active scrubber bucket (null in Avg mode)
  const framePeers = useMemo<PeerInfluenceItem[] | null>(() => {
    if (timeIdx === null || !data?.available || data.empty) return null;
    const bp = data.bucket_peers?.[timeIdx];
    const cat = data.peer_catalog;
    if (bp && cat) {
      return bp.slice(0, topK).map(([pid, attnPct, signedInfl]) => {
        const meta = cat[String(pid)];
        return {
          peer_id: pid,
          ticker: meta?.ticker ?? String(pid),
          comnam: meta?.comnam ?? "",
          sector: meta?.sector ?? "Other_Services",
          same_sector: meta?.same_sector ?? false,
          attn_pct: attnPct,
          attn_l2_pct: attnPct,
          signed_infl: signedInfl,
          abs_infl: Math.abs(signedInfl),
          active_days_pct: 100,
          ret_corr: meta?.ret_corr ?? null,
        };
      });
    }
    return null;
  }, [data, timeIdx, topK]);

  const activeFrameDate = timeIdx !== null ? (data?.timeline?.dates[timeIdx] ?? null) : null;

  const slicedHeatmap = useMemo(() => {
    const hm = data?.heatmap;
    if (!hm) return null;
    const totalRows = hm.peers.length;
    const startRow = Math.max(0, totalRows - topK);
    if (startRow === 0) return hm;
    return {
      dates: hm.dates,
      peers: hm.peers.slice(startRow),
      peer_ids: hm.peer_ids.slice(startRow),
      attn_values: hm.attn_values
        .filter((v) => v[1] >= startRow)
        .map((v): [number, number, number] => [v[0], v[1] - startRow, v[2]]),
      infl_values: hm.infl_values
        .filter((v) => v[1] >= startRow)
        .map((v): [number, number, number] => [v[0], v[1] - startRow, v[2]]),
    };
  }, [data, topK]);

  // 1. Vertically Synced 2-Grid Chart: Target Timeline (Top) + Top-K Peer Influence Heatmap (Bottom)
  const syncedOpt: EChartsCoreOption = useMemo(() => {
    if (!data?.available || data.empty || !data.timeline || !slicedHeatmap) return {};
    const tl = data.timeline;
    const hm = slicedHeatmap;
    const vals = metric === "attn" ? hm.attn_values : hm.infl_values;
    // Stable color scale anchored on full fetched pool so colors don't jump as topK changes
    const fullVals = metric === "attn" ? (data.heatmap?.attn_values ?? vals) : (data.heatmap?.infl_values ?? vals);
    const mag = fullVals.reduce((acc, v) => Math.max(acc, Math.abs(v[2])), 0.001);

    const bearAreas = tl.bear_spans.map(([s, e]) => [
      { xAxis: s, itemStyle: { color: "rgba(239,68,68,0.11)" } },
      { xAxis: e },
    ]);

    return {
      backgroundColor: "#0D1017",
      animationDuration: 240,
      animationDurationUpdate: 240,
      animationEasingUpdate: "cubicOut",
      axisPointer: {
        link: [{ xAxisIndex: "all" }],
        lineStyle: { color: "#38BDF8", type: "dashed" },
      },
      grid: [
        { left: 76, right: 64, top: 20, height: "25%" },
        { left: 76, right: 64, top: "36%", height: "52%" },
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
          const first = arr[0] as { dataIndex?: number; value?: unknown };
          const di = Array.isArray(first.value) ? Number((first.value as number[])[0]) : (first.dataIndex ?? 0);
          const dStr = tl.dates[di] ?? "";
          const nPeers = hm.peers.length;
          // Top 5 peers on this hovered date/bucket
          const dayPeers: Array<{ peer: string; attn: number; infl: number }> = [];
          for (let pi = 0; pi < nPeers; pi++) {
            const idx = di * nPeers + pi;
            const aVal = hm.attn_values[idx]?.[2] ?? 0;
            const iVal = hm.infl_values[idx]?.[2] ?? 0;
            if (aVal > 0 || Math.abs(iVal) > 0) {
              dayPeers.push({ peer: hm.peers[pi], attn: aVal, infl: iVal });
            }
          }
          dayPeers.sort((a, b) =>
            metric === "attn" ? b.attn - a.attn : Math.abs(b.infl) - Math.abs(a.infl),
          );
          const topRows = dayPeers
            .slice(0, 6)
            .map(
              (dp) =>
                `<tr><td style="padding:1px 8px 1px 0;font-weight:600;color:#CBD5E1">${dp.peer}</td><td style="padding:1px 8px;text-align:right;color:#38BDF8">${dp.attn.toFixed(2)}%</td><td style="padding:1px 0;text-align:right;color:${dp.infl >= 0 ? "#10B981" : "#EF4444"}">${dp.infl >= 0 ? "+" : ""}${dp.infl.toFixed(4)}</td></tr>`,
            )
            .join("");
          return `<div style="font-variant-numeric:tabular-nums">
            <div style="border-bottom:1px solid #242E42;padding-bottom:3px;margin-bottom:4px">
              <b style="color:#38BDF8">${dStr}</b> · <b>${data.target.ticker}</b><br/>
              Rank <b style="color:#38BDF8">${fmt(tl.pred_pct[di], 1, "%")}</b> · Ret <b style="color:${(tl.ret1d_pct[di] ?? 0) >= 0 ? "#10B981" : "#EF4444"}">${fmt(tl.ret1d_pct[di], 2, "%")}</b> · Self <b style="color:#A78BFA">${fmt(tl.self_attn[di], 2, "%")}</b>
            </div>
            ${topRows ? `<table style="border-collapse:collapse;width:100%"><tbody>${topRows}</tbody></table>` : ""}
          </div>`;
        },
      },
      xAxis: [
        {
          type: "category",
          gridIndex: 0,
          data: tl.dates,
          axisLine: { lineStyle: { color: "#222938" } },
          axisLabel: { show: false },
          axisTick: { show: false },
        },
        {
          type: "category",
          gridIndex: 1,
          data: hm.dates,
          axisLine: { lineStyle: { color: "#222938" } },
          axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 9 },
        },
      ],
      yAxis: [
        {
          type: "value",
          gridIndex: 0,
          min: 0,
          max: 100,
          name: "Rank%",
          nameLocation: "middle",
          nameGap: 38,
          nameTextStyle: { color: "#38BDF8", fontSize: 9 },
          splitLine: { lineStyle: { color: "#171D2B" } },
          axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 9 },
        },
        {
          type: "value",
          gridIndex: 0,
          position: "right",
          name: "Ret%",
          nameLocation: "middle",
          nameGap: 36,
          nameTextStyle: { color: "#64748B", fontSize: 9 },
          splitLine: { show: false },
          axisLabel: { color: "#64748B", fontFamily: '"JetBrains Mono", monospace', fontSize: 9 },
        },
        {
          type: topChartMode === "stream" ? "value" : "category",
          gridIndex: 1,
          ...(topChartMode === "stream"
            ? {
                name: "Attn%",
                nameLocation: "middle",
                nameGap: 38,
                nameTextStyle: { color: "#10B981", fontSize: 9 },
                splitLine: { lineStyle: { color: "#171D2B" } },
                axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 9 },
              }
            : {
                data: hm.peers,
                axisLine: { lineStyle: { color: "#222938" } },
                axisLabel: { color: "#CBD5E1", fontFamily: '"JetBrains Mono", monospace', fontSize: 9, interval: 0 },
              }),
        },
      ],
      visualMap:
        topChartMode === "heatmap"
          ? {
              seriesIndex: 4,
              min: metric === "attn" ? 0 : -mag,
              max: mag,
              precision: metric === "attn" ? 2 : 3,
              calculable: true,
              hoverLink: true,
              orient: "vertical",
              right: 4,
              bottom: 42,
              itemHeight: 160,
              formatter: (v: number) => Number(v).toFixed(metric === "attn" ? 2 : 3),
              textStyle: { color: "#8492A6", fontSize: 9, fontFamily: '"JetBrains Mono", monospace' },
              inRange:
                metric === "attn"
                  ? { color: ["#0A101D", "#102A43", "#0E7490", "#10B981", "#34D399"] }
                  : { color: ["#EF4444", "#7F1D1D", "#0F172A", "#065F46", "#10B981"] },
              outOfRange: { color: ["rgba(9,11,16,0.02)"], opacity: 0.02 },
            }
          : undefined,
      dataZoom: [
        { type: "inside", xAxisIndex: [0, 1] },
        {
          type: "slider",
          xAxisIndex: [0, 1],
          height: 14,
          bottom: 4,
          borderColor: "#222938",
          backgroundColor: "#0A0D13",
          fillerColor: "rgba(56,189,248,0.16)",
        },
      ],
      series: [
        {
          name: "__shade",
          type: "line",
          xAxisIndex: 0,
          yAxisIndex: 0,
          silent: true,
          showSymbol: false,
          tooltip: { show: false },
          data: tl.dates.map(() => null),
          lineStyle: { opacity: 0 },
          markArea: { silent: true, data: bearAreas },
          ...(activeFrameDate
            ? {
                markLine: {
                  silent: true,
                  symbol: ["none", "none"],
                  label: { show: false },
                  lineStyle: { color: "#38BDF8", width: 1.5, type: "solid" },
                  data: [{ xAxis: activeFrameDate }],
                },
              }
            : {}),
        },
        {
          name: "Ret%",
          type: "bar",
          xAxisIndex: 0,
          yAxisIndex: 1,
          data: tl.ret1d_pct.map((v) => ({
            value: v,
            itemStyle: { color: (v ?? 0) >= 0 ? "rgba(16,185,129,0.35)" : "rgba(239,68,68,0.35)" },
          })),
        },
        {
          name: "Pred Rank%",
          type: "line",
          xAxisIndex: 0,
          yAxisIndex: 0,
          data: tl.pred_pct,
          smooth: 0.15,
          showSymbol: false,
          lineStyle: { color: "#38BDF8", width: 1.8 },
        },
        {
          name: "Self-Attn%",
          type: "line",
          xAxisIndex: 0,
          yAxisIndex: 0,
          data: tl.self_attn,
          smooth: 0.15,
          showSymbol: false,
          lineStyle: { color: "#A78BFA", width: 1.2, type: "dashed" },
        },
        ...(topChartMode === "heatmap"
          ? [
              {
                name: "Peer Influence",
                type: "heatmap",
                xAxisIndex: 1,
                yAxisIndex: 2,
                data: vals,
                emphasis: { itemStyle: { opacity: 1, borderWidth: 0 } },
                blur: { itemStyle: { opacity: 0.04 } },
              },
            ]
          : hm.peers.map((ticker, pi) => {
              const streamPalette = [
                "#38BDF8", "#10B981", "#F59E0B", "#FB7185", "#818CF8",
                "#22D3EE", "#E879F9", "#34D399", "#FB923C", "#A78BFA",
              ];
              const col = streamPalette[pi % streamPalette.length];
              const nDates = hm.dates.length;
              const nPeers = hm.peers.length;
              const rowData: number[] = new Array(nDates).fill(0);
              for (let di = 0; di < nDates; di++) {
                rowData[di] = hm.attn_values[di * nPeers + pi]?.[2] ?? 0;
              }
              return {
                name: ticker,
                type: "line",
                stack: "peer_stream",
                xAxisIndex: 1,
                yAxisIndex: 2,
                smooth: 0.25,
                showSymbol: false,
                lineStyle: { width: 0.7, color: col },
                areaStyle: { opacity: 0.68, color: col },
                data: rowData,
              };
            })),
      ],
    };
  }, [data, slicedHeatmap, metric, topChartMode, activeFrameDate]);

  // 2. Positive vs Negative Signed Influencers
  const posNegOpt: EChartsCoreOption = useMemo(() => {
    const pos = data?.pos_peers ?? [];
    const neg = data?.neg_peers ?? [];
    const combined = [...neg.slice().reverse(), ...pos];
    if (!combined.length) return {};
    return {
      backgroundColor: "#0D1017",
      grid: { left: 64, right: 20, top: 14, bottom: 26 },
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "shadow" },
        backgroundColor: "#0F1420",
        borderColor: "#2C374F",
        textStyle: { color: "#E6EDF7", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
      },
      xAxis: {
        type: "value",
        splitLine: { lineStyle: { color: "#171D2B" } },
        axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 9 },
      },
      yAxis: {
        type: "category",
        data: combined.map((p) => p.ticker),
        axisLine: { lineStyle: { color: "#222938" } },
        axisLabel: { color: "#CBD5E1", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
      },
      series: [
        {
          name: "Signed ΔScore",
          type: "bar",
          data: combined.map((p) => ({
            value: p.signed_infl ?? 0,
            peer_id: p.peer_id,
            itemStyle: { color: (p.signed_infl ?? 0) >= 0 ? "#10B981" : "#EF4444" },
          })),
        },
      ],
    };
  }, [activePeers]);

  // 4. Realized Return Correlation vs Attention Weight Scatter
  const scatterOpt: EChartsCoreOption = useMemo(() => {
    const peers = activePeers.filter((p) => p.ret_corr !== null && p.attn_pct !== null);
    if (!peers.length) return {};
    return {
      backgroundColor: "#0D1017",
      animationDurationUpdate: 240,
      animationEasingUpdate: "cubicOut",
      grid: { left: 48, right: 20, top: 18, bottom: 34 },
      tooltip: {
        backgroundColor: "#0F1420",
        borderColor: "#2C374F",
        textStyle: { color: "#E6EDF7", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
        formatter: (p: unknown) => {
          const item = (p as { data?: { meta?: PeerInfluenceItem } }).data?.meta;
          if (!item) return "";
          return `<b>${item.ticker}</b> (${item.sector})<br/>Corr: <b>${fmt(item.ret_corr, 2)}</b> · Attn: <b>${fmt(item.attn_pct, 2, "%")}</b><br/>Signed: ${fmt(item.signed_infl, 4)}`;
        },
      },
      xAxis: {
        type: "value",
        name: "Ret Corr",
        nameLocation: "middle",
        nameGap: 20,
        nameTextStyle: { color: "#8492A6", fontSize: 9 },
        min: -1,
        max: 1,
        splitLine: { lineStyle: { color: "#171D2B" } },
        axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 9 },
      },
      yAxis: {
        type: "value",
        name: "Attn %",
        nameLocation: "middle",
        nameGap: 32,
        nameTextStyle: { color: "#8492A6", fontSize: 9 },
        splitLine: { lineStyle: { color: "#171D2B" } },
        axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 9 },
      },
      series: [
        {
          type: "scatter",
          symbolSize: 11,
          label: { show: true, position: "right", formatter: "{b}", color: "#CBD5E1", fontSize: 9, fontFamily: '"JetBrains Mono", monospace' },
          data: peers.map((p) => ({
            name: p.ticker,
            value: [p.ret_corr, p.attn_pct],
            meta: p,
            itemStyle: { color: (p.signed_infl ?? 0) >= 0 ? "#10B981" : "#EF4444" },
          })),
        },
      ],
    };
  }, [activePeers]);

  // 5. Sector Share Breakdown
  const sectorOpt: EChartsCoreOption = useMemo(() => {
    const secs = (data?.sectors ?? []).slice(0, 12).reverse();
    if (!secs.length) return {};
    return {
      backgroundColor: "#0D1017",
      grid: { left: 116, right: 22, top: 12, bottom: 24 },
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "shadow" },
        backgroundColor: "#0F1420",
        borderColor: "#2C374F",
        textStyle: { color: "#E6EDF7", fontFamily: '"JetBrains Mono", monospace', fontSize: 10 },
      },
      xAxis: {
        type: "value",
        splitLine: { lineStyle: { color: "#171D2B" } },
        axisLabel: { color: "#8492A6", fontFamily: '"JetBrains Mono", monospace', fontSize: 9, formatter: "{value}%" },
      },
      yAxis: {
        type: "category",
        data: secs.map((s) => s.sector.split("_")[0]),
        axisLine: { lineStyle: { color: "#222938" } },
        axisLabel: { color: "#CBD5E1", fontFamily: '"JetBrains Mono", monospace', fontSize: 9 },
      },
      series: [
        {
          name: "Attn Share %",
          type: "bar",
          data: secs.map((s) => ({
            value: s.share_pct ?? 0,
            itemStyle: { color: s.is_target_sector ? "#38BDF8" : "#475569" },
          })),
        },
      ],
    };
  }, [activePeers]);

  const sortedPeers = useMemo(() => {
    const list = [...(framePeers ?? activePeers)];
    list.sort((a, b) => Math.abs(b[sortCol] ?? 0) - Math.abs(a[sortCol] ?? 0));
    return list;
  }, [framePeers, activePeers, sortCol]);

  const regimeKeys = data?.regime_keys ?? Object.keys(REGIME_LABELS);

  return (
    <div className="flex flex-col gap-2.5">
      {/* Compact Grouped Control Bar */}
      <div className="term-panel px-2.5 py-1.5 flex flex-wrap items-center justify-between gap-2 font-mono-num text-[11px]">
        {/* Group 1: Target Selector */}
        <div className="flex flex-wrap items-center gap-1.5">
          <div className="relative w-44">
            <Search className="pointer-events-none absolute left-2 top-1/2 h-3 w-3 -translate-y-1/2 text-slate-500" />
            <input
              ref={searchInputRef}
              value={q}
              onFocus={() => setOpenQ(true)}
              onClick={() => setOpenQ(true)}
              onBlur={() => setTimeout(() => setOpenQ(false), 160)}
              onChange={(e) => {
                setQ(e.target.value);
                setOpenQ(true);
              }}
              placeholder={`${data?.target.ticker ?? securityId} (change...)`}
              className="term-input h-6 w-full pl-6 pr-2 text-[10px]"
            />
            {openQ && hits.length > 0 && (
              <div className="absolute left-0 top-7 z-40 w-64 max-h-56 overflow-y-auto rounded border border-[#2A3347] bg-[#121620] shadow-xl">
                {hits.map((it) => (
                  <button
                    key={it.security_id}
                    onMouseDown={(e) => {
                      e.preventDefault();
                      onSelectStockId(it.security_id);
                      setQ("");
                      setOpenQ(false);
                      searchInputRef.current?.blur();
                    }}
                    className="flex w-full items-center justify-between px-2 py-1 text-left text-[10px] hover:bg-[#1B2233]"
                  >
                    <span className="text-sky-300 font-semibold">{it.ticker}</span>
                    <span className="truncate text-slate-400 mx-2">{it.comnam}</span>
                    <span className="text-slate-500">#{it.security_id}</span>
                  </button>
                ))}
              </div>
            )}
          </div>
          <button
            onClick={() => onOpenStock(securityId)}
            title="Open target stock in Stock Explorer"
            className="inline-flex h-6 items-center gap-0.5 rounded-[3px] border border-[#242C3D] bg-[#0C0F16] px-2 text-[10px] text-slate-300 hover:border-sky-400/60 hover:text-sky-300"
          >
            {data?.target.ticker ?? `#${securityId}`} <ArrowUpRight className="h-3 w-3" />
          </button>
          {data?.kpis && (
            <div className="hidden xl:flex items-center gap-2.5 ml-1 text-[10px] text-slate-400">
              <span title="Mean Layer-2 Self-Attention">Self <b className="text-violet-300">{fmt(data.kpis.mean_self_attn_pct, 1, "%")}</b></span>
              <span title="Mean Attention Entropy">H <b className="text-slate-200">{fmt(data.kpis.mean_entropy, 2)}</b></span>
              <span title="Attention Share from Target's Own Sector">SameSec <b className="text-sky-300">{fmt(data.kpis.same_sector_share_pct, 0, "%")}</b></span>
              <span title="Top-3 Peer Concentration">Top3 <b className="text-emerald-300">{fmt(data.kpis.top3_share_pct, 0, "%")}</b></span>
            </div>
          )}
        </div>

        {/* Group 2: Window, Regime, Top-K & Metric */}
        <div className="flex flex-wrap items-center gap-1.5">
          <button
            onClick={() => setHideHubs((v) => !v)}
            title={
              hideHubs && data?.hidden_hubs?.length
                ? `Hiding Top-20 Market Hubs: ${data.hidden_hubs.slice(0, 12).join(", ")}${data.hidden_hubs.length > 12 ? "…" : ""}`
                : "Hide Top-20 global attention-sink hubs to reveal stock-specific residual peers"
            }
            className={`h-6 px-2 rounded-[3px] border text-[10px] transition-colors ${
              hideHubs
                ? "border-amber-400/60 bg-amber-500/20 text-amber-200 font-semibold"
                : "border-[#242C3D] bg-[#0A0D13] text-slate-400 hover:text-slate-200"
            }`}
          >
            {hideHubs ? "Hubs Hidden" : "Hide Hubs"}
          </button>

          <div className="inline-flex rounded-[3px] border border-[#242C3D] bg-[#0A0D13] p-0.5">
            {(
              [
                [63, "63d"],
                [126, "126d"],
                [252, "252d"],
                [0, "All"],
              ] as const
            ).map(([d, lbl]) => (
              <button
                key={lbl}
                onClick={() => setWinDays(d)}
                className={`h-5 px-1.5 rounded-[2px] text-[10px] ${
                  winDays === d ? "bg-sky-500/25 text-sky-300 font-semibold" : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>

          <select
            value={regime}
            onChange={(e) => setRegime(e.target.value)}
            title="Causal regime / era filter"
            className="term-input h-6 px-1.5 text-[10px] max-w-[130px] truncate"
          >
            {regimeKeys.map((rk) => (
              <option key={rk} value={rk}>
                {REGIME_LABELS[rk] ?? rk}
              </option>
            ))}
          </select>

          <label
            title="Top-K peers (3–20)"
            className="inline-flex h-6 items-center gap-1.5 rounded-[3px] border border-[#242C3D] bg-[#0C0F16] px-2 font-mono-num text-[10px] text-slate-300"
          >
            <span className="text-slate-500">Top</span>
            <input
              type="range"
              min={3}
              max={20}
              step={1}
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="w-16 h-1 accent-sky-400 cursor-pointer"
            />
            <span className="w-4 text-right text-sky-300 font-semibold">{topK}</span>
          </label>

          <button
            onClick={() => setHideHubs((v) => !v)}
            title={
              hideHubs && data?.hidden_hubs?.length
                ? `Hiding Top-20 Market Hubs: ${data.hidden_hubs.slice(0, 12).join(", ")}${data.hidden_hubs.length > 12 ? "…" : ""}`
                : "Hide Top-20 global attention-sink hubs to reveal stock-specific residual peers"
            }
            className={`h-6 px-2 rounded-[3px] border text-[10px] transition-colors ${
              hideHubs
                ? "border-amber-400/60 bg-amber-500/20 text-amber-200 font-semibold"
                : "border-[#242C3D] bg-[#0A0D13] text-slate-400 hover:text-slate-200"
            }`}
          >
            {hideHubs ? "Hubs Hidden" : "Hide Hubs"}
          </button>

          <div className="inline-flex rounded-[3px] border border-[#242C3D] bg-[#0A0D13] p-0.5">
            {(
              [
                ["attn", "Attn"],
                ["infl", "Signed"],
              ] as const
            ).map(([m, lbl]) => (
              <button
                key={m}
                onClick={() => setMetric(m)}
                className={`h-5 px-2 rounded-[2px] text-[10px] ${
                  metric === m ? "bg-emerald-500/20 text-emerald-300 font-semibold" : "text-slate-400 hover:text-slate-200"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>
      </div>

      {err && <div className="term-panel p-3 font-mono-num text-xs text-rose-400">{err}</div>}
      {loading && (
        <div className="term-panel p-6 text-center font-mono-num text-sm text-sky-300">⟳</div>
      )}

      {/* Graceful Empty State when v27_refined peer outputs aren't generated yet */}
      {!loading && data && (!data.available || data.empty) && (
        <div className="term-panel p-6 flex flex-col items-center justify-center gap-2.5 text-center font-mono-num">
          <Network className="h-7 w-7 text-slate-500" />
          <div className="text-xs font-semibold text-slate-200">
            {!data.available
              ? `No peer attention in ${data.source} / ${data.role}`
              : `No observations for ${data.target.ticker} in ${regime}`}
          </div>
          {!data.available && (
            <div className="text-[11px] text-slate-400 space-y-1">
              <div>
                Expected: <code className="text-sky-300">{data.expected_path}</code>
              </div>
              <div>
                Generate via: <code className="text-emerald-300">{data.notebook_path}</code>
              </div>
            </div>
          )}
          {data.peer_sources.length > 0 && (
            <div className="flex items-center gap-1.5 pt-1">
              {data.peer_sources.map((ps) => (
                <button
                  key={ps}
                  onClick={() => onSwitchSource(ps)}
                  className="h-6 px-2.5 rounded-[3px] border border-sky-400/60 bg-sky-500/20 text-[10px] text-sky-200 hover:bg-sky-500/30"
                >
                  Switch SRC → {ps}
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Main Visuals (when available & non-empty) */}
      {!loading && data?.available && !data.empty && (
        <>
          {/* Row 1: Synced Target Timeline + Top-K Peer Influence Heatmap */}
          <div className="term-panel p-2.5">
            <PanelHeader
              title={`${data.target.ticker} · Peer Influence (${data.n_days}d · ${data.bucket_freq})`}
              hint="Top: Target Pred Rank%, Ret%, Self-Attn% & Bear shading (click any date to scrub 3D constellation). Bottom: Heatmap or Stacked Stream of Top-K peers."
              right={
                <div className="inline-flex rounded-[3px] border border-[#242C3D] bg-[#0A0D13] p-0.5 text-[10px]">
                  <button
                    onClick={() => setTopChartMode("heatmap")}
                    className={`h-5 px-2 rounded-[2px] ${topChartMode === "heatmap" ? "bg-sky-500/25 text-sky-300 font-semibold" : "text-slate-400"}`}
                  >
                    Heatmap
                  </button>
                  <button
                    onClick={() => setTopChartMode("stream")}
                    className={`h-5 px-2 rounded-[2px] ${topChartMode === "stream" ? "bg-sky-500/25 text-sky-300 font-semibold" : "text-slate-400"}`}
                  >
                    Stream
                  </button>
                </div>
              }
            />
            <EChartBox
              option={syncedOpt}
              height={500}
              hideUnmatchedOnVisualMapHover={topChartMode === "heatmap"}
              onChartClick={(p) => {
                if (p.seriesType === "heatmap" && Array.isArray(p.value) && slicedHeatmap) {
                  const pi = Number((p.value as number[])[1]);
                  const pid = slicedHeatmap.peer_ids[pi];
                  if (pid) onSelectStockId(pid);
                } else if (typeof p.dataIndex === "number" && totalBuckets > 0) {
                  setIsPlaying(false);
                  setTimeIdx(Math.max(0, Math.min(totalBuckets - 1, p.dataIndex)));
                }
              }}
            />
          </div>

          {/* Row 2: Ego-Network / Pos-Neg + Peer Table / Corr-vs-Attn / Sectors */}
          <div className="grid grid-cols-12 gap-3">
            <div className="col-span-12 lg:col-span-5 term-panel p-2.5">
              <PanelHeader
                title={leftTab === "network" ? "3D Sector Constellation" : "Pos vs Neg"}
                hint="3D constellation clustering peers into glowing sector nebulae around the target star. Drag to orbit, hover star for stats, click star to pivot."
                right={
                  <div className="inline-flex rounded-[3px] border border-[#242C3D] bg-[#0A0D13] p-0.5 text-[10px]">
                    <button
                      onClick={() => setLeftTab("network")}
                      className={`h-5 px-2 rounded-[2px] ${leftTab === "network" ? "bg-sky-500/25 text-sky-300 font-semibold" : "text-slate-400"}`}
                    >
                      3D Nebula
                    </button>
                    <button
                      onClick={() => setLeftTab("posneg")}
                      className={`h-5 px-2 rounded-[2px] ${leftTab === "posneg" ? "bg-sky-500/25 text-sky-300 font-semibold" : "text-slate-400"}`}
                    >
                      Pos/Neg
                    </button>
                  </div>
                }
              />
              {leftTab === "network" ? (
                <div className="space-y-1.5">
                  {totalBuckets > 1 && (
                    <div className="flex items-center gap-1.5 rounded-[3px] border border-[#1E2534] bg-[#0A0D13] px-2 py-1 font-mono-num text-[10px]">
                      <button
                        onClick={() => {
                          setIsPlaying(false);
                          setTimeIdx(null);
                        }}
                        className={`h-5 px-1.5 rounded-[2px] border ${
                          timeIdx === null
                            ? "border-sky-500/50 bg-sky-500/20 text-sky-300 font-semibold"
                            : "border-[#242C3D] text-slate-400 hover:text-slate-200"
                        }`}
                      >
                        Avg
                      </button>
                      <button
                        onClick={() => {
                          if (!isPlaying && timeIdx === null) setTimeIdx(0);
                          setIsPlaying((v) => !v);
                        }}
                        title={isPlaying ? "Pause time playback" : "Play peer evolution over time"}
                        className={`inline-flex h-5 w-6 items-center justify-center rounded-[2px] border ${
                          isPlaying
                            ? "border-emerald-500/50 bg-emerald-500/20 text-emerald-300"
                            : "border-[#242C3D] text-slate-300 hover:text-sky-300"
                        }`}
                      >
                        {isPlaying ? <Pause className="h-3 w-3" /> : <Play className="h-3 w-3" />}
                      </button>
                      <input
                        type="range"
                        min={0}
                        max={totalBuckets - 1}
                        step={1}
                        value={timeIdx ?? totalBuckets - 1}
                        onChange={(e) => {
                          setIsPlaying(false);
                          setTimeIdx(Number(e.target.value));
                        }}
                        className="h-1 flex-1 accent-sky-400 cursor-pointer"
                      />
                      <button
                        onClick={() => setPlaySpeed((s) => (s === 1 ? 2 : 1))}
                        title="Playback speed"
                        className="h-5 px-1.5 rounded-[2px] border border-[#242C3D] text-slate-400 hover:text-slate-200"
                      >
                        {playSpeed}x
                      </button>
                      <span className="w-[74px] text-right text-sky-300 font-semibold">
                        {activeFrameDate ?? "AVG"}
                      </span>
                    </div>
                  )}
                  <PeerConstellation3D
                    target={data.target}
                    peers={data.peers ?? []}
                    activeCount={topK}
                    framePeers={framePeers}
                    frameLabel={activeFrameDate ?? "AVG"}
                    sectors={data.sectors ?? []}
                    height={406}
                    onSelectPeer={onSelectStockId}
                  />
                </div>
              ) : (
                <EChartBox
                  option={posNegOpt}
                  height={440}
                  onChartClick={(p) => {
                    const pid = (p.data as { peer_id?: number } | undefined)?.peer_id;
                    if (pid) onSelectStockId(pid);
                  }}
                />
              )}
            </div>

            <div className="col-span-12 lg:col-span-7 term-panel p-2.5">
              <PanelHeader
                title={
                  rightTab === "table"
                    ? activeFrameDate
                      ? `Top Peers · ${activeFrameDate}`
                      : "Top Peers"
                    : rightTab === "scatter"
                      ? "Corr vs Attn"
                      : "Sectors"
                }
                hint="Peer breakdown table, realized return correlation vs attention scatter, or 12-sector attention share."
                right={
                  <div className="inline-flex rounded-[3px] border border-[#242C3D] bg-[#0A0D13] p-0.5 text-[10px]">
                    {(
                      [
                        ["table", "Peers"],
                        ["scatter", "Corr"],
                        ["sectors", "Sectors"],
                      ] as const
                    ).map(([id, lbl]) => (
                      <button
                        key={id}
                        onClick={() => setRightTab(id)}
                        className={`h-5 px-2 rounded-[2px] ${rightTab === id ? "bg-sky-500/25 text-sky-300 font-semibold" : "text-slate-400"}`}
                      >
                        {lbl}
                      </button>
                    ))}
                  </div>
                }
              />

              {rightTab === "table" && (
                <div className="max-h-[410px] overflow-y-auto">
                  <table className="w-full border-collapse font-mono-num text-[11px]">
                    <thead className="sticky top-0 bg-[#10141E] text-[10px] uppercase text-slate-400 border-b border-[#222938]">
                      <tr>
                        <th className="px-2 py-1 text-left">Peer</th>
                        <th className="px-1.5 py-1 text-left">Sec</th>
                        <th onClick={() => setSortCol("attn_pct")} className="px-1.5 py-1 text-right cursor-pointer hover:text-sky-300">Attn%</th>
                        <th onClick={() => setSortCol("signed_infl")} className="px-1.5 py-1 text-right cursor-pointer hover:text-sky-300">Signed Δ</th>
                        <th onClick={() => setSortCol("ret_corr")} className="px-1.5 py-1 text-right cursor-pointer hover:text-sky-300">Corr</th>
                        <th onClick={() => setSortCol("active_days_pct")} className="px-1.5 py-1 text-right cursor-pointer hover:text-sky-300">Days%</th>
                        <th className="px-1 py-1"></th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#1A202E]">
                      {sortedPeers.map((p) => (
                        <tr
                          key={p.peer_id}
                          onClick={() => onSelectStockId(p.peer_id)}
                          title={`${p.comnam} · Click to pivot target`}
                          className="cursor-pointer hover:bg-[#161C28]"
                        >
                          <td className="px-2 py-1 font-semibold text-slate-100 whitespace-nowrap">
                            {p.ticker}
                            {p.same_sector && <span className="ml-1 text-[9px] text-sky-400">●</span>}
                          </td>
                          <td className="px-1.5 py-1 text-[10px] text-slate-400">{p.sector.split("_")[0]}</td>
                          <td className="px-1.5 py-1 text-right text-sky-300">{fmt(p.attn_pct, 2, "%")}</td>
                          <td className={`px-1.5 py-1 text-right ${(p.signed_infl ?? 0) >= 0 ? "text-emerald-400" : "text-rose-400"}`}>
                            {(p.signed_infl ?? 0) >= 0 ? "+" : ""}
                            {fmt(p.signed_infl, 4)}
                          </td>
                          <td className="px-1.5 py-1 text-right text-slate-300">{fmt(p.ret_corr, 2)}</td>
                          <td className="px-1.5 py-1 text-right text-slate-400">{fmt(p.active_days_pct, 0, "%")}</td>
                          <td className="px-1 py-1 text-right">
                            <button
                              onClick={(e) => {
                                e.stopPropagation();
                                onOpenStock(p.peer_id);
                              }}
                              title="Open in Stock Explorer"
                              className="text-slate-500 hover:text-sky-300"
                            >
                              <ArrowUpRight className="h-3 w-3" />
                            </button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {rightTab === "scatter" && (
                <EChartBox
                  option={scatterOpt}
                  height={410}
                  onChartClick={(p) => {
                    const meta = (p.data as { meta?: PeerInfluenceItem } | undefined)?.meta;
                    if (meta?.peer_id) onSelectStockId(meta.peer_id);
                  }}
                />
              )}

              {rightTab === "sectors" && <EChartBox option={sectorOpt} height={410} />}
            </div>
          </div>
        </>
      )}
    </div>
  );
}
