import type {
  Box3DResponse,
  GateAlphaResponse,
  LabTimeseriesResponse,
  LeaderboardRow,
  PeerInfluenceResponse,
  PlaygroundCatalogResponse,
  PlaygroundRequestPayload,
  PlaygroundResponse,
  RankPathResponse,
  RiskAttributionResponse,
  SandboxRequestPayload,
  SandboxResponse,
  SignalDiagnosticsResponse,
  SleevesTranchesResponse,
  SourceInfo,
  StockChartResponse,
  StockSearchItem,
} from "./types";

const cache = new Map<string, unknown>();

async function getJson<T>(url: string, signal?: AbortSignal, useCache = true): Promise<T> {
  if (useCache && cache.has(url)) {
    return cache.get(url) as T;
  }
  const res = await fetch(url, { signal });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`HTTP ${res.status}: ${text.slice(0, 200)}`);
  }
  const data = (await res.json()) as T;
  if (useCache) {
    if (cache.size > 60) {
      const oldest = cache.keys().next().value;
      if (oldest) cache.delete(oldest);
    }
    cache.set(url, data);
  }
  return data;
}

function qs(params: Record<string, string | number | boolean | undefined | null>): string {
  const sp = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== "") sp.set(k, String(v));
  }
  return sp.toString();
}

export const api = {
  sources: (signal?: AbortSignal) => getJson<{ sources: SourceInfo[] }>("/api/sources", signal),

  searchStocks: (q: string, limit = 30, signal?: AbortSignal) =>
    getJson<{ items: StockSearchItem[] }>(`/api/stocks/search?${qs({ q, limit })}`, signal),

  stockChart: (
    securityId: number,
    opts: { source?: string; role?: string; sleeve?: string; start?: string; end?: string; adjusted?: boolean },
    signal?: AbortSignal,
  ) => getJson<StockChartResponse>(`/api/stocks/${securityId}/chart?${qs(opts)}`, signal),

  leaderboard: (source: string, signal?: AbortSignal) =>
    getJson<{ source: string; rows: LeaderboardRow[] }>(`/api/lab/leaderboard?${qs({ source })}`, signal),

  labTimeseries: (
    opts: { source: string; sleeve: string; role: string; window: string },
    signal?: AbortSignal,
  ) => getJson<LabTimeseriesResponse>(`/api/lab/timeseries?${qs(opts)}`, signal),

  rankPaths: (
    opts: {
      source: string;
      role: string;
      sleeve?: string;
      start?: string;
      end?: string;
      days?: number;
      mode?: string;
      top_k?: number;
      bot_k?: number;
      ids?: string;
    },
    signal?: AbortSignal,
  ) => getJson<RankPathResponse>(`/api/rankings/paths?${qs(opts)}`, signal),

  box3d: (
    opts: {
      source: string;
      role: string;
      sleeve?: string;
      date?: string;
      top_k?: number;
      bot_k?: number;
      lookback?: number;
      horizon?: number;
      pin_ids?: string;
      exclude_ids?: string;
      custom_only?: boolean;
    },
    signal?: AbortSignal,
  ) => getJson<Box3DResponse>(`/api/box3d?${qs(opts)}`, signal),

  sleevesTranches: (source: string, role: string, signal?: AbortSignal) =>
    getJson<SleevesTranchesResponse>(`/api/sleeves/tranches?${qs({ source, role })}`, signal),

  signalDiagnostics: (source: string, role: string, signal?: AbortSignal) =>
    getJson<SignalDiagnosticsResponse>(`/api/diagnostics/signal?${qs({ source, role })}`, signal),

  gateAlpha: (source: string, role: string, signal?: AbortSignal) =>
    getJson<GateAlphaResponse>(`/api/diagnostics/gate-alpha?${qs({ source, role, compare_roles: true })}`, signal),

  peerInfluence: (
    opts: {
      source: string;
      role: string;
      security_id: number;
      days?: number;
      start?: string;
      end?: string;
      regime?: string;
      top_k?: number;
      hide_hubs?: boolean;
      hub_top_n?: number;
    },
    signal?: AbortSignal,
  ) => getJson<PeerInfluenceResponse>(`/api/diagnostics/peer-influence?${qs(opts)}`, signal),

  riskAttribution: (source: string, signal?: AbortSignal) =>
    getJson<RiskAttributionResponse>(`/api/attribution/risk?${qs({ source })}`, signal),

  runSandbox: async (payload: SandboxRequestPayload, signal?: AbortSignal): Promise<SandboxResponse> => {
    const res = await fetch("/api/sandbox/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
    if (!res.ok) {
      const text = await res.text();
      throw new Error(`HTTP ${res.status}: ${text.slice(0, 200)}`);
    }
    return (await res.json()) as SandboxResponse;
  },

  playgroundCatalog: (signal?: AbortSignal) =>
    getJson<PlaygroundCatalogResponse>("/api/playground/catalog", signal),

  runPlayground: async (payload: PlaygroundRequestPayload, signal?: AbortSignal): Promise<PlaygroundResponse> => {
    const res = await fetch("/api/playground/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
    if (!res.ok) {
      const text = await res.text();
      throw new Error(`HTTP ${res.status}: ${text.slice(0, 200)}`);
    }
    return (await res.json()) as PlaygroundResponse;
  },
};

export function fmt(v: number | null | undefined, digits = 2, suffix = ""): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return `${v.toFixed(digits)}${suffix}`;
}
