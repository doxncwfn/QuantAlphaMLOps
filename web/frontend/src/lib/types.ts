export type TabId =
  | "stock"
  | "lab"
  | "rankings"
  | "box3d"
  | "signal_gate"
  | "attribution"
  | "sleeves"
  | "sandbox";

export interface SleeveMeta {
  name: string;
  group: string;
  has_weights: boolean;
  oos_selected: boolean;
  oos_tuned: boolean;
  oos_reason: string | null;
}

export interface SourceInfo {
  id: string;
  label: string;
  kind: string;
  roles: string[];
  sleeves: SleeveMeta[];
}

export interface StockSearchItem {
  security_id: number;
  ticker: string;
  comnam: string;
  sector: string;
  tickers_all: string;
  min_date: string;
  max_date: string;
  n_days: number;
}

export interface StockBar {
  time: string;
  open: number | null;
  high: number | null;
  low: number | null;
  close: number | null;
  volume: number | null;
  sma5: number | null;
  sma20: number | null;
  sma60: number | null;
  score: number | null;
  rank_pct: number | null;
  weight_pct: number | null;
}

export interface StockChartResponse {
  meta: StockSearchItem;
  ticker_history: Array<{
    valid_from: string | null;
    valid_to: string | null;
    ticker: string | null;
    comnam: string | null;
    sector: string;
  }>;
  adjusted: boolean;
  stats: {
    n_bars: number;
    last_close: number | null;
    period_return_pct: number | null;
    ann_vol_pct: number | null;
    adv20_musd: number | null;
    mean_rank_pct: number | null;
    top10_days: number;
    bot10_days: number;
  };
  bars: StockBar[];
}

export interface LeaderboardRow {
  strategy: string;
  group: string;
  has_weights: boolean;
  oos_selected: boolean;
  oos_tuned: boolean;
  goal_pass: boolean | null;
  gross_sharpe: number | null;
  net2_sharpe: number | null;
  net5_sharpe: number | null;
  allin5_sharpe: number | null;
  hac5_sharpe: number | null;
  cagr5_pct: number | null;
  mdd5_pct: number | null;
  daily_1way_pct: number | null;
  breakeven_bps: number | null;
  ff6_alpha_t: number | null;
}

export interface LabTimeseriesResponse {
  source: string;
  sleeve: string;
  role: string;
  window: string;
  oos_selected: boolean;
  oos_tuned: boolean;
  oos_reason: string | null;
  kpis: {
    gross_sharpe: number | null;
    net2_sharpe: number | null;
    net5_sharpe: number | null;
    allin5_sharpe: number | null;
    cagr5_pct: number | null;
    mdd5_pct: number | null;
    daily_1way_pct: number | null;
    breakeven_bps: number | null;
  };
  dates: string[];
  folds: string[];
  regimes: string[];
  nav_gross: Array<number | null>;
  nav_net2: Array<number | null>;
  nav_net5: Array<number | null>;
  nav_allin5: Array<number | null>;
  nav_mkt: Array<number | null>;
  sharpe_gross: Array<number | null>;
  sharpe_net5: Array<number | null>;
  daily_gross_bps: Array<number | null>;
  daily_net5_bps: Array<number | null>;
  dd_gross: Array<number | null>;
  dd_net5: Array<number | null>;
  ic_daily: Array<number | null>;
  ic_roll21: Array<number | null>;
  tail_ic: Array<number | null>;
  turn_1way: Array<number | null>;
  turn_roll21: Array<number | null>;
  eff_n: Array<number | null>;
  gross_exp: Array<number | null>;
}

export interface RankPathSeries {
  security_id: number;
  ticker: string;
  comnam: string;
  sector: string;
  leg: "long" | "short";
  pred_rank: Array<number | null>;
  real_rank: Array<number | null>;
  pred_pct: Array<number | null>;
  real_pct: Array<number | null>;
  score: Array<number | null>;
  ret1d_pct: Array<number | null>;
  weight_pct: Array<number | null>;
}

export interface RankPathResponse {
  source: string;
  role: string;
  anchor_date: string;
  date_min: string | null;
  date_max: string | null;
  dates: string[];
  n_universe: number[];
  series: RankPathSeries[];
}

export interface Box3DSlice {
  z_index: number;
  security_id: number;
  ticker: string;
  comnam: string;
  sector: string;
  leg: "long" | "short" | "pinned";
  pred_rank: number | null;
  real_rank: number | null;
  score: number | null;
  ret1d_pct: number | null;
  ret_horizon_pct: number | null;
  weight_pct: number | null;
  hit: boolean | null;
  base_close: number;
  candles: Array<[number, number, number, number, number]>; // [x_idx, o%, h%, l%, c%]
}

export interface Box3DResponse {
  source: string;
  role: string;
  resolved_date: string;
  prev_date: string | null;
  next_date: string | null;
  prev5_date?: string | null;
  next5_date?: string | null;
  date_min?: string;
  date_max?: string;
  date_index?: number;
  n_dates_total?: number;
  regime: string;
  n_universe: number;
  lookback: number;
  horizon: number;
  decision_x_index: number;
  box_dates: string[];
  y_bounds: [number, number];
  slices: Box3DSlice[];
}

export interface SleevesTranchesResponse {
  source: string;
  role: string;
  ladders: Record<
    string,
    Array<{
      step: string;
      block: string;
      strategy: string;
      gross_sh: number | null;
      net2_sh: number | null;
      net5_sh: number | null;
      allin5_sh: number | null;
      mdd5_pct: number | null;
      turn_1way_pct: number | null;
    }>
  >;
  schedules: Array<{
    name: string;
    dates: string[];
    constituents: string[];
    series: Record<string, Array<number | null>>;
    summary: Array<{
      constituent: string;
      mean_pct: number | null;
      min_pct: number | null;
      max_pct: number | null;
      std_pct: number | null;
    }>;
  }>;
  tranche_sweep: Array<{
    hold_days: number;
    label: string;
    gross_sharpe: number | null;
    net2_sharpe: number | null;
    net5_sharpe: number | null;
    allin5_sharpe: number | null;
    mdd5_pct: number | null;
    daily_1way_pct: number | null;
    turn_reduction_pct: number | null;
    eff_n: number | null;
  }>;
  matrices: Record<string, { labels: string[]; values: Array<[number, number, number]> }>;
  risk_contrib: Array<{
    candidate: string;
    net_sh2: number | null;
    risk_share_pct: number | null;
    mcr_pct: number | null;
    turn_1way_pct: number | null;
    max_dd_pct: number | null;
  }>;
}

export interface SignalDiagnosticsResponse {
  source: string;
  role: string;
  ic_summary: {
    mean_ic: number | null;
    icir_daily: number | null;
    icir_ann: number | null;
    hit_rate_pct: number | null;
    n_days: number;
  };
  deciles: Array<{
    decile: string;
    ann_ret_pct: number | null;
    ann_vol_pct: number | null;
    sharpe: number | null;
  }>;
  alpha_decay: Array<{
    lag: number;
    rank_ic: number | null;
    gross_sharpe: number | null;
    net2_sharpe: number | null;
    turnover_pct: number | null;
  }>;
  persistence: Array<Record<string, string | number | null>>;
}

export interface GateAlphaResponse {
  available: boolean;
  reason?: string;
  source?: string;
  role: string;
  clusters: string[];
  feature_clusters: Record<string, string[]>;
  features: string[];
  regime_keys: string[];
  regime_day_counts: Record<string, number>;
  regime_cluster_means: Record<string, Record<string, number | null>>;
  regime_feature_means: Record<string, Record<string, number | null>>;
  role_comparison: Record<string, Record<string, Record<string, number | null>>>;
  timeseries: {
    dates: string[];
    clusters: Record<string, Array<number | null>>;
    mkt_nav: Array<number | null>;
    vol20_ann: Array<number | null>;
    bear_spans: Array<[string, string]>;
    highvol_spans: Array<[string, string]>;
    crisis_spans: Array<[string, string, string]>;
  };
  heatmap: {
    dates: string[];
    features: string[];
    values: Array<[number, number, number]>;
  };
}

export interface RiskAttributionResponse {
  source: string;
  pareto: LeaderboardRow[];
  cost_grid: Array<Record<string, string | number | null>>;
  ff6: Array<{
    strategy: string;
    r2: number | null;
    alpha2_pct: number | null;
    alpha2_t: number | null;
    alpha5_pct: number | null;
    alpha5_t: number | null;
    MKT: number | null;
    SMB: number | null;
    HML: number | null;
    RMW: number | null;
    CMA: number | null;
    MOM: number | null;
  }>;
  sectors: Array<Record<string, string | number | null>>;
  folds: Array<Record<string, string | number | null>>;
}

export interface SandboxRequestPayload {
  source: string;
  mode: "sleeve_cost" | "signal_builder";
  sleeve?: string;
  role: string;
  cost_bps: number;
  impact_eta: number;
  book_size: number;
  borrow_ann: number;
  use_impact: boolean;
  top_q: number;
  ema_halflife: number;
  hold_days: number;
}

export interface SandboxKpis {
  gross_sharpe: number | null;
  net_sharpe: number | null;
  allin_sharpe: number | null;
  cagr_allin_pct: number | null;
  mdd_allin_pct: number | null;
  daily_1way_pct: number | null;
  breakeven_bps: number | null;
}

export interface SandboxResponse {
  mode: string;
  baseline_label: string;
  whatif_label: string;
  baseline_kpis: SandboxKpis;
  whatif_kpis: SandboxKpis;
  dates: string[];
  nav_baseline: Array<number | null>;
  nav_whatif: Array<number | null>;
  dd_baseline: Array<number | null>;
  dd_whatif: Array<number | null>;
  sharpe_baseline: Array<number | null>;
  sharpe_whatif: Array<number | null>;
}
