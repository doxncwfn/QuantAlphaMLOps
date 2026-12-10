export type TabId = "market" | "signals" | "risk" | "lab";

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
  has_peer_influence?: boolean;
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
  nav_gross_whatif?: Array<number | null>;
  dd_baseline: Array<number | null>;
  dd_whatif: Array<number | null>;
  dd_gross_whatif?: Array<number | null>;
  sharpe_baseline: Array<number | null>;
  sharpe_whatif: Array<number | null>;
  sharpe_gross_whatif?: Array<number | null>;
  turn_baseline?: Array<number | null>;
  turn_whatif?: Array<number | null>;
  turn_whatif_roll21?: Array<number | null>;
}

// --- Strategy Playground Types ---

export interface ScoreRoleWeight {
  source: string;
  role: string;
  weight: number;
}

export type PlaygroundRule = "rank_RAW" | "top10_RAW" | "top10_Buf10_20" | "top10_HOLD5";

export interface PlaygroundMemberSpec {
  id: string;
  label?: string;
  kind: "weight_sleeve" | "rule_sleeve" | "score_blend";
  source: string;
  sleeve?: string;
  role?: string;
  rule?: PlaygroundRule;
  top_q?: number;
  buf_exit_q?: number;
  hold_days?: number;
  norm?: "rank" | "zscore";
  blend_roles?: ScoreRoleWeight[];
  static_weight?: number;
}

export type AllocMethod =
  | "static_ew"
  | "static_custom"
  | "inv_vol"
  | "erc"
  | "min_var"
  | "max_sharpe"
  | "mean_cvar"
  | "reg_ret_risk";

export interface AllocationSpec {
  method: AllocMethod;
  cov_estimator?: "ledoit_wolf" | "corr_shrink";
  window_mode?: "expanding" | "rolling";
  roll_window?: number;
  rebal_freq?: number;
  warmup?: number;
  purge?: number;
  w_max?: number;
  ema_alpha?: number;
  hyst_tau?: number;
  l2_reg?: number;
}

export interface OverlaySpec {
  exec_mode: "none" | "l1_band" | "partial_rebal" | "turnover_throttle";
  band_bps?: number;
  partial_gamma?: number;
  max_daily_1way_pct?: number;
  max_single_w_pct?: number;
  max_gross?: number;
  vol_target_enabled?: boolean;
  target_vol_pct?: number;
  dd_brake_enabled?: boolean;
  dd_start_pct?: number;
}

export interface PlaygroundRequestPayload {
  name: string;
  base_source: string;
  members: PlaygroundMemberSpec[];
  allocation: AllocationSpec;
  overlay: OverlaySpec;
  cost_bps: number;
  impact_eta?: number;
  book_size?: number;
  borrow_ann?: number;
  use_impact?: boolean;
  oos_only: boolean;
}

export interface PlaygroundPreset {
  id: string;
  name: string;
  description: string;
  payload: PlaygroundRequestPayload;
}

export interface PlaygroundCatalogResponse {
  sources: SourceInfo[];
  rules: PlaygroundRule[];
  allocators: Array<{ id: AllocMethod; label: string }>;
  presets: PlaygroundPreset[];
}

export interface PlaygroundKpis {
  gross_sharpe: number | null;
  net2_sharpe: number | null;
  net5_sharpe: number | null;
  net_custom_sharpe: number | null;
  allin_sharpe: number | null;
  cagr_pct: number | null;
  ann_vol_pct: number | null;
  mdd_pct: number | null;
  daily_1way_pct: number | null;
  breakeven_bps: number | null;
  eff_n: number | null;
  diversification_ratio?: number | null;
}

export interface PlaygroundResponse {
  name: string;
  allocator: AllocMethod;
  cost_bps: number;
  oos_only: boolean;
  warmup_skipped: number;
  kpis: PlaygroundKpis;
  ew_kpis: PlaygroundKpis;
  best_constituent: {
    id: string;
    label: string;
    net_sharpe: number | null;
  };
  netting: {
    unnetted_1way_pct: number | null;
    netted_1way_pct: number | null;
    netting_savings_pct: number | null;
    bps_saved_ann: number | null;
  };
  dates: string[];
  nav_ens: Array<number | null>;
  nav_gross?: Array<number | null>;
  nav_ew: Array<number | null>;
  nav_best: Array<number | null>;
  dd_ens: Array<number | null>;
  dd_gross?: Array<number | null>;
  dd_ew: Array<number | null>;
  sharpe63_ens: Array<number | null>;
  sharpe63_gross?: Array<number | null>;
  sharpe63_ew: Array<number | null>;
  turn_netted?: Array<number | null>;
  turn_unnetted?: Array<number | null>;
  turn_netted_roll21?: Array<number | null>;
  turn_unnetted_roll21?: Array<number | null>;
  schedule: {
    dates: string[];
    labels: string[];
    series: Record<string, Array<number | null>>;
  };
  netting_weekly: {
    dates: string[];
    unnetted: Array<number | null>;
    netted: Array<number | null>;
  };
  constituents: Array<{
    id: string;
    label: string;
    kind: string;
    source: string;
    mean_alloc_pct: number | null;
    net_sharpe: number | null;
    allin_sharpe: number | null;
    mdd_pct: number | null;
    daily_1way_pct: number | null;
    corr_to_ens: number | null;
  }>;
  corr_matrix: {
    labels: string[];
    values: Array<[number, number, number]>;
  };
}

// --- Cross-Sectional Attention / Peer Influence Types ---

export interface PeerInfluenceItem {
  peer_id: number;
  ticker: string;
  comnam: string;
  sector: string;
  same_sector: boolean;
  attn_pct: number | null;
  attn_l2_pct: number | null;
  signed_infl: number | null;
  abs_infl: number | null;
  active_days_pct: number | null;
  ret_corr: number | null;
}

export interface PeerInfluenceSector {
  sector: string;
  share_pct: number | null;
  signed_infl: number | null;
  n_peers: number;
  is_target_sector: boolean;
}

export interface PeerInfluenceResponse {
  available: boolean;
  empty?: boolean;
  source: string;
  role: string;
  regime?: string;
  hide_hubs?: boolean;
  hidden_hubs?: string[];
  n_days?: number;
  bucket_freq?: string;
  date_min?: string;
  date_max?: string;
  expected_path?: string;
  notebook_path?: string;
  reason?: string;
  peer_sources: string[];
  regime_keys: string[];
  target: {
    security_id: number;
    ticker: string;
    comnam: string;
    sector: string;
  };
  kpis?: {
    mean_self_attn_pct: number | null;
    mean_entropy: number | null;
    same_sector_share_pct: number | null;
    top3_share_pct: number | null;
  };
  timeline?: {
    dates: string[];
    pred_pct: Array<number | null>;
    pred_rank: Array<number | null>;
    ret1d_pct: Array<number | null>;
    self_attn: Array<number | null>;
    entropy: Array<number | null>;
    bear_spans: Array<[string, string]>;
  };
  heatmap?: {
    dates: string[];
    peer_ids: number[];
    peers: string[];
    attn_values: Array<[number, number, number]>;
    infl_values: Array<[number, number, number]>;
  };
  bucket_peers?: Array<Array<[number, number, number]>>;
  peer_catalog?: Record<
    string,
    {
      peer_id: number;
      ticker: string;
      comnam: string;
      sector: string;
      same_sector: boolean;
      ret_corr: number | null;
    }
  >;
  peers?: PeerInfluenceItem[];
  pos_peers?: PeerInfluenceItem[];
  neg_peers?: PeerInfluenceItem[];
  sectors?: PeerInfluenceSector[];
}
