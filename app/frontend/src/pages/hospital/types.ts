export type HospitalTabId = 'real' | 'random' | 'simulate' | 'monitor' | 'how'

export const HOSPITAL_TABS: { id: HospitalTabId; label: string }[] = [
  { id: 'real', label: 'Real data' },
  { id: 'random', label: 'Random data' },
  { id: 'simulate', label: 'Simulate my hospital' },
  { id: 'monitor', label: 'Monitoring' },
  { id: 'how', label: 'How it works' },
]

export const DEFAULT_TAB: HospitalTabId = 'real'

export const isHospitalTab = (value: string | undefined): value is HospitalTabId =>
  HOSPITAL_TABS.some((tab) => tab.id === value)

// Section anchors that the header chips link to (rendered on the Real tab).
export const OUTPUT_SECTIONS: { id: string; label: string }[] = [
  { id: 'regression', label: 'Regression' },
  { id: 'classification', label: 'Classification' },
  { id: 'sure-unsure-wrong', label: 'Sure / Unsure / Wrong' },
  { id: 'worst-misses', label: 'Worst misses' },
  { id: 'charts', label: 'Charts + CSV' },
  { id: 'latency', label: 'Latency' },
  { id: 'drift', label: 'Drift + segments' },
  { id: 'champion', label: 'Champion / challenger' },
  { id: 'run-ids', label: 'Run IDs' },
]

// ---------------------------------------------------------------------------------------- lab API (B2)
export type Share = number | null

export type RegressionBlock = {
  n: number
  mae: number | null
  median_abs_error: number | null
  rmse: number | null
  r2: number | null
  bias: number | null
  within_5: Share
  within_10: Share
  mae_p50: number | null
  note: string | null
}

export type BinaryReport = {
  tp: number
  fp: number
  fn: number
  tn: number
  precision: Share
  recall: Share
  f1: Share
  threshold_min: number
  direction: 'at_least' | 'at_most'
}

export type PerClass = { class: string; precision: Share; recall: Share; f1: Share; support: number; predicted: number }

export type ClassificationBlock = {
  classes: string[]
  class_rules: Record<string, string>
  confusion_matrix: number[][]
  matrix_note: string
  per_class: PerClass[]
  macro_precision: Share
  macro_recall: Share
  macro_f1: Share
  macro_note: string
  accuracy: Share
  busy: BinaryReport
  quick: BinaryReport
}

export type BandCounts = {
  n: number
  sure: number
  unsure: number
  wrong: number
  sure_share: Share
  unsure_share: Share
  wrong_share: Share
}

export type SureUnsureWrong = {
  note: string
  rules: { sure: string; unsure: string; wrong: string }
  overall: BandCounts
  by_history_segment: { known_wing: BandCounts; new_wing: BandCounts; rule: string }
  by_actual_level: Record<string, BandCounts>
  by_evidence_strength: Record<string, BandCounts>
  evidence_note: string
}

export type WorstMiss = {
  record_id: string
  date: string
  wing: string
  department: string
  patients_ahead: number
  actual: number
  estimate: number
  error: number
}

export type DailyPoint = { date: string; actual: number; predicted: number; n: number }
export type ScatterPoint = { actual: number; estimate: number; wing: string }

export type PanelTable = {
  columns: string[]
  rows: (string | number | null)[][]
  truncated: boolean
  total_rows: number
}

export type LatencyStats = { p50_ms: number | null; p95_ms: number | null; rows_per_s: number | null; n: number }
export type Latency = LatencyStats & { note?: string; challenger?: LatencyStats | null }

export type RunInfo = {
  run_id: string
  params: Record<string, unknown>
  seed: number | null
  model_version: string
  data_hash: string
}

export type Panel = {
  source: string
  label: string
  n: number
  regression: RegressionBlock
  classification: ClassificationBlock
  sure_unsure_wrong: SureUnsureWrong
  worst_misses: WorstMiss[]
  charts: { daily: DailyPoint[]; scatter: ScatterPoint[]; scatter_total: number }
  table: PanelTable
  coverage: { nominal: number; coverage_80: number; mean_width_min: number; n: number } | null
  latency: Latency | null
  drift: DriftPanel | null
  champion: ChampionBlock | null
  run: RunInfo | null
}

export type LabResult = { panel: Panel; label: string; warnings: string[]; run: RunInfo; advanced?: AdvancedItem[] }

export type AdvancedItem = { key: string; label: string; value: unknown }

export type ControlSpec = {
  name: string
  label: string
  type: 'int' | 'float'
  min: number
  max: number
  default: number
  step: number
  help: string
}

export type DataFlag = { available: boolean; reason: string | null }

export type LabConfig = {
  controls: ControlSpec[]
  limits: Record<string, number>
  classes: Record<string, number>
  labels: { real: string; random: string }
  advanced: AdvancedItem[]
  data: { real_backtest: DataFlag; reference: DataFlag }
  simulate: SimulateConfig
  /** Seconds one prediction takes on the server (0.09 on the V3 profile, 0.2 on V4); older servers do not send it. */
  timing?: { seconds_per_predict: number; profile: 'v3' | 'v4' }
  monitor?: { rows_max: number; segment_min_n: number; segment_flag_ratio: number; reference_months: number[]; default_seed: number }
}

// ---------------------------------------------------------------------------------- simulate my hospital (B3)
export type SimPresetId = 'calm' | 'busy' | 'surge' | 'new_wing_opens'
export type SimPreset = { id: SimPresetId; label: string; help: string }
export type SimulateConfig = {
  controls: ControlSpec[]
  presets: SimPreset[]
  default_preset: SimPresetId
  over_minutes: number
  sim_rows_max: number
  action_sample: number
}

/** One forecast day. `mean_actual` exists ONLY when the run was made with reveal on (the server omits the key otherwise). */
export type SimDay = {
  day: number
  date: string
  n: number
  mean_estimate: number
  mean_p10: number
  mean_p90: number
  share_over: number
  mean_queue_assumed: number
  mean_actual?: number
}

export type SimDirection = {
  rows: number
  mean_before: number
  mean_after: number
  share_over_before: number
  share_over_after: number
  recommended: boolean
  sentence: string
  minutes_saved?: number
  minutes_added?: number
}

export type SimAction = {
  over_minutes: number
  sample_rows: number
  add: SimDirection | null
  cut: SimDirection | null
  notes: string[]
  method: string
}

export type TypicalWing = { wing: string; queue: number; doctors: number; consult_min: number; by_department: Record<string, number> }

export type TypicalState = {
  global_queue: number
  by_wing: TypicalWing[]
  wings_without_history: string[]
  note: string
  rolling_adapted: boolean
  final_global_queue?: number
}

export type SimulateResult = {
  label: string
  warnings: string[]
  run: RunInfo
  panel: Panel | null
  reveal: boolean
  preset: SimPresetId
  rolling: boolean
  days: SimDay[]
  selected_days: number[]
  series: SimDay[]
  summary: { selected_days: number; over_minutes: number; mean_estimate: number; share_over: number; typical_queue: number }
  typical_state: TypicalState
  flatness_note: string
  action: SimAction
}

// ------------------------------------------------------------------------------------------------ monitoring (B4)
export type MonitorSource = 'real' | 'random' | 'simulate'

export type DriftFeature = {
  feature: string
  kind: 'numeric' | 'categorical'
  psi: number | null
  band: string | null
  out_of_range: number | null
  status: string
  status_basis: 'psi' | 'chi2'
  test: string
  statistic: number | null
  p_value: number | null
  p_adjusted: number | null
  test_flagged: boolean
  test_status: string
}

export type PsiThresholds = { psi_warn: number; psi_alert: number; bins: number }

export type DataDrift = {
  available: boolean
  reason: string | null
  status: string
  thresholds: PsiThresholds
  band_rule: string
  features: DriftFeature[]
  max_psi: number | null
  max_psi_feature: string | null
  psi_alert_features: string[]
  psi_warn_features: string[]
  test_flagged_features: string[]
  n_current: number
  n_reference: number
}

export type TargetDrift = {
  available: boolean
  reason: string | null
  psi: number | null
  status: string
  thresholds: PsiThresholds
  out_of_range?: number | null
  reference?: { n: number; mean: number | null; median: number | null }
  current?: { n: number; mean: number | null; median: number | null }
}

export type Segment = {
  group: string
  name: string
  label: string
  n: number
  mae: number | null
  bias: number | null
  ratio: number | null
  enough: boolean
  flagged: boolean
}

export type ConceptDrift = {
  overall: { n: number; mae: number | null; bias: number | null }
  segments: Segment[]
  worst_segment: Segment | null
  worst_note: string
  flagged: string[]
  flag_rule: string
  flag_ratio: number
  min_n: number
  queue_split_median: number
  queue_rule: string
  weekend_rule: string
}

export type DriftPanel = { data_drift: DataDrift; target_drift: TargetDrift; concept_drift: ConceptDrift }

export type Performance = {
  n: number
  mae: number
  ci_low: number
  ci_high: number
  n_days: number
  block_days: number
  reps: number
  median_abs_error: number
  bias: number
  ci_note: string
}

export type Pooled = {
  n: number
  mae: number
  bias: number
  underestimation_rate: number
  coverage: number | null
  wing_mae: Record<string, number>
  department_mae: Record<string, number>
}

export type ChampionBlock = {
  decision: 'keep' | 'promote'
  rule: string
  thresholds: Record<string, unknown>
  champion: Pooled
  challenger: Pooled
  significance: { mae_a: number; mae_b: number; delta: number; ci_low: number; ci_high: number; relative_improvement: number; verdict: string; orientation: string }
  gate: { promote: boolean; checks: Record<string, boolean>; reasons: string[] }
  retrain: { retrain: boolean; reasons: string[]; rule: string }
  decision_record: { run_id: string | null; versions: Record<string, string>; rule: string; decision: string; timestamp?: string }
  versions: Record<string, string>
}

export type Health = { ready: boolean; status: string; model_version: string | null; database: string }

export type Operational = {
  scored: boolean
  latency: LatencyStats | null
  challenger_latency: LatencyStats | null
  error_rate: number | null
  errors: number | null
  rows_attempted: number | null
  challenger_error_rate: number | null
  health: Health
  challenger_health: Health | null
  note: string
}

export type Verdict = { decision: 'keep' | 'promote'; headline: string; why: string[]; watch: string[]; text: string }

export type MonitorBlock = {
  source: MonitorSource
  n: number
  notes: string[]
  reference: { months: number[]; n: number; available: boolean }
  data_drift: DataDrift
  target_drift: TargetDrift
  concept_drift: ConceptDrift
  performance: Performance
  champion_challenger: ChampionBlock
  operational: Operational
  verdict: Verdict
}

export type MonitorResult = { panel: Panel; label: string; warnings: string[]; run: RunInfo; monitor: MonitorBlock }
