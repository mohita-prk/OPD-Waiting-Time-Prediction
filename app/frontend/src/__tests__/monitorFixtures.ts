import { vi } from 'vitest'
import type { ChampionBlock, ConceptDrift, DataDrift, DriftPanel, LabConfig, MonitorResult, Segment, TargetDrift } from '../pages/hospital/types'
import { CONFIG, PANEL } from './labFixtures'

const thresholds = { psi_warn: 0.1, psi_alert: 0.25, bins: 10 }

const feature = (name: string, psi: number | null, band: string | null, extra: Partial<DataDrift['features'][number]> = {}) => ({
  feature: name,
  kind: (psi === null ? 'categorical' : 'numeric') as 'numeric' | 'categorical',
  psi,
  band,
  out_of_range: psi === null ? null : 0.1,
  status: band ?? 'stable',
  status_basis: (psi === null ? 'chi2' : 'psi') as 'psi' | 'chi2',
  test: psi === null ? 'chi2_contingency' : 'ks_2samp',
  statistic: 0.2,
  p_value: 0.01,
  p_adjusted: 0.04,
  test_flagged: false,
  test_status: 'stable',
  ...extra,
})

export const DATA_DRIFT: DataDrift = {
  available: true,
  reason: null,
  status: 'alert',
  thresholds,
  band_rule: 'stable: PSI < 0.1; warn: 0.1 <= PSI < 0.25; alert: PSI >= 0.25.',
  features: [
    feature('patients_ahead', 0.169, 'warn'),
    feature('doctors_on_duty', 0.275, 'alert', { test_flagged: true, test_status: 'alert' }),
    feature('arrival_hour', 0.01, 'stable'),
    feature('wing', null, null),
  ],
  max_psi: 0.275,
  max_psi_feature: 'doctors_on_duty',
  psi_alert_features: ['doctors_on_duty'],
  psi_warn_features: ['patients_ahead'],
  test_flagged_features: ['doctors_on_duty'],
  n_current: 150,
  n_reference: 500,
}

export const TARGET_DRIFT: TargetDrift = {
  available: true,
  reason: null,
  psi: 0.204,
  status: 'warn',
  thresholds,
  reference: { n: 500, mean: 70, median: 68 },
  current: { n: 150, mean: 90, median: 88 },
}

const segment = (name: string, label: string, n: number, mae: number, extra: Partial<Segment> = {}): Segment => ({
  group: 'department',
  name,
  label,
  n,
  mae,
  bias: -1.5,
  ratio: mae / 5,
  enough: n >= 20,
  flagged: false,
  ...extra,
})

export const WORST: Segment = segment('Orthopaedics', 'Department: Orthopaedics', 40, 9.5, { flagged: true })

export const CONCEPT_DRIFT: ConceptDrift = {
  overall: { n: 150, mae: 5, bias: 0.4 },
  segments: [
    segment('known_wing', 'Known wing', 120, 4.1, { group: 'history' }),
    segment('new_wing', 'New wing (fewer than 30 outcomes known)', 12, 11, { group: 'history', enough: false }),
    segment('General', 'Department: General', 60, 3.9),
    WORST,
  ],
  worst_segment: WORST,
  worst_note: 'Department: Orthopaedics: MAE 9.50 min over 40 rows.',
  flagged: ['Department: Orthopaedics'],
  flag_rule: 'A segment is flagged when it has at least 20 rows and its MAE is more than 1.5 times the overall MAE (7.50 min here).',
  flag_ratio: 1.5,
  min_n: 20,
  queue_split_median: 38,
  queue_rule: 'Small queue = at or below the median patients ahead of the reference; large queue = above it.',
  weekend_rule: 'Saturday and Sunday are the weekend.',
}

export const DRIFT: DriftPanel = { data_drift: DATA_DRIFT, target_drift: TARGET_DRIFT, concept_drift: CONCEPT_DRIFT }

const pooled = (mae: number, coverage: number) => ({
  n: 150, mae, bias: -0.5, underestimation_rate: 0.04, coverage, wing_mae: { 'Old Wing': mae }, department_mae: { General: mae },
})

export const CHAMPION: ChampionBlock = {
  decision: 'keep',
  rule: 'The challenger replaces the champion only if ALL of these hold: (1) its MAE is at least 5% lower than the champion\'s; (2) no wing gets more than 5% worse.',
  thresholds: { min_mae_improvement: 0.05, underestimate_margin_min: 15 },
  champion: pooled(5.8, 0.8),
  challenger: pooled(6.5, 0.7),
  significance: { mae_a: 6.5, mae_b: 5.8, delta: 0.67, ci_low: 0.31, ci_high: 1.01, relative_improvement: -0.115, verdict: 'WORSE', orientation: 'a = challenger' },
  gate: {
    promote: false,
    checks: { mae_improvement: false },
    reasons: ['MAE 6.50 vs champion 5.80 (needs <= 5.51): FAIL', 'coverage 70.0% in [70%, 90%]: pass'],
  },
  retrain: { retrain: true, reasons: ['drift: 1 feature(s) flagged by the drift tests (doctors_on_duty)'], rule: 'Retrain when 1 or more feature(s) are flagged by the drift tests.' },
  decision_record: { run_id: 'mon123abc456', versions: { champion: 'v1', challenger: 'v2' }, rule: 'the rule', decision: 'keep' },
  versions: { champion: 'v1', challenger: 'v2' },
}

const HEALTH = { ready: true, status: 'ready', model_version: 'v1', database: 'ok' }

export const MONITOR_RESULT: MonitorResult = {
  label: 'synthetic: describes the model under these settings, not real life',
  warnings: [],
  run: { run_id: 'mon123abc456', params: { tab: 'monitor', source: 'random' }, seed: 5, model_version: 'v1', data_hash: 'ffee00112233aabb' },
  panel: {
    ...PANEL,
    label: 'synthetic: describes the model under these settings, not real life',
    source: 'synthetic_lab',
    drift: DRIFT,
    champion: CHAMPION,
    latency: { p50_ms: 60, p95_ms: 120, rows_per_s: 16, n: 150, note: 'Timing of the champion.', challenger: { p50_ms: 20, p95_ms: 27, rows_per_s: 48, n: 150 } },
    run: { run_id: 'mon123abc456', params: { tab: 'monitor', source: 'random' }, seed: 5, model_version: 'v1', data_hash: 'ffee00112233aabb' },
  },
  monitor: {
    source: 'random',
    n: 150,
    notes: ['The reference rows are real; the current rows are synthetic.'],
    reference: { months: [1, 2, 3], n: 500, available: true },
    data_drift: DATA_DRIFT,
    target_drift: TARGET_DRIFT,
    concept_drift: CONCEPT_DRIFT,
    performance: { n: 150, mae: 5.83, ci_low: 5.37, ci_high: 6.43, n_days: 8, block_days: 3, reps: 10000, median_abs_error: 4.2, bias: 0.4, ci_note: '95% interval from resampling whole days.' },
    champion_challenger: CHAMPION,
    operational: {
      scored: true,
      latency: { p50_ms: 60, p95_ms: 120, rows_per_s: 16, n: 150 },
      challenger_latency: { p50_ms: 20, p95_ms: 27, rows_per_s: 48, n: 150 },
      error_rate: 0,
      errors: 0,
      rows_attempted: 150,
      challenger_error_rate: 0,
      health: HEALTH,
      challenger_health: HEALTH,
      note: 'Timing and errors of the isolated lab sessions.',
    },
    verdict: {
      decision: 'keep',
      headline: 'KEEP the champion',
      why: ["The challenger's MAE is 6.50 min against the champion's 5.80 min (11.5% higher)."],
      watch: ['Worst segment: Department: Orthopaedics with MAE 9.50 min over 40 rows (flagged).'],
      text: 'KEEP the champion. ...',
    },
  },
}

export const PROMOTE_RESULT: MonitorResult = {
  ...MONITOR_RESULT,
  panel: { ...MONITOR_RESULT.panel, champion: { ...CHAMPION, decision: 'promote' } },
  monitor: {
    ...MONITOR_RESULT.monitor,
    champion_challenger: { ...CHAMPION, decision: 'promote' },
    verdict: { decision: 'promote', headline: 'PROMOTE the challenger', why: ['It passes all 6 promotion checks.'], watch: ['Retrain: not triggered.'], text: 'PROMOTE the challenger.' },
  },
}

export const MONITOR_CONFIG: LabConfig = {
  ...CONFIG,
  monitor: { rows_max: 300, segment_min_n: 20, segment_flag_ratio: 1.5, reference_months: [1, 2, 3], default_seed: 20261129 },
}

const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })

/** Stubs fetch for the Monitoring tab: /ready, /lab/config, POST /lab/monitor and POST /lab/monitor/report. */
export function stubMonitorFetch(options: { result?: MonitorResult; status?: number; config?: LabConfig } = {}) {
  const fetchMock = vi.fn(async (input: RequestInfo | URL, _init?: RequestInit) => {
    const url = String(input)
    if (url.endsWith('/ready')) return json({ status: 'ready', model_version: 'v-test', database: 'ok' })
    if (options.status && url.includes('/lab/')) return json({ detail: 'API key required' }, options.status)
    if (url.endsWith('/lab/config')) return json(options.config ?? MONITOR_CONFIG)
    if (url.endsWith('/lab/monitor')) return json(options.result ?? MONITOR_RESULT)
    if (url.endsWith('/lab/monitor/report')) return new Response('{"verdict": "x"}', { status: 200, headers: { 'Content-Type': 'application/json' } })
    return json({ detail: 'not found' }, 404)
  })
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}
