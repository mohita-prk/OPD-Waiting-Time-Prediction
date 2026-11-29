import { vi } from 'vitest'
import type { BandCounts, LabConfig, LabResult, Panel, SimDay, SimDirection, SimulateResult } from '../pages/hospital/types'

const band = (sure: number, unsure: number, wrong: number): BandCounts => {
  const n = sure + unsure + wrong
  return { n, sure, unsure, wrong, sure_share: n ? sure / n : null, unsure_share: n ? unsure / n : null, wrong_share: n ? wrong / n : null }
}

export const NOTE = 'Judged after the fact from how close the prediction came. This is NOT a confidence score.'

export const PANEL: Panel = {
  source: 'unit_test',
  label: 'fixture label',
  n: 6,
  regression: {
    n: 6, mae: 8, median_abs_error: 5.5, rmse: 10.72, r2: 0.884, bias: 4.33, within_5: 0.5, within_10: 0.667, mae_p50: 8.33, note: null,
  },
  classification: {
    classes: ['Low', 'Moderate', 'High'],
    class_rules: { Low: '< 45 min', Moderate: '45 to < 90 min', High: '>= 90 min' },
    confusion_matrix: [[2, 0, 0], [1, 1, 1], [0, 0, 1]],
    matrix_note: 'Rows are the actual class, columns the predicted class.',
    per_class: [
      { class: 'Low', precision: 2 / 3, recall: 1, f1: 0.8, support: 2, predicted: 3 },
      { class: 'Moderate', precision: 1, recall: 1 / 3, f1: 0.5, support: 3, predicted: 1 },
      { class: 'High', precision: 0.5, recall: 1, f1: 2 / 3, support: 1, predicted: 2 },
    ],
    macro_precision: 0.722, macro_recall: 0.778, macro_f1: 0.656, macro_note: 'Macro averages use only the classes where the value is defined.',
    accuracy: 2 / 3,
    busy: { tp: 1, fp: 1, fn: 0, tn: 4, precision: 0.5, recall: 1, f1: 2 / 3, threshold_min: 90, direction: 'at_least' },
    quick: { tp: 1, fp: 0, fn: 0, tn: 5, precision: 1, recall: 1, f1: 1, threshold_min: 15, direction: 'at_most' },
  },
  sure_unsure_wrong: {
    note: NOTE,
    rules: { sure: 'error <= 5 min', unsure: 'error <= 15 min', wrong: 'error > 15 min' },
    overall: band(3, 2, 1),
    by_history_segment: { known_wing: band(1, 2, 0), new_wing: band(2, 0, 1), rule: 'a wing is new for a row when fewer than 30 rows of it are known before that row\'s date' },
    by_actual_level: { Low: band(2, 0, 0), Moderate: band(0, 2, 1), High: band(1, 0, 0) },
    by_evidence_strength: { strong: band(1, 1, 0), medium: band(0, 1, 0), weak: band(2, 0, 1) },
    evidence_note: 'Evidence strength counts earlier rows of the same wing and department in the reference history.',
  },
  worst_misses: [
    { record_id: 'R5', date: '2026-01-12', wing: 'New Wing', department: 'General', patients_ahead: 50, actual: 80, estimate: 100, error: 20 },
    { record_id: 'R3', date: '2026-01-11', wing: 'Old Wing', department: 'Orthopaedics', patients_ahead: 30, actual: 60, estimate: 75, error: 15 },
  ],
  charts: {
    daily: [
      { date: '2026-01-10', actual: 35, predicted: 33, n: 2 },
      { date: '2026-01-11', actual: 80, predicted: 85, n: 2 },
    ],
    scatter: [
      { actual: 20, estimate: 22, wing: 'Old Wing' },
      { actual: 80, estimate: 100, wing: 'New Wing' },
    ],
    scatter_total: 6,
  },
  table: {
    columns: ['record_id', 'date', 'wing', 'actual', 'estimate', 'error', 'band'],
    rows: [['R1', '2026-01-10', 'Old Wing', 20, 22, 2, 'sure'], ['R5', '2026-01-12', 'New Wing', 80, 100, 20, 'wrong']],
    truncated: false,
    total_rows: 2,
  },
  coverage: { nominal: 0.8, coverage_80: 0.667, mean_width_min: 20, n: 6 },
  latency: { p50_ms: 58.4, p95_ms: 155.9, rows_per_s: 13.6, n: 200, note: 'Timing only: accuracy comes only from the stored backtest.' },
  drift: null,
  champion: null,
  run: { run_id: 'abc123def456', params: { tab: 'random', rows: 200, seed: 7 }, seed: 7, model_version: 'v-test', data_hash: '0123456789abcdef' },
}

export const RUN = PANEL.run!

export const CONFIG: LabConfig = {
  timing: { seconds_per_predict: 0.09, profile: 'v3' },
  controls: [
    { name: 'rows', label: 'Number of patients', type: 'int', min: 50, max: 5000, default: 200, step: 50, help: 'How many visits to generate.' },
    { name: 'avg_queue', label: 'Average patients ahead', type: 'int', min: 5, max: 120, default: 40, step: 5, help: 'Average queue at arrival.' },
    { name: 'noise_sd', label: 'Noise (minutes)', type: 'float', min: 1, max: 30, default: 5.3, step: 0.5, help: 'Spread of the real wait.' },
    { name: 'surge_share', label: 'Surge share (rare events)', type: 'float', min: 0, max: 0.5, default: 0.1, step: 0.05, help: 'Share of surge visits.' },
    { name: 'doctors_mean', label: 'Staffing level (doctors on duty)', type: 'int', min: 1, max: 10, default: 5, step: 1, help: 'Average doctors.' },
    { name: 'wings', label: 'Number of wings', type: 'int', min: 1, max: 3, default: 3, step: 1, help: 'Wings in use.' },
    { name: 'avg_consult', label: 'Average consult time (minutes)', type: 'float', min: 4, max: 20, default: 12, step: 1, help: 'Minutes per patient.' },
    { name: 'seed', label: 'Seed', type: 'int', min: 0, max: 2147483647, default: 20261129, step: 1, help: 'Same seed, same data.' },
  ],
  limits: { rows_max: 5000 },
  classes: { low_max: 45, high_min: 90 },
  labels: { real: 'real label', random: 'synthetic: describes the model under these settings, not real life' },
  advanced: [
    { key: 'department_mix', label: 'Department mix (share of visits)', value: { Orthopaedics: 0.447, Paediatrics: 0.364, General: 0.189 } },
    { key: 'wait_clip_min', label: 'Wait floor and ceiling (minutes)', value: [5, 400] },
  ],
  data: { real_backtest: { available: true, reason: null }, reference: { available: true, reason: null } },
  simulate: {
    controls: [
      { name: 'doctors', label: 'Doctors on duty', type: 'int', min: 1, max: 10, default: 5, step: 1, help: 'Doctors each day.' },
      { name: 'wings', label: 'Wings', type: 'int', min: 1, max: 3, default: 3, step: 1, help: 'Wings in use.' },
      { name: 'patients_per_day', label: 'Patients per day', type: 'int', min: 10, max: 200, default: 40, step: 5, help: 'Arrivals a day.' },
      { name: 'avg_consult', label: 'Average consult time (minutes)', type: 'float', min: 4, max: 20, default: 12, step: 1, help: 'Minutes per patient.' },
      { name: 'history_days', label: 'History days', type: 'int', min: 14, max: 60, default: 30, step: 1, help: 'Days of past data.' },
      { name: 'horizon_days', label: 'Forecast days', type: 'int', min: 1, max: 14, default: 7, step: 1, help: 'Days to forecast.' },
      { name: 'seed', label: 'Seed', type: 'int', min: 0, max: 2147483647, default: 20261129, step: 1, help: 'Same seed, same result.' },
    ],
    presets: [
      { id: 'calm', label: 'Calm', help: 'The baseline regime.' },
      { id: 'busy', label: 'Busy', help: 'A higher queue range.' },
      { id: 'surge', label: 'Surge', help: 'Longer queues and a New Wing penalty.' },
      { id: 'new_wing_opens', label: 'New wing opens', help: 'New Wing opens on forecast day 1.' },
    ],
    default_preset: 'calm',
    over_minutes: 60,
    sim_rows_max: 600,
    action_sample: 60,
  },
}

/** The same settings as a server on the V4 profile reports them: a prediction takes about twice as long. */
export const CONFIG_V4: LabConfig = { ...CONFIG, timing: { seconds_per_predict: 0.2, profile: 'v4' } }

export const REAL_RESULT: LabResult = {
  panel: { ...PANEL, label: 'Project labelled history, out-of-time rolling backtest. Not a real hospital\'s live data.', source: 'project_history' },
  label: 'Project labelled history, out-of-time rolling backtest. Not a real hospital\'s live data.',
  warnings: [],
  run: { ...RUN, params: { tab: 'real', candidate: 'hybrid_conformal_online' }, seed: null },
}

export const RANDOM_RESULT: LabResult = {
  panel: { ...PANEL, label: CONFIG.labels.random, source: 'synthetic_lab' },
  label: CONFIG.labels.random,
  warnings: ['The average queue is under 10 patients; almost nobody waits.', 'One wing only: per-wing comparisons are a single group.'],
  run: RUN,
}

export const FLAT_NOTE = 'The model needs the current queue and staffing. For a future day the queue is unknown, so the typical queue is used and the forecast goes flat.'
const SENTENCE_ADD = 'Adding a doctor on these days lowers the expected wait by 6.5 min (share over 60 min: 52% -> 40%). Recommended (it saves at least 5 min).'
const SENTENCE_CUT = 'Cutting a doctor on these days raises the expected wait by 7.0 min (share over 60 min: 52% -> 63%); not recommended: it adds 5 min or more of waiting.'

const direction = (kind: 'add' | 'cut'): SimDirection =>
  kind === 'add'
    ? { rows: 40, mean_before: 62, mean_after: 55.5, share_over_before: 0.52, share_over_after: 0.4, recommended: true, sentence: SENTENCE_ADD, minutes_saved: 6.5 }
    : { rows: 40, mean_before: 62, mean_after: 69, share_over_before: 0.52, share_over_after: 0.63, recommended: false, sentence: SENTENCE_CUT, minutes_added: 7 }

/** A /lab/simulate answer that follows the request body, the way the server does: `days` picks the series, the actual
 *  mean and the panel exist only when `reveal` is true. */
export function simResult(body: { horizon_days?: number; days?: number[]; reveal?: boolean; rolling?: boolean; preset?: string } = {}): SimulateResult {
  const horizon = body.horizon_days ?? 7
  const reveal = body.reveal === true
  const selected = body.days ?? Array.from({ length: horizon }, (_, i) => i + 1)
  const days: SimDay[] = Array.from({ length: horizon }, (_, i) => ({
    day: i + 1,
    date: `2025-02-${String(i + 1).padStart(2, '0')}`,
    n: 40,
    mean_estimate: 60 + i,
    mean_p10: 50 + i,
    mean_p90: 72 + i,
    share_over: 0.5,
    mean_queue_assumed: 38.4,
    ...(reveal ? { mean_actual: 63.7 + i } : {}),
  }))
  return {
    label: CONFIG.labels.random,
    warnings: [],
    run: { ...RUN, run_id: 'sim123abc456', params: { tab: 'simulate' } },
    panel: reveal ? { ...PANEL, source: 'synthetic_lab_sim', label: CONFIG.labels.random } : null,
    reveal,
    preset: (body.preset ?? 'calm') as SimulateResult['preset'],
    rolling: body.rolling === true,
    days,
    selected_days: selected,
    series: days.filter((d) => selected.includes(d.day)),
    summary: { selected_days: selected.length, over_minutes: 60, mean_estimate: 61.5, share_over: 0.5, typical_queue: 38.4 },
    typical_state: {
      global_queue: 38.4,
      by_wing: [{ wing: 'Old Wing', queue: 38.1, doctors: 5.0, consult_min: 12.1, by_department: { General: 37.9 } }],
      wings_without_history: [],
      note: 'Queue = mean patients ahead in the history.',
      rolling_adapted: body.rolling === true,
    },
    flatness_note: FLAT_NOTE,
    action: { over_minutes: 60, sample_rows: 40, add: direction('add'), cut: direction('cut'), notes: [], method: 'A deterministic sample is predicted again with one doctor more or fewer. No revenue is estimated.' },
  }
}

const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })

/** Stubs fetch for the lab: /ready, /lab/config, /lab/real, /lab/random, /lab/simulate and /lab/csv answer from the arguments. */
export function stubLabFetch(options: { real?: LabResult; random?: LabResult; config?: LabConfig; status?: number; simulate?: (body: Record<string, unknown>) => SimulateResult | Response | Promise<SimulateResult | Response> } = {}) {
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input)
    if (url.endsWith('/ready')) return json({ status: 'ready', model_version: 'v-test', database: 'ok' })
    if (options.status && options.status !== 200 && url.includes('/lab/')) return json({ detail: 'API key required' }, options.status)
    if (url.endsWith('/lab/config')) return json(options.config ?? CONFIG)
    if (url.endsWith('/lab/real')) return json(options.real ?? REAL_RESULT)
    if (url.endsWith('/lab/random')) return json(options.random ?? RANDOM_RESULT)
    if (url.endsWith('/lab/simulate')) {
      const body = JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>
      const answer = await (options.simulate ? options.simulate(body) : simResult(body))
      return answer instanceof Response ? answer : json(answer)
    }
    if (url.endsWith('/lab/csv')) return new Response('record_id,actual\nR1,20\n', { status: 200, headers: { 'Content-Type': 'text/csv' } })
    return json({ detail: 'not found' }, 404)
  })
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

export const callsTo = (fetchMock: ReturnType<typeof stubLabFetch>, suffix: string) =>
  (fetchMock.mock.calls as unknown as [string, RequestInit | undefined][]).filter(([url]) => String(url).endsWith(suffix))
