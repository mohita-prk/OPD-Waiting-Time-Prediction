// Number formatting shared by the outputs panel and the tabs. A missing value is shown as a dash.

export const num = (value: number | null | undefined, digits = 1) => (value === null || value === undefined ? '—' : value.toFixed(digits))
export const pct = (value: number | null | undefined) => (value === null || value === undefined ? '—' : `${(value * 100).toFixed(1)}%`)
export const signed = (value: number | null | undefined) =>
  value === null || value === undefined ? '—' : `${value >= 0 ? '+' : '−'}${Math.abs(value).toFixed(1)}`

/** Seconds one prediction takes through the real model path (measured: about 580 predictions in about 50 s). */
export const SECONDS_PER_PREDICT = 0.09

/** The prediction time the server reports in /lab/config (`timing.seconds_per_predict`), or the default when it sends none. */
export const secondsPerPredictOf = (config: { timing?: { seconds_per_predict: number } } | null | undefined) =>
  config?.timing?.seconds_per_predict ?? SECONDS_PER_PREDICT

/**
 * Rough duration of a simulate run: every forecast row is predicted once, then up to `actionSample` rows are predicted again
 * with one doctor more and again with one doctor fewer (2 x), so rows + 2 x min(rows, actionSample) predictions in all.
 */
export const estimateSeconds = (forecastRows: number, actionSample: number, secondsPerPredict = SECONDS_PER_PREDICT) =>
  (forecastRows + 2 * Math.min(forecastRows, actionSample)) * secondsPerPredict

/** Rough duration of scoring `rows` rows `passes` times (1 for one model, 2 for champion and challenger). */
export const estimateScoredSeconds = (rows: number, passes = 1, secondsPerPredict = SECONDS_PER_PREDICT) => rows * passes * secondsPerPredict

/** Above this many seconds the progress text adds a warning that the run can take minutes. */
export const LONG_RUN_SECONDS = 120
export const LONG_RUN_SENTENCE = 'This can take several minutes on a slow machine; keep this tab open.'

/** "roughly N seconds" for an estimate; never below 1. */
export const roughly = (seconds: number) => {
  const whole = Math.max(1, Math.round(seconds))
  return `roughly ${whole} ${whole === 1 ? 'second' : 'seconds'}`
}
