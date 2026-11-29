import { useEffect, useRef, useState, type FormEvent } from 'react'
import { labDownload, labFetch } from './api'
import { LONG_RUN_SECONDS, LONG_RUN_SENTENCE, estimateScoredSeconds, roughly, secondsPerPredictOf } from './format'
import { OperationalCard, PerformanceCard, VerdictBanner } from './MonitorViews'
import OutputsPanel from './OutputsPanel'
import type { ControlSpec, LabConfig, MonitorResult, MonitorSource } from './types'

const CONFIG_DELAY_MS = 400
const FALLBACK_ROWS_MAX = 300 // the server's limits.monitor_rows_max; the config answer replaces it
const FALLBACK_SEED = 20261129
const MODEL_PASSES = 2 // the champion and the challenger each score every row

const SOURCES: { id: MonitorSource; label: string; help: string }[] = [
  { id: 'real', label: 'Real backtest', help: "The project's stored out-of-time backtest. Nothing is scored again." },
  { id: 'random', label: 'Random', help: 'Generated visits, scored by the champion and the challenger.' },
  { id: 'simulate', label: 'Simulated', help: 'A simulated hospital: its forecast days, scored by both models.' },
]

type Phase = { kind: 'idle' } | { kind: 'running'; rows: number | null; seconds: number | null } | { kind: 'error'; message: string } | { kind: 'done'; result: MonitorResult; body: Record<string, unknown> }

function check(text: string, spec: { min: number; max: number; type: 'int' | 'float' }): string | null {
  if (text.trim() === '' || !Number.isFinite(Number(text))) return 'Enter a number'
  const value = Number(text)
  if (spec.type === 'int' && !Number.isInteger(value)) return 'Enter a whole number'
  if (value < spec.min || value > spec.max) return `Between ${spec.min} and ${spec.max}`
  return null
}

function Field({ id, spec, text, error, onChange }: { id: string; spec: ControlSpec; text: string; error: string | null; onChange: (value: string) => void }) {
  return (
    <div className="hx-control">
      <label htmlFor={id}>{spec.label}</label>
      <div className="hx-control-inputs">
        <input
          id={id}
          type="number"
          inputMode="decimal"
          min={spec.min}
          max={spec.max}
          step={spec.type === 'int' ? 1 : 'any'}
          value={text}
          aria-invalid={error !== null}
          aria-describedby={`${id}-help`}
          onChange={(event) => onChange(event.target.value)}
        />
      </div>
      <p id={`${id}-help`} className={error ? 'hx-error' : 'hx-muted'}>{error ?? spec.help}</p>
    </div>
  )
}

export default function MonitorTab({ staffKey }: { staffKey: string }) {
  const [fetched, setFetched] = useState<{ key: string; config?: LabConfig; error?: string } | null>(null)
  const [source, setSource] = useState<MonitorSource>('real')
  const [values, setValues] = useState<Record<string, string>>({})
  const [phase, setPhase] = useState<Phase>({ kind: 'idle' })
  const [download, setDownload] = useState('')
  const latest = useRef(0)
  const config = fetched?.key === staffKey ? (fetched.config ?? null) : null
  const configError = fetched?.key === staffKey ? (fetched.error ?? '') : ''

  useEffect(() => {
    if (staffKey.trim() === '') return
    let cancelled = false
    const timer = setTimeout(() => {
      labFetch<LabConfig>('/lab/config', {}, staffKey)
        .then((loaded) => {
          if (cancelled) return
          setFetched({ key: staffKey, config: loaded })
          setValues((previous) => ({
            rows: previous.rows ?? String(loaded.controls.find((c) => c.name === 'rows')?.default ?? 200),
            avg_queue: previous.avg_queue ?? String(loaded.controls.find((c) => c.name === 'avg_queue')?.default ?? 40),
            noise_sd: previous.noise_sd ?? String(loaded.controls.find((c) => c.name === 'noise_sd')?.default ?? 5.3),
            preset: previous.preset ?? loaded.simulate.default_preset,
            patients_per_day: previous.patients_per_day ?? String(loaded.simulate.controls.find((c) => c.name === 'patients_per_day')?.default ?? 40),
            horizon_days: previous.horizon_days ?? String(loaded.simulate.controls.find((c) => c.name === 'horizon_days')?.default ?? 7),
            seed: previous.seed ?? String(loaded.monitor?.default_seed ?? FALLBACK_SEED),
          }))
        })
        .catch((error: unknown) => {
          if (!cancelled) setFetched({ key: staffKey, error: error instanceof Error ? error.message : 'The settings could not be loaded' })
        })
    }, CONFIG_DELAY_MS)
    return () => {
      cancelled = true
      clearTimeout(timer)
    }
  }, [staffKey])

  const rowsMax = config?.monitor?.rows_max ?? config?.limits.monitor_rows_max ?? FALLBACK_ROWS_MAX
  const spec = (name: string): ControlSpec | undefined => config?.controls.find((c) => c.name === name)
  const simSpec = (name: string): ControlSpec | undefined => config?.simulate.controls.find((c) => c.name === name)
  const problems: Record<string, string | null> = {}
  if (config) {
    const rowsSpec = spec('rows')!
    problems.seed = check(values.seed ?? '', { min: 0, max: 2147483647, type: 'int' })
    if (source === 'random') {
      problems.rows = check(values.rows ?? '', { min: rowsSpec.min, max: Math.min(rowsSpec.max, rowsMax), type: 'int' })
      for (const name of ['avg_queue', 'noise_sd']) problems[name] = check(values[name] ?? '', spec(name)!)
    }
    if (source === 'simulate') {
      for (const name of ['patients_per_day', 'horizon_days']) problems[name] = check(values[name] ?? '', simSpec(name)!)
      const work = Number(values.patients_per_day) * Number(values.horizon_days)
      if (!problems.patients_per_day && !problems.horizon_days && work > rowsMax) {
        problems.horizon_days = `Patients per day x forecast days = ${work}; at most ${rowsMax} rows can be monitored`
      }
    }
  }
  const valid = Object.values(problems).every((item) => item === null || item === undefined)
  const secondsPerPredict = secondsPerPredictOf(config)
  const rowsToScore = source === 'random' ? Number(values.rows) : source === 'simulate' ? Number(values.patients_per_day) * Number(values.horizon_days) : null
  // Random and Simulated score every row twice (champion and challenger); Real reads stored predictions, so nothing is scored.
  const estimate: string =
    source === 'real'
      ? 'This reads the stored backtest and takes a few seconds.'
      : config !== null && valid && rowsToScore !== null
        ? `Scoring ${rowsToScore} visits with the champion and the challenger takes ${roughly(estimateScoredSeconds(rowsToScore, MODEL_PASSES, secondsPerPredict))}.`
        : ''
  const longRun = source !== 'real' && config !== null && valid && rowsToScore !== null && estimateScoredSeconds(rowsToScore, MODEL_PASSES, secondsPerPredict) > LONG_RUN_SECONDS

  function requestBody(): Record<string, unknown> {
    const seed = Number(values.seed)
    if (source === 'random') return { source, random: { rows: Number(values.rows), avg_queue: Number(values.avg_queue), noise_sd: Number(values.noise_sd) }, seed }
    if (source === 'simulate') {
      return { source, simulate: { preset: values.preset, patients_per_day: Number(values.patients_per_day), horizon_days: Number(values.horizon_days) }, seed }
    }
    return { source, seed }
  }

  async function run(event: FormEvent) {
    event.preventDefault()
    if (!valid || !config) return
    const body = requestBody()
    const rows = rowsToScore
    const ticket = ++latest.current
    setPhase({ kind: 'running', rows, seconds: rows === null ? null : estimateScoredSeconds(rows, MODEL_PASSES, secondsPerPredict) })
    setDownload('')
    try {
      const result = await labFetch<MonitorResult>('/lab/monitor', { method: 'POST', body: JSON.stringify(body) }, staffKey)
      if (ticket === latest.current) setPhase({ kind: 'done', result, body })
    } catch (error) {
      if (ticket === latest.current) setPhase({ kind: 'error', message: error instanceof Error ? error.message : 'The request failed' })
    }
  }

  async function saveReport(body: Record<string, unknown>, runId: string) {
    setDownload('Preparing the report…')
    try {
      const blob = await labDownload('/lab/monitor/report', body, staffKey)
      const url = URL.createObjectURL(blob)
      const link = document.createElement('a')
      link.href = url
      link.download = `opd-lab-monitor-${runId}.json`
      document.body.appendChild(link)
      link.click()
      link.remove()
      URL.revokeObjectURL(url)
      setDownload('Report downloaded')
    } catch (error) {
      setDownload(error instanceof Error ? error.message : 'The download failed')
    }
  }

  const set = (name: string, text: string) => setValues((previous) => ({ ...previous, [name]: text }))
  const rowsSpec = spec('rows')

  return (
    <div className="hx-tabbody">
      {staffKey.trim() === '' && (
        <p className="hx-callout" role="status">
          Enter the staff key above to load the monitoring settings. The key is kept in memory only.
        </p>
      )}
      {configError && <p className="hx-error" role="alert">{configError}</p>}
      {config && (
        <form className="hx-controls" onSubmit={run} aria-label="Monitoring settings" noValidate>
          <fieldset className="hx-sources">
            <legend>Data to monitor</legend>
            {SOURCES.map((item) => (
              <label key={item.id} className="hx-source">
                <input type="radio" name="monitor-source" value={item.id} checked={source === item.id} onChange={() => setSource(item.id)} />
                <span>
                  <strong>{item.label}</strong>
                  <span className="hx-muted"> {item.help}</span>
                </span>
              </label>
            ))}
          </fieldset>
          <div className="hx-control-grid">
            {source === 'random' && rowsSpec && (
              <>
                <Field id="mon-rows" spec={{ ...rowsSpec, max: Math.min(rowsSpec.max, rowsMax), help: `How many visits to generate (at most ${rowsMax}: each is scored by two models).` }} text={values.rows ?? ''} error={problems.rows ?? null} onChange={(v) => set('rows', v)} />
                <Field id="mon-avg-queue" spec={spec('avg_queue')!} text={values.avg_queue ?? ''} error={problems.avg_queue ?? null} onChange={(v) => set('avg_queue', v)} />
                <Field id="mon-noise" spec={spec('noise_sd')!} text={values.noise_sd ?? ''} error={problems.noise_sd ?? null} onChange={(v) => set('noise_sd', v)} />
              </>
            )}
            {source === 'simulate' && (
              <>
                <div className="hx-control">
                  <label htmlFor="mon-preset">Preset</label>
                  <select id="mon-preset" value={values.preset ?? config.simulate.default_preset} onChange={(event) => set('preset', event.target.value)}>
                    {config.simulate.presets.map((preset) => (
                      <option key={preset.id} value={preset.id}>{preset.label}</option>
                    ))}
                  </select>
                  <p className="hx-muted">{config.simulate.presets.find((p) => p.id === (values.preset ?? config.simulate.default_preset))?.help}</p>
                </div>
                <Field id="mon-patients" spec={simSpec('patients_per_day')!} text={values.patients_per_day ?? ''} error={problems.patients_per_day ?? null} onChange={(v) => set('patients_per_day', v)} />
                <Field id="mon-days" spec={simSpec('horizon_days')!} text={values.horizon_days ?? ''} error={problems.horizon_days ?? null} onChange={(v) => set('horizon_days', v)} />
              </>
            )}
            <Field id="mon-seed" spec={spec('seed')!} text={values.seed ?? ''} error={problems.seed ?? null} onChange={(v) => set('seed', v)} />
          </div>
          <div className="hx-actions">
            <button type="submit" className="hx-btn hx-btn-primary" disabled={!valid || phase.kind === 'running'}>
              {phase.kind === 'running' ? 'Running…' : 'Run monitoring'}
            </button>
            {phase.kind === 'running' ? (
              <span className="hx-muted" role="status">
                {phase.rows === null || phase.seconds === null
                  ? 'Reading the stored backtest and checking drift… (a few seconds).'
                  : `Scoring ${phase.rows} visits with the champion and the challenger (${roughly(phase.seconds)}).${phase.seconds > LONG_RUN_SECONDS ? ` ${LONG_RUN_SENTENCE}` : ''}`}
              </span>
            ) : (
              estimate !== '' && (
                <span className="hx-muted" data-testid="run-estimate">
                  {estimate}
                  {longRun ? ` ${LONG_RUN_SENTENCE}` : ''}
                </span>
              )
            )}
          </div>
        </form>
      )}
      {phase.kind === 'error' && <p className="hx-error" role="alert">{phase.message}</p>}
      {phase.kind === 'done' && (
        <>
          <p className={`hx-banner${phase.result.monitor.source === 'real' ? '' : ' hx-banner-synthetic'}`} data-testid="label-banner">{phase.result.label}</p>
          {phase.result.warnings.length > 0 && (
            <div className="hx-warnings" role="alert">
              <strong>Warnings</strong>
              <ul>{phase.result.warnings.map((warning) => <li key={warning}>{warning}</li>)}</ul>
            </div>
          )}
          <VerdictBanner verdict={phase.result.monitor.verdict} />
          {phase.result.monitor.notes.map((note) => <p key={note} className="hx-muted">{note}</p>)}
          <PerformanceCard performance={phase.result.monitor.performance} />
          <OperationalCard operational={phase.result.monitor.operational} />
          <div className="hx-actions">
            <button type="button" className="hx-btn" onClick={() => void saveReport(phase.body, phase.result.run.run_id)}>
              Download monitoring report (JSON)
            </button>
            {download && <span className="hx-muted" role="status">{download}</span>}
          </div>
        </>
      )}
      <OutputsPanel panel={phase.kind === 'done' ? phase.result.panel : null} csvBody={null} staffKey={staffKey} />
    </div>
  )
}
