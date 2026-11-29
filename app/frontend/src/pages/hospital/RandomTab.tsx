import { useEffect, useRef, useState, type FormEvent } from 'react'
import { labFetch } from './api'
import { LONG_RUN_SECONDS, LONG_RUN_SENTENCE, estimateScoredSeconds, roughly, secondsPerPredictOf } from './format'
import OutputsPanel from './OutputsPanel'
import type { AdvancedItem, ControlSpec, LabConfig, LabResult } from './types'

const CONFIG_DELAY_MS = 400 // the settings are fetched shortly after the key stops changing, not once per keystroke

type Phase = { kind: 'idle' } | { kind: 'running' } | { kind: 'error'; message: string } | { kind: 'done'; result: LabResult }

function describe(value: unknown): string {
  if (Array.isArray(value)) return value.length === 2 && value.every((item) => typeof item === 'number') ? `${value[0]} to ${value[1]}` : value.join(', ')
  if (value !== null && typeof value === 'object') return Object.entries(value).map(([key, item]) => `${key}: ${String(item)}`).join(' · ')
  return String(value)
}

function problem(spec: ControlSpec, text: string): string | null {
  if (text.trim() === '' || !Number.isFinite(Number(text))) return 'Enter a number'
  const value = Number(text)
  if (spec.type === 'int' && !Number.isInteger(value)) return 'Enter a whole number'
  if (value < spec.min || value > spec.max) return `Between ${spec.min} and ${spec.max}`
  return null
}

function Advanced({ items }: { items: AdvancedItem[] }) {
  return (
    <details className="hx-advanced">
      <summary>Advanced: values that stay fixed</summary>
      <p className="hx-muted">Read-only. These come from the generator&apos;s configuration and are not changed by the controls above.</p>
      <dl className="hx-fixed">
        {items.map((item) => (
          <div key={item.key}>
            <dt>{item.label}</dt>
            <dd>{describe(item.value)}</dd>
          </div>
        ))}
      </dl>
    </details>
  )
}

export default function RandomTab({ staffKey }: { staffKey: string }) {
  // The settings belong to the key they were fetched with: a changed key hides them until the new fetch answers.
  const [fetched, setFetched] = useState<{ key: string; config?: LabConfig; error?: string } | null>(null)
  const [values, setValues] = useState<Record<string, string>>({})
  const [phase, setPhase] = useState<Phase>({ kind: 'idle' })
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
          setValues((previous) => Object.fromEntries(loaded.controls.map((c) => [c.name, previous[c.name] ?? String(c.default)])))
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

  const problems = config ? Object.fromEntries(config.controls.map((c) => [c.name, problem(c, values[c.name] ?? '')])) : {}
  const valid = config !== null && Object.values(problems).every((item) => item === null)
  const body = config ? Object.fromEntries(config.controls.map((c) => [c.name, Number(values[c.name])])) : {}

  async function run(event: FormEvent) {
    event.preventDefault()
    if (!valid) return
    const ticket = ++latest.current
    setPhase({ kind: 'running' })
    try {
      const result = await labFetch<LabResult>('/lab/random', { method: 'POST', body: JSON.stringify(body) }, staffKey)
      if (ticket === latest.current) setPhase({ kind: 'done', result })
    } catch (error) {
      if (ticket === latest.current) setPhase({ kind: 'error', message: error instanceof Error ? error.message : 'The request failed' })
    }
  }

  const set = (name: string, text: string) => setValues((previous) => ({ ...previous, [name]: text }))
  const rows = Number(values.rows)
  // One pass of the model over the chosen rows; shown before the run and again while it runs.
  const seconds = config !== null && problems.rows === null ? estimateScoredSeconds(rows, 1, secondsPerPredictOf(config)) : null
  const estimate = seconds === null ? '' : `Scoring ${rows} generated visits takes ${roughly(seconds)}.${seconds > LONG_RUN_SECONDS ? ` ${LONG_RUN_SENTENCE}` : ''}`

  return (
    <div className="hx-tabbody">
      {staffKey.trim() === '' && (
        <p className="hx-callout" role="status">
          Enter the staff key above to load the settings. The key is kept in memory only.
        </p>
      )}
      {configError && <p className="hx-error" role="alert">{configError}</p>}
      {config && (
        <form className="hx-controls" onSubmit={run} aria-label="Random data settings" noValidate>
          <div className="hx-control-grid">
            {config.controls.map((spec) => {
              const text = values[spec.name] ?? ''
              const error = problems[spec.name]
              return (
                <div key={spec.name} className="hx-control">
                  <label htmlFor={`ctl-${spec.name}`}>{spec.label}</label>
                  <div className="hx-control-inputs">
                    <input
                      type="range"
                      aria-label={`${spec.label} slider`}
                      min={spec.min}
                      max={spec.max}
                      step={spec.step}
                      value={Number.isFinite(Number(text)) && text.trim() !== '' ? Math.min(Math.max(Number(text), spec.min), spec.max) : spec.default}
                      onChange={(event) => set(spec.name, event.target.value)}
                    />
                    <input
                      id={`ctl-${spec.name}`}
                      type="number"
                      inputMode="decimal"
                      min={spec.min}
                      max={spec.max}
                      step={spec.type === 'int' ? 1 : 'any'}
                      value={text}
                      aria-invalid={error !== null}
                      aria-describedby={`ctl-${spec.name}-help`}
                      onChange={(event) => set(spec.name, event.target.value)}
                    />
                  </div>
                  <p id={`ctl-${spec.name}-help`} className={error ? 'hx-error' : 'hx-muted'}>
                    {error ?? spec.help}
                  </p>
                </div>
              )
            })}
          </div>
          <Advanced items={config.advanced} />
          <div className="hx-actions">
            <button type="submit" className="hx-btn hx-btn-primary" disabled={!valid || phase.kind === 'running'}>
              {phase.kind === 'running' ? 'Running…' : 'Run on random data'}
            </button>
            {phase.kind === 'running' ? (
              <span className="hx-muted" role="status">
                {estimate === '' ? 'Scoring the generated visits through the model. This can take a while.' : `${estimate} Please wait.`}
              </span>
            ) : (
              estimate !== '' && (
                <span className="hx-muted" data-testid="run-estimate">
                  {estimate}
                </span>
              )
            )}
          </div>
        </form>
      )}
      {phase.kind === 'error' && <p className="hx-error" role="alert">{phase.message}</p>}
      {phase.kind === 'done' && (
        <>
          <p className="hx-banner hx-banner-synthetic" data-testid="label-banner">{phase.result.label}</p>
          {phase.result.warnings.length > 0 && (
            <div className="hx-warnings" role="alert">
              <strong>Warnings about these settings</strong>
              <ul>
                {phase.result.warnings.map((warning) => (
                  <li key={warning}>{warning}</li>
                ))}
              </ul>
            </div>
          )}
        </>
      )}
      <OutputsPanel panel={phase.kind === 'done' ? phase.result.panel : null} csvBody={phase.kind === 'done' ? phase.result.run.params : { tab: 'random' }} staffKey={staffKey} />
    </div>
  )
}
