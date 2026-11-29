import { useEffect, useRef, useState, type FormEvent } from 'react'
import { Area, CartesianGrid, ComposedChart, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { labFetch } from './api'
import { LONG_RUN_SECONDS, LONG_RUN_SENTENCE, estimateSeconds, num, pct, roughly, secondsPerPredictOf } from './format'
import OutputsPanel, { ChartBlock, DataTable, Tile, Tiles } from './OutputsPanel'
import type { ControlSpec, LabConfig, SimDay, SimDirection, SimPresetId, SimulateConfig, SimulateResult } from './types'

const CONFIG_DELAY_MS = 400 // the settings are fetched shortly after the key stops changing, not once per keystroke

type Phase = { kind: 'idle' } | { kind: 'running'; visits: number; seconds: number } | { kind: 'error'; message: string } | { kind: 'done'; result: SimulateResult }

function problem(spec: ControlSpec, text: string): string | null {
  if (text.trim() === '' || !Number.isFinite(Number(text))) return 'Enter a number'
  const value = Number(text)
  if (spec.type === 'int' && !Number.isInteger(value)) return 'Enter a whole number'
  if (value < spec.min || value > spec.max) return `Between ${spec.min} and ${spec.max}`
  return null
}

const dayLabel = (day: number) => `Day ${day}`
const signedMin = (value: number) => `${value.toFixed(1)} min`

type ChartRow = { label: string; date: string; n: number; estimate: number; band: [number, number]; actual?: number }

/** Chart rows for the days of the run's own series. The actual mean is added ONLY when the run was revealed. */
function chartRows(series: SimDay[], reveal: boolean): ChartRow[] {
  return series.map((d) => ({
    label: dayLabel(d.day),
    date: d.date,
    n: d.n,
    estimate: d.mean_estimate,
    band: [d.mean_p10, d.mean_p90],
    ...(reveal && d.mean_actual !== undefined ? { actual: d.mean_actual } : {}),
  }))
}

function ChartTip({ active, payload }: { active?: boolean; payload?: ReadonlyArray<{ payload?: ChartRow }> }) {
  const row = payload?.[0]?.payload
  if (!active || !row) return null
  return (
    <div className="hx-tip">
      <div>
        <strong>{row.label}</strong> ({row.date}, {row.n} visits)
      </div>
      <div>Predicted mean: {num(row.estimate)} min</div>
      <div>
        Range (p10 to p90): {num(row.band[0])} to {num(row.band[1])} min
      </div>
      {row.actual !== undefined && <div>Actual mean (simulated): {num(row.actual)} min</div>}
    </div>
  )
}

function Legend({ reveal }: { reveal: boolean }) {
  return (
    <ul className="hx-legend" aria-label="Chart legend">
      <li>
        <span className="hx-swatch hx-swatch-line" style={{ background: 'var(--hx-series-2)' }} aria-hidden="true" />
        Predicted mean
      </li>
      <li>
        <span className="hx-swatch hx-swatch-band" style={{ background: 'var(--hx-series-2)' }} aria-hidden="true" />
        Range: mean p10 to p90
      </li>
      {reveal && (
        <li>
          <span className="hx-swatch hx-swatch-line" style={{ background: 'var(--hx-series-1)' }} aria-hidden="true" />
          Actual mean (simulated truth)
        </li>
      )}
    </ul>
  )
}

function ForecastChart({ series, reveal, over }: { series: SimDay[]; reveal: boolean; over: number }) {
  const rows = chartRows(series, reveal)
  const names = series.map((d) => dayLabel(d.day)).join(', ')
  return (
    <ChartBlock
      title="Forecast of the selected days (minutes)"
      chart={
        <div>
          <Legend reveal={reveal} />
          <div className="hx-chart-box" role="img" aria-label={`Chart of the mean predicted wait with its p10 to p90 range${reveal ? ' and the simulated actual mean' : ''} for ${names}`}>
            <ResponsiveContainer width="100%" height={300} initialDimension={{ width: 640, height: 300 }}>
              <ComposedChart data={rows} margin={{ top: 8, right: 16, bottom: 4, left: 0 }}>
                <CartesianGrid stroke="var(--hx-grid)" vertical={false} />
                <XAxis dataKey="label" tick={{ fontSize: 12 }} />
                <YAxis tick={{ fontSize: 12 }} unit=" min" width={64} domain={['auto', 'auto']} />
                <Tooltip content={<ChartTip />} />
                <Area type="monotone" dataKey="band" name="Range" stroke="none" fill="var(--hx-series-2)" fillOpacity={0.18} isAnimationActive={false} />
                <Line type="monotone" dataKey="estimate" name="Predicted mean" stroke="var(--hx-series-2)" strokeWidth={2} dot={{ r: 3 }} activeDot={{ r: 5 }} isAnimationActive={false} />
                {reveal && <Line type="monotone" dataKey="actual" name="Actual mean" stroke="var(--hx-series-1)" strokeWidth={2} dot={{ r: 3 }} activeDot={{ r: 5 }} isAnimationActive={false} />}
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>
      }
      table={
        <DataTable
          caption="Selected forecast days"
          head={['Day', 'Date', 'Visits', 'Predicted mean (min)', 'p10 mean (min)', 'p90 mean (min)', ...(reveal ? ['Actual mean (min)'] : []), `Predicted share over ${over} min`]}
          rows={series.map((d) => [
            dayLabel(d.day),
            d.date,
            d.n,
            num(d.mean_estimate),
            num(d.mean_p10),
            num(d.mean_p90),
            ...(reveal ? [d.mean_actual === undefined ? '—' : num(d.mean_actual)] : []),
            pct(d.share_over),
          ])}
        />
      }
    />
  )
}

function DirectionCard({ title, direction, change, changeLabel, over }: { title: string; direction: SimDirection | null; change: number | undefined; changeLabel: string; over: number }) {
  if (direction === null) return null
  return (
    <article className="hx-action-card" aria-label={title}>
      <h4>{title}</h4>
      <Tiles>
        <Tile label="Expected wait before" value={signedMin(direction.mean_before)} />
        <Tile label="Expected wait after" value={signedMin(direction.mean_after)} />
        <Tile label={changeLabel} value={change === undefined ? '—' : signedMin(Math.abs(change))} />
        <Tile label={`Over ${over} min, before → after`} value={`${pct(direction.share_over_before)} → ${pct(direction.share_over_after)}`} />
      </Tiles>
      <p className="hx-action-sentence">{direction.sentence}</p>
    </article>
  )
}

function ActionCard({ result }: { result: SimulateResult }) {
  const { action } = result
  return (
    <section className="hx-sim-block" aria-labelledby="sim-action-title">
      <h3 id="sim-action-title">What if you add or cut a doctor?</h3>
      <DirectionCard title="Add a doctor" direction={action.add} change={action.add?.minutes_saved} changeLabel="Minutes saved" over={action.over_minutes} />
      <DirectionCard title="Cut a doctor" direction={action.cut} change={action.cut?.minutes_added} changeLabel="Minutes added" over={action.over_minutes} />
      {action.notes.map((note) => (
        <p key={note} className="hx-muted">
          {note}
        </p>
      ))}
      <p className="hx-muted">
        {action.method} Based on {action.sample_rows} sampled visits of the selected days.
      </p>
    </section>
  )
}

function FlatCallout({ result }: { result: SimulateResult }) {
  const state = result.typical_state
  return (
    <aside className="hx-callout hx-flat" aria-labelledby="sim-flat-title">
      <h3 id="sim-flat-title">Why does the forecast go flat?</h3>
      <p>{result.flatness_note}</p>
      <p className="hx-muted">
        This run: Rolling was {result.rolling ? 'on' : 'off'}.
        {result.rolling && state.final_global_queue !== undefined ? ` The typical queue moved from ${num(state.global_queue)} to ${num(state.final_global_queue)} patients as days passed.` : ''}
      </p>
      <details>
        <summary>The typical state the forecast started from</summary>
        <DataTable
          caption={`Typical queue, staffing and consult time per wing, from the history (global queue ${num(state.global_queue)} patients)`}
          head={['Wing', 'Queue (patients)', 'Doctors', 'Consult (min)']}
          rows={state.by_wing.map((w) => [w.wing, num(w.queue), num(w.doctors), num(w.consult_min)])}
        />
        {state.wings_without_history.length > 0 && <p className="hx-muted">No history for {state.wings_without_history.join(', ')}: the global queue is used.</p>}
        <p className="hx-muted">{state.note}</p>
      </details>
    </aside>
  )
}

function Results({ result, staffKey }: { result: SimulateResult; staffKey: string }) {
  const { summary } = result
  const days = result.selected_days.map(dayLabel).join(', ')
  return (
    <>
      <p className="hx-banner hx-banner-synthetic" data-testid="label-banner">
        {result.label}
      </p>
      {result.warnings.length > 0 && (
        <div className="hx-warnings" role="alert">
          <strong>Notes about these settings</strong>
          <ul>
            {result.warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </div>
      )}
      <p className="hx-muted hx-run-line">
        Run {result.run.run_id} · {days} · Rolling {result.rolling ? 'on' : 'off'} · Truth {result.reveal ? 'revealed' : 'hidden'}
      </p>
      <Tiles>
        <Tile label="Typical queue assumed" value={`${num(summary.typical_queue)} patients`} hint="Mean patients ahead in the history, used for every forecast day (it adapts day by day when Rolling is on)" />
        <Tile label="Mean predicted wait, selected days" value={`${num(summary.mean_estimate)} min`} />
        <Tile label={`Expected share over ${summary.over_minutes} min`} value={pct(summary.share_over)} hint="Share of the forecast visits whose predicted wait is above the threshold" />
      </Tiles>
      <ForecastChart series={result.series} reveal={result.reveal} over={summary.over_minutes} />
      <FlatCallout result={result} />
      <ActionCard result={result} />
      {!result.reveal && <p className="hx-callout">Turn on Reveal the truth to compare with the simulated outcome.</p>}
      <OutputsPanel panel={result.reveal ? result.panel : null} csvBody={null} staffKey={staffKey} />
    </>
  )
}

export default function SimulateTab({ staffKey }: { staffKey: string }) {
  // The settings belong to the key they were fetched with: a changed key hides them until the new fetch answers.
  const [fetched, setFetched] = useState<{ key: string; config?: SimulateConfig; secondsPerPredict?: number; error?: string } | null>(null)
  const [values, setValues] = useState<Record<string, string>>({})
  const [preset, setPreset] = useState<SimPresetId | null>(null)
  const [deselected, setDeselected] = useState<ReadonlySet<number>>(new Set())
  const [rolling, setRolling] = useState(false)
  const [reveal, setReveal] = useState(false)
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
          setFetched({ key: staffKey, config: loaded.simulate, secondsPerPredict: secondsPerPredictOf(loaded) })
          setValues((previous) => Object.fromEntries(loaded.simulate.controls.map((c) => [c.name, previous[c.name] ?? String(c.default)])))
          setPreset((previous) => previous ?? loaded.simulate.default_preset)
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
  const horizon = Number(values.horizon_days)
  const horizonValid = config !== null && problems.horizon_days === null
  const dayCount = horizonValid ? horizon : 0
  const allDays = Array.from({ length: dayCount }, (_, index) => index + 1)
  const selected = allDays.filter((day) => !deselected.has(day))
  const perDay = Number(values.patients_per_day)
  const visits = horizonValid && problems.patients_per_day === null ? perDay * horizon : 0
  const overCap = config !== null && visits > config.sim_rows_max
  const capMessage = overCap
    ? `Too many visits to score: ${perDay} patients a day x ${horizon} forecast days = ${visits}, and at most ${config.sim_rows_max} can be scored in one run. Reduce the forecast days or the patients per day.`
    : null
  const valid = config !== null && Object.values(problems).every((item) => item === null) && !overCap && selected.length > 0 && preset !== null
  const running = phase.kind === 'running'

  function toggleDay(day: number) {
    if (selected.length === 1 && selected[0] === day) return // at least one day stays selected
    setDeselected((previous) => {
      const next = new Set(previous)
      if (next.has(day)) next.delete(day)
      else next.add(day)
      return next
    })
  }

  async function run(event: FormEvent) {
    event.preventDefault()
    if (!valid || config === null) return
    const body = {
      ...Object.fromEntries(config.controls.map((c) => [c.name, Number(values[c.name])])),
      preset,
      days: selected,
      rolling,
      reveal,
    }
    const ticket = ++latest.current
    setPhase({ kind: 'running', visits, seconds: estimateSeconds(visits, config.action_sample, fetched?.secondsPerPredict) })
    try {
      const result = await labFetch<SimulateResult>('/lab/simulate', { method: 'POST', body: JSON.stringify(body) }, staffKey)
      if (ticket === latest.current) setPhase({ kind: 'done', result })
    } catch (error) {
      if (ticket === latest.current) setPhase({ kind: 'error', message: error instanceof Error ? error.message : 'The request failed' })
    }
  }

  const set = (name: string, text: string) => setValues((previous) => ({ ...previous, [name]: text }))
  const chosen = config?.presets.find((item) => item.id === preset)

  return (
    <div className="hx-tabbody">
      {staffKey.trim() === '' && (
        <p className="hx-callout" role="status">
          Enter the staff key above to load the settings. The key is kept in memory only.
        </p>
      )}
      {configError && (
        <p className="hx-error" role="alert">
          {configError}
        </p>
      )}
      {config && (
        <form className="hx-controls" onSubmit={run} aria-label="Simulate my hospital settings" noValidate>
          <p className="hx-muted">
            Describe your hospital. The lab generates its past (history, not scored) and its future days, forecasts the future days
            with the real model, and can show the simulated outcome next to the forecast.
          </p>
          <div role="group" aria-label="Preset" className="hx-presets">
            {config.presets.map((item) => (
              <button key={item.id} type="button" className="hx-btn hx-preset" aria-pressed={preset === item.id} onClick={() => setPreset(item.id)}>
                {item.label}
              </button>
            ))}
          </div>
          {chosen && <p className="hx-muted">{chosen.help}</p>}

          <div className="hx-control-grid">
            {config.controls.map((spec) => {
              const text = values[spec.name] ?? ''
              const error = problems[spec.name]
              return (
                <div key={spec.name} className="hx-control">
                  <label htmlFor={`sim-${spec.name}`}>{spec.label}</label>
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
                      id={`sim-${spec.name}`}
                      type="number"
                      inputMode="decimal"
                      min={spec.min}
                      max={spec.max}
                      step={spec.type === 'int' ? 1 : 'any'}
                      value={text}
                      aria-invalid={error !== null}
                      aria-describedby={`sim-${spec.name}-help`}
                      onChange={(event) => set(spec.name, event.target.value)}
                    />
                  </div>
                  <p id={`sim-${spec.name}-help`} className={error ? 'hx-error' : 'hx-muted'}>
                    {error ?? `Range ${spec.min} to ${spec.max}. ${spec.help}`}
                  </p>
                </div>
              )
            })}
          </div>

          <fieldset className="hx-days">
            <legend>Days to chart and judge</legend>
            {allDays.length === 0 ? (
              <p className="hx-muted">Set the forecast days above to pick days.</p>
            ) : (
              <div className="hx-day-chips">
                {allDays.map((day) => (
                  <button key={day} type="button" className="hx-btn hx-day-chip" aria-pressed={!deselected.has(day)} onClick={() => toggleDay(day)}>
                    {dayLabel(day)}
                  </button>
                ))}
              </div>
            )}
            <p className="hx-muted">At least one day stays selected. Only the selected days are charted and counted.</p>
          </fieldset>

          <div className="hx-toggles">
            <label>
              <input type="checkbox" checked={rolling} onChange={(event) => setRolling(event.target.checked)} />
              <span>Rolling (feed actual outcomes back as days pass)</span>
            </label>
            <label>
              <input type="checkbox" checked={reveal} onChange={(event) => setReveal(event.target.checked)} />
              <span>Reveal the truth</span>
            </label>
          </div>

          {capMessage && (
            <p className="hx-error" role="alert">
              {capMessage}
            </p>
          )}
          <div className="hx-actions">
            <button type="submit" className="hx-btn hx-btn-primary" disabled={!valid || running}>
              {running ? 'Running…' : 'Run simulation'}
            </button>
            {running && (
              <span className="hx-progress" role="status">
                <span className="hx-spinner" aria-hidden="true" />
                Scoring about {phase.visits} visits through the model ({roughly(phase.seconds)}). Please wait.{phase.seconds > LONG_RUN_SECONDS ? ` ${LONG_RUN_SENTENCE}` : ''}
              </span>
            )}
          </div>
        </form>
      )}
      {phase.kind === 'error' && (
        <p className="hx-error" role="alert">
          {phase.message}
        </p>
      )}
      {phase.kind === 'done' ? <Results result={phase.result} staffKey={staffKey} /> : <OutputsPanel panel={null} csvBody={null} staffKey={staffKey} />}
    </div>
  )
}
