import { useCallback, useEffect, useRef, useState } from 'react'
import { labFetch } from './api'
import OutputsPanel from './OutputsPanel'
import type { LabConfig, LabResult } from './types'

type State =
  | { kind: 'idle' }
  | { kind: 'loading' }
  | { kind: 'unavailable'; reason: string }
  | { kind: 'error'; message: string }
  | { kind: 'done'; result: LabResult }

export default function RealTab({ staffKey }: { staffKey: string }) {
  const [state, setState] = useState<State>({ kind: 'idle' })
  const latest = useRef(0) // a late answer of an older request must not overwrite a newer one

  const load = useCallback(async () => {
    const ticket = ++latest.current
    setState({ kind: 'loading' })
    try {
      const config = await labFetch<LabConfig>('/lab/config', {}, staffKey)
      if (!config.data.real_backtest.available) {
        if (ticket === latest.current) setState({ kind: 'unavailable', reason: config.data.real_backtest.reason ?? 'Reference data not bundled' })
        return
      }
      const result = await labFetch<LabResult>('/lab/real', {}, staffKey)
      if (ticket === latest.current) setState({ kind: 'done', result })
    } catch (error) {
      if (ticket === latest.current) setState({ kind: 'error', message: error instanceof Error ? error.message : 'The request failed' })
    }
  }, [staffKey])

  // Opening the tab with a key already entered loads straight away; typing a key does not fire a request per keystroke.
  useEffect(() => {
    if (staffKey) void load()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const hasKey = staffKey.trim() !== ''
  return (
    <div className="hx-tabbody">
      {!hasKey && (
        <p className="hx-callout" role="status">
          Enter the staff key above to load the project&apos;s labelled history. The key is kept in memory only.
        </p>
      )}
      {hasKey && (
        <div className="hx-actions">
          <button type="button" className="hx-btn hx-btn-primary" onClick={() => void load()} disabled={state.kind === 'loading'}>
            {state.kind === 'done' ? 'Reload results' : 'Load results'}
          </button>
          {state.kind === 'loading' && <span className="hx-muted" role="status">Loading the backtest and timing the model…</span>}
        </div>
      )}
      {state.kind === 'error' && <p className="hx-error" role="alert">{state.message}</p>}
      {state.kind === 'unavailable' && <p className="hx-error" role="alert">Reference data not bundled: {state.reason}</p>}
      {state.kind === 'done' && (
        <>
          <p className="hx-banner" data-testid="label-banner">{state.result.label}</p>
          {state.result.warnings.length > 0 && (
            <ul className="hx-warnings" role="alert">
              {state.result.warnings.map((warning) => (
                <li key={warning}>{warning}</li>
              ))}
            </ul>
          )}
        </>
      )}
      <OutputsPanel panel={state.kind === 'done' ? state.result.panel : null} csvBody={{ tab: 'real' }} staffKey={staffKey} />
    </div>
  )
}
