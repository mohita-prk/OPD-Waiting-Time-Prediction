import { useEffect, useState, type FormEvent } from 'react'
import { Activity, CheckCircle2, Clock3, HeartPulse, Info, Stethoscope, TriangleAlert, Users } from 'lucide-react'
import './App.css'

type Department = 'General' | 'Orthopaedics' | 'Paediatrics'
type Wing = 'Old Wing' | 'New Wing' | 'Annexe'

type PredictionPayload = {
  patients_ahead: number
  doctors_on_duty: number
  arrival_hour: number
  avg_consult_min: number
  lab_tests_pending: number
  distance_km: number
  department: Department
  wing: Wing
}

type Driver = { key: string; factor: string; minutes: number }

type Prediction = {
  request_id: string
  estimate: number
  range: { low: number; high: number; confidence: number }
  median: number
  baseline_minutes: number | null
  drivers: Driver[]
  model_version: string
  model_kind: string
  status: string
  warnings: string[]
}

type ApiState = { state: 'checking' | 'online' | 'degraded' | 'offline'; version?: string; database?: string }

const initialPayload: PredictionPayload = {
  patients_ahead: 20,
  doctors_on_duty: 4,
  arrival_hour: 10,
  avg_consult_min: 12.5,
  lab_tests_pending: 8,
  distance_km: 12.4,
  department: 'General',
  wing: 'Old Wing',
}

const API_URL = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, '') || 'http://localhost:8000'

const waitLabel = (minutes: number | null) =>
  minutes === null ? 'Waiting time' : minutes < 45 ? 'Low wait' : minutes < 90 ? 'Moderate wait' : 'High wait'

const signed = (value: number) => `${value >= 0 ? '+' : '−'}${Math.abs(Math.round(value))} min`

async function errorMessage(response: Response): Promise<string> {
  const body = await response.json().catch(() => null)
  const detail = body?.detail
  if (Array.isArray(detail) && detail.length > 0) {
    const field = String(detail[0]?.loc?.slice(-1)?.[0] ?? '').replace(/_/g, ' ')
    return field ? `${field}: ${detail[0].msg}` : String(detail[0].msg)
  }
  return typeof detail === 'string' ? detail : 'The request failed'
}

function RangeBar({ low, high, estimate }: { low: number; high: number; estimate: number }) {
  const scaleMax = Math.max(60, Math.ceil((high * 1.15) / 10) * 10)
  const pct = (minutes: number) => `${Math.min(100, Math.max(0, (minutes / scaleMax) * 100))}%`
  return (
    <div className="range" role="img" aria-label={`Likely wait between ${Math.round(low)} and ${Math.round(high)} minutes, plan for ${Math.round(estimate)}`}>
      <div className="range-track">
        <div className="range-fill" style={{ left: pct(low), width: `calc(${pct(high)} - ${pct(low)})` }} />
        <div className="range-marker" style={{ left: pct(estimate) }} />
      </div>
      <div className="range-scale">
        <span>0</span>
        <span>{scaleMax} min</span>
      </div>
    </div>
  )
}

function Drivers({ prediction }: { prediction: Prediction }) {
  const shown = prediction.drivers.filter((driver) => Math.abs(driver.minutes) >= 0.5)
  const biggest = Math.max(10, ...shown.map((driver) => Math.abs(driver.minutes)))
  return (
    <section className="drivers-card" aria-label="What drives this estimate">
      <div className="section-heading">
        <Info size={20} />
        <div>
          <h2>What drives this estimate</h2>
          <p>Minutes added or removed compared with a typical visit</p>
        </div>
      </div>
      {prediction.baseline_minutes === null ? (
        <p className="muted">Detailed drivers are not available while the backup model is answering.</p>
      ) : (
        <>
          <div className="driver-row driver-base">
            <span>Typical visit</span>
            <strong>{Math.round(prediction.baseline_minutes)} min</strong>
          </div>
          {shown.map((driver) => (
            <div className="driver-row" key={driver.key}>
              <span>{driver.factor}</span>
              <div className="driver-bar" aria-hidden="true">
                <div
                  className={driver.minutes >= 0 ? 'driver-fill up' : 'driver-fill down'}
                  style={{ width: `${(Math.abs(driver.minutes) / biggest) * 100}%` }}
                />
              </div>
              <strong className={driver.minutes >= 0 ? 'up' : 'down'}>{signed(driver.minutes)}</strong>
            </div>
          ))}
          <div className="driver-row driver-total">
            <span>Your estimate</span>
            <strong>{Math.round(prediction.estimate)} min</strong>
          </div>
        </>
      )}
    </section>
  )
}

function App() {
  const [payload, setPayload] = useState(initialPayload)
  const [prediction, setPrediction] = useState<Prediction | null>(null)
  const [api, setApi] = useState<ApiState>({ state: 'checking' })
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [actual, setActual] = useState('')
  const [feedbackNote, setFeedbackNote] = useState('')
  const [feedbackSent, setFeedbackSent] = useState(false)
  const [staffKey, setStaffKey] = useState('') // kept in memory only: never stored, never put in the URL

  useEffect(() => {
    fetch(`${API_URL}/ready`)
      .then(async (response) => {
        if (!response.ok) throw new Error('not ready')
        const body = await response.json()
        setApi({ state: body.status === 'degraded' ? 'degraded' : 'online', version: body.model_version, database: body.database })
      })
      .catch(() => setApi({ state: 'offline' }))
  }, [])

  const updateNumber = (field: keyof PredictionPayload, value: string) => {
    setPayload((current) => ({ ...current, [field]: Number(value) }))
  }

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    setLoading(true)
    setError('')
    setPrediction(null)
    setFeedbackSent(false)
    setFeedbackNote('')
    setActual('')

    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
      if (!response.ok) throw new Error(await errorMessage(response))
      const result: Prediction = await response.json()
      setPrediction(result)
      setApi({ state: result.status === 'degraded' ? 'degraded' : 'online', version: result.model_version })
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : 'Unable to reach the prediction API')
      if (requestError instanceof TypeError) setApi({ state: 'offline' })
    } finally {
      setLoading(false)
    }
  }

  const sendFeedback = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    if (!prediction) return
    setFeedbackNote('')
    try {
      const response = await fetch(`${API_URL}/feedback`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', ...(staffKey ? { 'X-API-Key': staffKey } : {}) },
        body: JSON.stringify({ request_id: prediction.request_id, actual_wait_min: Number(actual) }),
      })
      if (!response.ok) throw new Error(await errorMessage(response))
      const result = await response.json()
      setFeedbackSent(true)
      setFeedbackNote(
        `Recorded. The model was off by ${signed(result.error_minutes)}; the correction for ${payload.wing} is now ${signed(result.wing_correction_minutes)}.`,
      )
    } catch (requestError) {
      setFeedbackNote(requestError instanceof Error ? requestError.message : 'Could not send feedback')
    }
  }

  const estimate = prediction?.estimate ?? null
  const statusText =
    api.state === 'checking'
      ? 'Checking API'
      : api.state === 'online'
        ? `API online · model ${api.version ?? ''}${api.database === 'unavailable' ? ' · live corrections paused' : ''}`
        : api.state === 'degraded'
          ? 'Backup model active'
          : 'API offline'

  return (
    <main className="app-shell">
      <div className="synthetic-banner" role="note">Synthetic data · not for clinical or real operational use</div>
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark"><HeartPulse size={22} /></span>
          <div>
            <strong>OPD Pulse</strong>
            <span>Guwahati District Hospital</span>
          </div>
        </div>
        <div className={`status status-${api.state === 'degraded' ? 'checking' : api.state}`}>
          <span />
          {statusText}
        </div>
      </header>

      <section className="content">
        <div className="intro">
          <p className="eyebrow"><Activity size={14} /> Live OPD estimate</p>
          <h1>Plan your visit, <em>before you wait.</em></h1>
          <p>Enter the current OPD conditions to estimate the waiting time, with a range you can plan around.</p>
        </div>

        <div className="workspace">
          <form className="prediction-form" onSubmit={submit}>
            <div className="section-heading">
              <Stethoscope size={20} />
              <div>
                <h2>Visit details</h2>
                <p>All fields are required</p>
              </div>
            </div>

            <div className="field-grid">
              <label>
                <span>Patients ahead</span>
                <div className="input-wrap">
                  <Users size={17} />
                  <input type="number" min="0" max="300" value={payload.patients_ahead} onChange={(event) => updateNumber('patients_ahead', event.target.value)} required />
                </div>
              </label>

              <label>
                <span>Doctors on duty</span>
                <div className="input-wrap">
                  <Stethoscope size={17} />
                  <input type="number" min="1" max="30" value={payload.doctors_on_duty} onChange={(event) => updateNumber('doctors_on_duty', event.target.value)} required />
                </div>
              </label>

              <label>
                <span>Arrival hour</span>
                <div className="input-wrap">
                  <Clock3 size={17} />
                  <input type="number" min="0" max="23" value={payload.arrival_hour} onChange={(event) => updateNumber('arrival_hour', event.target.value)} required />
                </div>
              </label>

              <label>
                <span>Average consultation (min)</span>
                <input type="number" min="0.5" max="180" step="0.1" value={payload.avg_consult_min} onChange={(event) => updateNumber('avg_consult_min', event.target.value)} required />
              </label>

              <label>
                <span>Lab tests pending</span>
                <input type="number" min="0" max="300" value={payload.lab_tests_pending} onChange={(event) => updateNumber('lab_tests_pending', event.target.value)} required />
              </label>

              <label>
                <span>Distance (km)</span>
                <input type="number" min="0" max="200" step="0.1" value={payload.distance_km} onChange={(event) => updateNumber('distance_km', event.target.value)} required />
              </label>

              <label>
                <span>Department</span>
                <select value={payload.department} onChange={(event) => setPayload((current) => ({ ...current, department: event.target.value as Department }))}>
                  <option>General</option>
                  <option>Orthopaedics</option>
                  <option>Paediatrics</option>
                </select>
              </label>

              <label>
                <span>Wing</span>
                <select value={payload.wing} onChange={(event) => setPayload((current) => ({ ...current, wing: event.target.value as Wing }))}>
                  <option>Old Wing</option>
                  <option>New Wing</option>
                  <option>Annexe</option>
                </select>
              </label>
            </div>

            {error && <div className="error-message" role="alert">{error}</div>}

            <button type="submit" disabled={loading}>
              {loading ? 'Calculating…' : 'Predict waiting time'}
              <span aria-hidden="true">→</span>
            </button>
          </form>

          <aside className="result-card" aria-live="polite">
            <div className="result-top">
              <span>Plan for about</span>
              <span className={estimate === null ? 'result-state' : 'result-state active'}>{waitLabel(estimate)}</span>
            </div>
            <div className="result-value">
              <strong data-testid="estimate">{estimate === null ? '—' : Math.round(estimate)}</strong>
              {estimate !== null && <span>minutes</span>}
            </div>
            {prediction ? (
              <>
                <RangeBar low={prediction.range.low} high={prediction.range.high} estimate={prediction.estimate} />
                <p className="range-caption">
                  Likely between <strong>{Math.round(prediction.range.low)}</strong> and <strong>{Math.round(prediction.range.high)}</strong> minutes
                  ({Math.round(prediction.range.confidence * 100)}% range) · estimate only
                </p>
              </>
            ) : (
              <div className="result-note">
                <Clock3 size={18} />
                <p>Complete the form to receive an estimate with a range.</p>
              </div>
            )}
          </aside>
        </div>

        {prediction && prediction.warnings.length > 0 && (
          <div className="warnings" role="note">
            <TriangleAlert size={18} />
            <div>
              {prediction.warnings.map((warning) => (
                <p key={warning}>{warning}</p>
              ))}
            </div>
          </div>
        )}

        {prediction && (
          <div className="secondary">
            <Drivers prediction={prediction} />
            <section className="feedback-card" aria-label="Report your actual wait">
              <div className="section-heading">
                <CheckCircle2 size={20} />
                <div>
                  <h2>Help us stay accurate</h2>
                  <p>After your visit, tell us how long you really waited</p>
                </div>
              </div>
              <form onSubmit={sendFeedback}>
                <label>
                  <span>Actual wait (minutes)</span>
                  <input type="number" min="0.5" max="600" step="0.5" value={actual} onChange={(event) => setActual(event.target.value)} required disabled={feedbackSent} />
                </label>
                <label>
                  <span>Staff key (needed to record feedback)</span>
                  <input type="password" autoComplete="off" value={staffKey} onChange={(event) => setStaffKey(event.target.value)} disabled={feedbackSent} />
                </label>
                <button type="submit" disabled={feedbackSent || actual === ''}>{feedbackSent ? 'Thank you' : 'Send'}</button>
              </form>
              {feedbackNote && <p className="feedback-note" role="status">{feedbackNote}</p>}
            </section>
          </div>
        )}
      </section>
    </main>
  )
}

export default App
