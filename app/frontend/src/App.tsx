import { useEffect, useState, type FormEvent } from 'react'
import { Activity, Clock3, HeartPulse, Stethoscope, Users } from 'lucide-react'
import './App.css'

type PredictionPayload = {
  patients_ahead: number
  doctors_on_duty: number
  arrival_hour: number
  avg_consult_min: number
  lab_tests_pending: number
  distance_km: number
  department: 'General' | 'Orthopaedics' | 'Paediatrics'
  wing: 'Old Wing' | 'New Wing' | 'Annexe'
}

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

function App() {
  const [payload, setPayload] = useState(initialPayload)
  const [prediction, setPrediction] = useState<number | null>(null)
  const [apiStatus, setApiStatus] = useState<'checking' | 'online' | 'offline'>('checking')
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    fetch(`${API_URL}/health`)
      .then((response) => {
        if (!response.ok) throw new Error('API health check failed')
        return response.json()
      })
      .then(() => setApiStatus('online'))
      .catch(() => setApiStatus('offline'))
  }, [])

  const updateNumber = (field: keyof PredictionPayload, value: string) => {
    setPayload((current) => ({ ...current, [field]: Number(value) }))
  }

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    setLoading(true)
    setError('')
    setPrediction(null)

    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })

      if (!response.ok) {
        const detail = await response.json().catch(() => null)
        throw new Error(detail?.detail?.[0]?.msg || 'The prediction request failed')
      }

      const result = await response.json()
      setPrediction(Number(result.prediction))
      setApiStatus('online')
    } catch (requestError) {
      setApiStatus('offline')
      setError(requestError instanceof Error ? requestError.message : 'Unable to reach the prediction API')
    } finally {
      setLoading(false)
    }
  }

  const waitLabel = prediction === null
    ? 'Waiting time'
    : prediction < 45
      ? 'Low wait'
      : prediction < 90
        ? 'Moderate wait'
        : 'High wait'

  return (
    <main className="app-shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark"><HeartPulse size={22} /></span>
          <div>
            <strong>OPD Pulse</strong>
            <span>Guwahati District Hospital</span>
          </div>
        </div>
        <div className={`status status-${apiStatus}`}>
          <span />
          {apiStatus === 'checking' ? 'Checking API' : apiStatus === 'online' ? 'API online' : 'API offline'}
        </div>
      </header>

      <section className="content">
        <div className="intro">
          <p className="eyebrow"><Activity size={14} /> Live OPD estimate</p>
          <h1>Plan your visit, <em>before you wait.</em></h1>
          <p>Enter the current OPD conditions to estimate waiting time for your department.</p>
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
                  <input type="number" min="0" max="150" value={payload.patients_ahead} onChange={(event) => updateNumber('patients_ahead', event.target.value)} required />
                </div>
              </label>

              <label>
                <span>Doctors on duty</span>
                <div className="input-wrap">
                  <Stethoscope size={17} />
                  <input type="number" min="0" value={payload.doctors_on_duty} onChange={(event) => updateNumber('doctors_on_duty', event.target.value)} required />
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
                <input type="number" min="0" step="0.1" value={payload.avg_consult_min} onChange={(event) => updateNumber('avg_consult_min', event.target.value)} required />
              </label>

              <label>
                <span>Lab tests pending</span>
                <input type="number" min="0" value={payload.lab_tests_pending} onChange={(event) => updateNumber('lab_tests_pending', event.target.value)} required />
              </label>

              <label>
                <span>Distance (km)</span>
                <input type="number" min="0" step="0.1" value={payload.distance_km} onChange={(event) => updateNumber('distance_km', event.target.value)} required />
              </label>

              <label>
                <span>Department</span>
                <select value={payload.department} onChange={(event) => setPayload((current) => ({ ...current, department: event.target.value as PredictionPayload['department'] }))}>
                  <option>General</option>
                  <option>Orthopaedics</option>
                  <option>Paediatrics</option>
                </select>
              </label>

              <label>
                <span>Wing</span>
                <select value={payload.wing} onChange={(event) => setPayload((current) => ({ ...current, wing: event.target.value as PredictionPayload['wing'] }))}>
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
              <span>Estimated wait</span>
              <span className={prediction === null ? 'result-state' : 'result-state active'}>{waitLabel}</span>
            </div>
            <div className="result-value">
              <strong>{prediction === null ? '—' : Math.round(prediction)}</strong>
              {prediction !== null && <span>minutes</span>}
            </div>
            <div className="result-track">
              <div style={{ width: `${prediction === null ? 0 : Math.min(100, Math.max(8, (prediction / 120) * 100))}%` }} />
            </div>
            <div className="result-note">
              <Clock3 size={18} />
              <p>
                {prediction === null
                  ? 'Complete the form to receive an estimate.'
                  : `Based on ${payload.patients_ahead} patients ahead in ${payload.department}.`}
              </p>
            </div>
          </aside>
        </div>
      </section>
    </main>
  )
}

export default App
