import { Link } from 'react-router-dom'
import { ArrowLeftRight, HeartPulse } from 'lucide-react'
import { apiStatusText, useApiStatus } from '../hooks/useApiStatus'

type Chip = { label: string; hint: string; href?: string }

const USER_CHIPS: Chip[] = [
  { label: 'Estimate', hint: 'The number of minutes to plan for.' },
  { label: '80% range', hint: 'The range the wait should fall in about 8 times out of 10.' },
  { label: 'What drives it', hint: 'Which factors add or remove minutes compared with a typical visit.' },
  { label: 'Warnings', hint: 'Notes when your inputs are unusual or a backup model answered.' },
]

const HOSPITAL_CHIPS: Chip[] = [
  { label: 'Regression', hint: 'How far off the predicted minutes are: average error, bias, share within 5 and 10 minutes.', href: '#regression' },
  { label: 'Classification', hint: 'Low, moderate and high wait classes: confusion matrix, precision, recall and F1.', href: '#classification' },
  { label: 'Sure / Unsure / Wrong', hint: 'Each prediction judged after the fact by its error size, not a confidence score.', href: '#sure-unsure-wrong' },
  { label: 'Worst misses', hint: 'The ten predictions that were furthest from the real wait.', href: '#worst-misses' },
  { label: 'Charts + CSV', hint: 'Predicted versus actual over time, and the table to download.', href: '#charts' },
  { label: 'Latency', hint: 'How fast predictions are returned, median and slowest 5%.', href: '#latency' },
  { label: 'Drift + segments', hint: 'Whether current inputs differ from training, and which groups are served worst.', href: '#drift' },
  { label: 'Champion / challenger', hint: 'Whether a new model beats the current one on the same rows.', href: '#champion' },
  { label: 'Run IDs', hint: 'A fingerprint of the settings, seed, model and data, to reproduce a result.', href: '#run-ids' },
]

function ApiPill() {
  const api = useApiStatus()
  return (
    <div className={`status status-${api.state === 'degraded' ? 'checking' : api.state}`}>
      <span />
      {apiStatusText(api)}
    </div>
  )
}

export default function OutputsHeader({ mode }: { mode: 'user' | 'hospital' }) {
  const chips = mode === 'user' ? USER_CHIPS : HOSPITAL_CHIPS
  return (
    <header className={`hx-header hx-header--${mode}`}>
      <div className="hx-header-row">
        {/* the user page already shows the brand in its own top bar, so only hospital mode repeats it here */}
        {mode === 'hospital' && (
          <span className="hx-brand">
            <HeartPulse size={18} aria-hidden="true" />
            OPD Pulse
          </span>
        )}
        <div className="hx-header-actions">
          {mode === 'hospital' && <ApiPill />}
          <Link to="/" className="hx-switch">
            <ArrowLeftRight size={15} aria-hidden="true" />
            Switch interface
          </Link>
        </div>
      </div>
      <div className="hx-chips" role="group" aria-labelledby="hx-chips-label">
        <span id="hx-chips-label" className="hx-chips-label">Outputs you get:</span>
        <ul>
          {chips.map((chip) => (
            <li key={chip.label}>
              {chip.href ? (
                <a className="hx-chip" href={chip.href} title={chip.hint}>{chip.label}</a>
              ) : (
                <span className="hx-chip" title={chip.hint}>{chip.label}</span>
              )}
            </li>
          ))}
        </ul>
      </div>
    </header>
  )
}
