import { Link } from 'react-router-dom'
import { ArrowRight, Hospital, UserRound } from 'lucide-react'

const STORAGE_KEY = 'opd.lastInterface'

type Choice = 'user' | 'hospital'

// localStorage is a convenience only: it can throw (private window, blocked site data), so every access is guarded.
function readLast(): Choice | null {
  try {
    const value = window.localStorage.getItem(STORAGE_KEY)
    return value === 'user' || value === 'hospital' ? value : null
  } catch {
    return null
  }
}

function remember(choice: Choice) {
  try {
    window.localStorage.setItem(STORAGE_KEY, choice)
  } catch {
    /* not persisted: the landing works the same without it */
  }
}

export default function Landing() {
  const last = readLast()
  return (
    <main className="hx-landing">
      <div className="hx-landing-inner">
        <p className="hx-eyebrow">OPD Pulse</p>
        <h1>How would you like to use OPD Pulse?</h1>
        <p className="hx-note" role="note">Synthetic data · not for clinical or real operational use</p>

        <div className="hx-cards">
          <Link
            to="/user"
            className={`hx-card${last === 'user' ? ' hx-card-last' : ''}`}
            aria-labelledby="card-user-title"
            aria-describedby="card-user-sub"
            onClick={() => remember('user')}
          >
            <span className="hx-card-icon"><UserRound size={26} aria-hidden="true" /></span>
            <strong id="card-user-title">User interface</strong>
            <span id="card-user-sub" className="hx-card-sub">Plan a visit, get a waiting-time estimate, range and what drives it</span>
            {last === 'user' && <span className="hx-card-badge">Last used</span>}
            <ArrowRight className="hx-card-arrow" size={20} aria-hidden="true" />
          </Link>

          <Link
            to="/hospital/real"
            className={`hx-card${last === 'hospital' ? ' hx-card-last' : ''}`}
            aria-labelledby="card-hospital-title"
            aria-describedby="card-hospital-sub"
            onClick={() => remember('hospital')}
          >
            <span className="hx-card-icon"><Hospital size={26} aria-hidden="true" /></span>
            <strong id="card-hospital-title">Hospital interface</strong>
            <span id="card-hospital-sub" className="hx-card-sub">Data, simulation, monitoring and how it works, for hospital and MLOps staff</span>
            {last === 'hospital' && <span className="hx-card-badge">Last used</span>}
            <ArrowRight className="hx-card-arrow" size={20} aria-hidden="true" />
          </Link>
        </div>
      </div>
    </main>
  )
}
