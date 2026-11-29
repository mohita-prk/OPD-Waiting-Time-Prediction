import { useState } from 'react'
import { Navigate, NavLink, useParams } from 'react-router-dom'
import HowItWorks from './HowItWorks'
import MonitorTab from './MonitorTab'
import RandomTab from './RandomTab'
import RealTab from './RealTab'
import SimulateTab from './SimulateTab'
import { DEFAULT_TAB, HOSPITAL_TABS, isHospitalTab } from './types'

export default function HospitalApp() {
  const { tab } = useParams()
  const [staffKey, setStaffKey] = useState('') // kept in memory only: never stored, never put in the URL

  if (tab === undefined || !isHospitalTab(tab)) return <Navigate to={`/hospital/${DEFAULT_TAB}`} replace />

  return (
    <main className="hx-hospital">
      <div className="hx-hospital-inner">
        <div className="hx-hospital-top">
          <h1>Hospital interface</h1>
          <label className="hx-key">
            <span>Staff key</span>
            <input type="password" autoComplete="off" value={staffKey} onChange={(event) => setStaffKey(event.target.value)} />
          </label>
        </div>

        <nav className="hx-tabs" aria-label="Hospital sections">
          {HOSPITAL_TABS.map((item) => (
            <NavLink key={item.id} to={`/hospital/${item.id}`} className="hx-tab">
              {item.label}
            </NavLink>
          ))}
        </nav>

        {tab === 'real' && <RealTab staffKey={staffKey} />}
        {tab === 'random' && <RandomTab staffKey={staffKey} />}
        {tab === 'simulate' && <SimulateTab staffKey={staffKey} />}
        {tab === 'monitor' && <MonitorTab staffKey={staffKey} />}
        {tab === 'how' && <HowItWorks />}
      </div>
    </main>
  )
}
