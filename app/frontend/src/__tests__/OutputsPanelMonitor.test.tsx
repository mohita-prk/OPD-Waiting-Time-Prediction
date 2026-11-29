import { render, within } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import OutputsPanel from '../pages/hospital/OutputsPanel'
import { PANEL } from './labFixtures'
import { CHAMPION, DRIFT } from './monitorFixtures'

const section = (container: HTMLElement, id: string) => container.querySelector(`section#${id}`) as HTMLElement

describe('OutputsPanel with monitoring data', () => {
  it('renders the drift section from the data when it is given', () => {
    const { container } = render(<OutputsPanel panel={{ ...PANEL, drift: DRIFT }} />)
    const drift = within(section(container, 'drift'))
    expect(drift.queryByText(/Shown in the Monitoring tab/)).not.toBeInTheDocument()
    expect(drift.getByRole('table', { name: /PSI per feature/ })).toBeInTheDocument()
    expect(drift.getByTestId('worst-segment')).toHaveTextContent('Department: Orthopaedics')
    expect(drift.getByRole('heading', { level: 3, name: 'Concept drift (the errors by segment)' })).toBeInTheDocument()
  })

  it('renders the champion section from the data when it is given', () => {
    const { container } = render(<OutputsPanel panel={{ ...PANEL, champion: CHAMPION }} />)
    const champion = within(section(container, 'champion'))
    expect(champion.queryByText(/Shown in the Monitoring tab/)).not.toBeInTheDocument()
    expect(champion.getByTestId('champion-decision')).toHaveTextContent('KEEP the champion')
    expect(champion.getByTestId('retrain-decision')).toHaveTextContent('Retrain recommended')
  })

  it('keeps "Shown in the Monitoring tab" for drift and champion when they are null, and the other tabs look the same', () => {
    const { container } = render(<OutputsPanel panel={PANEL} />)
    expect(within(section(container, 'drift')).getByText('Shown in the Monitoring tab')).toBeInTheDocument()
    expect(within(section(container, 'champion')).getByText('Shown in the Monitoring tab')).toBeInTheDocument()
    expect(within(section(container, 'latency')).queryByText(/Challenger median/)).not.toBeInTheDocument()
    expect(container.querySelectorAll('section.hx-section')).toHaveLength(9)
  })

  it('shows the challenger latency beside the champion only when the panel carries it', () => {
    const latency = { ...PANEL.latency!, challenger: { p50_ms: 20, p95_ms: 27, rows_per_s: 48, n: 150 } }
    const { container } = render(<OutputsPanel panel={{ ...PANEL, latency }} />)
    expect(within(section(container, 'latency')).getByText('Challenger median (p50)').nextSibling).toHaveTextContent('20.0 ms')
  })
})
