import { render, screen, within } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import HowItWorks from '../pages/hospital/HowItWorks'
import { renderApp } from './helpers'

const HEADINGS = [
  'Data flow',
  'What the model is',
  'How one prediction is made',
  'Seen and unseen situations',
  'What the model cannot do',
  'How monitoring triggers a retrain',
  'Where synthetic and real data are used',
]

describe('How it works', () => {
  it('renders the data-flow diagram as an image with a title and a description', () => {
    render(<HowItWorks />)
    const diagram = screen.getByRole('img', { name: 'Data flow of OPD Pulse, from data to retraining' })
    expect(diagram.querySelector('title')).toHaveTextContent('Data flow of OPD Pulse, from data to retraining')
    expect(diagram.querySelector('desc')).toHaveTextContent(/hybrid model \(linear baseline plus quantile boosting\)/)
    const steps = Array.from(diagram.querySelectorAll('.hx-flow-title')).map((node) => node.textContent)
    expect(steps).toEqual([
      'Data', 'Validate', 'Clean', 'Features', 'Hybrid model', 'Conformal range', 'API', 'Logs and feedback', 'Monitoring', 'Retrain / promotion gate',
    ])
  })

  it('has a heading for every section', () => {
    render(<HowItWorks />)
    expect(screen.getAllByRole('heading', { level: 2 }).map((heading) => heading.textContent)).toEqual(HEADINGS)
  })

  it('says the model is trained and lists the eight inputs of the worked example', () => {
    render(<HowItWorks />)
    expect(screen.getByText(/trained model, not a rule/)).toBeInTheDocument()
    const table = screen.getByRole('table', { name: /The eight inputs of one example request/ })
    expect(within(table).getAllByRole('row')).toHaveLength(9)
    for (const name of ['patients_ahead', 'doctors_on_duty', 'arrival_hour', 'avg_consult_min', 'lab_tests_pending', 'distance_km', 'department', 'wing']) {
      expect(within(table).getByRole('rowheader', { name })).toBeInTheDocument()
    }
  })

  it('names the source file of every sourced section and states that the labelled history is synthetic', () => {
    render(<HowItWorks />)
    const sources = Array.from(document.querySelectorAll('.hx-source-line')).map((node) => node.textContent)
    expect(sources).toHaveLength(7)
    expect(sources.filter((text) => text?.includes('docs/MODEL_CARD.md')).length).toBeGreaterThanOrEqual(3)
    expect(screen.getByText(/the labelled history is itself/)).toBeInTheDocument()
  })

  it('is reachable at /hospital/how', () => {
    renderApp('/hospital/how')
    expect(screen.getByRole('img', { name: /Data flow of OPD Pulse/ })).toBeInTheDocument()
    expect(screen.queryByText('This tab is built in the next phase')).not.toBeInTheDocument()
  })
})
