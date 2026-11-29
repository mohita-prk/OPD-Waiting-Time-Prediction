import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import OutputsPanel from '../pages/hospital/OutputsPanel'
import { OUTPUT_SECTIONS } from '../pages/hospital/types'
import { NOTE, PANEL, callsTo, stubLabFetch } from './labFixtures'

const section = (container: HTMLElement, id: string) => container.querySelector(`section#${id}`) as HTMLElement

describe('OutputsPanel', () => {
  it('renders every section once, with the exact ids the header chips point to', () => {
    const { container } = render(<OutputsPanel panel={PANEL} />)
    for (const { id, label } of OUTPUT_SECTIONS) {
      expect(container.querySelectorAll(`#${id}`)).toHaveLength(1)
      expect(within(section(container, id)).getByRole('heading', { level: 2, name: label })).toBeInTheDocument()
    }
    expect(container.querySelectorAll('section.hx-section')).toHaveLength(9)
  })

  it('renders only the empty anchors when there is no panel yet', () => {
    const { container } = render(<OutputsPanel panel={null} />)
    for (const { id } of OUTPUT_SECTIONS) expect(section(container, id)).not.toBeNull()
    expect(screen.queryByRole('button', { name: /Download CSV/ })).not.toBeInTheDocument()
    expect(screen.queryByRole('table')).not.toBeInTheDocument()
  })

  it('shows the regression tiles', () => {
    const { container } = render(<OutputsPanel panel={PANEL} />)
    const regression = within(section(container, 'regression'))
    expect(regression.getByText('Average error (MAE)').nextSibling).toHaveTextContent('8.0 min')
    expect(regression.getByText('Bias').nextSibling).toHaveTextContent('+4.3 min')
    expect(regression.getByText('Within 5 min').nextSibling).toHaveTextContent('50.0%')
    expect(regression.getByText('R²').nextSibling).toHaveTextContent('0.884')
    expect(regression.getByText('80% range covered').nextSibling).toHaveTextContent('66.7%')
  })

  it('shows the confusion matrix as a labelled table, the per-class table and the busy / quick reports', () => {
    const { container } = render(<OutputsPanel panel={PANEL} />)
    const classification = within(section(container, 'classification'))
    const matrix = classification.getByRole('table', { name: /Confusion matrix: rows are the actual class, columns the predicted class/ })
    const rows = within(matrix).getAllByRole('row').map((row) => Array.from(row.querySelectorAll('th,td')).map((cell) => cell.textContent))
    expect(rows).toEqual([
      ['Actual \\ Predicted', 'Low', 'Moderate', 'High'],
      ['Low', '2', '0', '0'],
      ['Moderate', '1', '1', '1'],
      ['High', '0', '0', '1'],
    ])
    expect(classification.getByRole('table', { name: 'Per class' })).toBeInTheDocument()
    expect(classification.getByRole('table', { name: /Busy report \(actual wait of 90 min or more\)/ })).toBeInTheDocument()
    expect(classification.getByRole('table', { name: /Quick report \(actual wait of 15 min or less\)/ })).toBeInTheDocument()
  })

  it('shows the sure / unsure / wrong tables and keeps the "NOT a confidence score" note visible', () => {
    const { container } = render(<OutputsPanel panel={PANEL} />)
    const block = within(section(container, 'sure-unsure-wrong'))
    expect(block.getByText(NOTE)).toBeVisible()
    expect(block.getByText(/NOT a confidence score/)).toBeInTheDocument()
    for (const name of ['Overall', 'By history of the wing', 'By actual wait level', 'By strength of evidence']) {
      expect(block.getByRole('table', { name })).toBeInTheDocument()
    }
    expect(within(block.getByRole('table', { name: 'Overall' })).getByText('3 (50.0%)')).toBeInTheDocument()
  })

  it('shows the worst misses, the latency tile and the run ids', () => {
    const { container } = render(<OutputsPanel panel={PANEL} />)
    expect(within(section(container, 'worst-misses')).getByRole('row', { name: /R5.*New Wing.*\+20\.0/ })).toBeInTheDocument()
    const latency = within(section(container, 'latency'))
    expect(latency.getByText('Median (p50)').nextSibling).toHaveTextContent('58.4 ms')
    expect(latency.getByText('Slowest 5% (p95)').nextSibling).toHaveTextContent('155.9 ms')
    expect(latency.getByText('Rows per second').nextSibling).toHaveTextContent('13.6')
    expect(latency.getByText('Rows timed (n)').nextSibling).toHaveTextContent('200')
    expect(latency.getByText(/accuracy comes only from the stored backtest/)).toBeInTheDocument()
    const run = within(section(container, 'run-ids'))
    expect(run.getByText('abc123def456')).toBeInTheDocument()
    expect(run.getByText('v-test')).toBeInTheDocument()
    expect(run.getByText('0123456789abcdef')).toBeInTheDocument()
    expect(run.getByRole('table', { name: 'Settings of this run' })).toHaveTextContent('rows')
  })

  it('says "Shown in the Monitoring tab" for drift and champion when they are null', () => {
    const { container } = render(<OutputsPanel panel={PANEL} />)
    expect(within(section(container, 'drift')).getByText(/Shown in the Monitoring tab/)).toBeInTheDocument()
    expect(within(section(container, 'champion')).getByText(/Shown in the Monitoring tab/)).toBeInTheDocument()
  })

  it('toggles each chart between the chart and a table', async () => {
    const { container } = render(<OutputsPanel panel={PANEL} />)
    const charts = within(section(container, 'charts'))
    const buttons = charts.getAllByRole('button', { name: 'Show as table' })
    expect(buttons).toHaveLength(2)
    expect(charts.getAllByRole('img').map((img) => img.getAttribute('aria-label'))).toEqual([
      expect.stringMatching(/Line chart/), expect.stringMatching(/Scatter chart/),
    ])
    expect(charts.queryByRole('table', { name: 'Daily average actual and predicted wait' })).not.toBeInTheDocument()

    await userEvent.click(buttons[0])
    const daily = charts.getByRole('table', { name: 'Daily average actual and predicted wait' })
    expect(within(daily).getByText('2026-01-11')).toBeInTheDocument()
    expect(charts.getByRole('button', { name: 'Show as chart', pressed: true })).toBeInTheDocument()
    expect(charts.queryByRole('table', { name: 'Points of the scatter chart' })).not.toBeInTheDocument()

    await userEvent.click(charts.getAllByRole('button', { name: 'Show as table' })[0])    // the scatter chart's own toggle
    expect(charts.getByRole('table', { name: 'Points of the scatter chart' })).toBeInTheDocument()

    await userEvent.click(charts.getAllByRole('button', { name: 'Show as chart' })[0])
    expect(charts.queryByRole('table', { name: 'Daily average actual and predicted wait' })).not.toBeInTheDocument()
  })

  it('Download CSV posts the run settings to /lab/csv with the staff key and saves the blob', async () => {
    const fetchMock = stubLabFetch()
    const create = vi.fn(() => 'blob:fake')
    const revoke = vi.fn()
    vi.stubGlobal('URL', Object.assign(URL, { createObjectURL: create, revokeObjectURL: revoke }))
    const clicked = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {})
    render(<OutputsPanel panel={PANEL} csvBody={{ tab: 'random', rows: 200, seed: 7 }} staffKey="staff-secret" />)

    await userEvent.click(screen.getByRole('button', { name: 'Download CSV' }))

    expect(await screen.findByText('CSV downloaded')).toBeInTheDocument()
    const [call] = callsTo(fetchMock, '/lab/csv')
    expect(call[1]?.method).toBe('POST')
    expect(JSON.parse(String(call[1]?.body))).toEqual({ tab: 'random', rows: 200, seed: 7 })
    expect(new Headers(call[1]?.headers).get('X-API-Key')).toBe('staff-secret')
    expect(create).toHaveBeenCalledTimes(1)
    expect(clicked).toHaveBeenCalledTimes(1)
    expect(revoke).toHaveBeenCalledWith('blob:fake')
  })

  it('shows a readable message when the CSV download fails', async () => {
    stubLabFetch({ status: 401 })
    render(<OutputsPanel panel={PANEL} csvBody={{ tab: 'real' }} staffKey="wrong" />)
    await userEvent.click(screen.getByRole('button', { name: 'Download CSV' }))
    expect(await screen.findByText('The staff key is missing or was not accepted by the server.')).toBeInTheDocument()
  })
})
