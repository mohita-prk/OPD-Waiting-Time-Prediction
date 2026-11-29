import { screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import { OUTPUT_SECTIONS } from '../pages/hospital/types'
import { CONFIG, CONFIG_V4, RANDOM_RESULT, REAL_RESULT, callsTo, stubLabFetch } from './labFixtures'
import { renderApp } from './helpers'

const SYNTHETIC = 'synthetic: describes the model under these settings, not real life'
const CONTROL_NAMES = ['rows', 'avg_queue', 'noise_sd', 'surge_share', 'doctors_mean', 'wings', 'avg_consult', 'seed']

describe('Real tab', () => {
  it('asks for the staff key and calls nothing when there is none', async () => {
    const fetchMock = stubLabFetch()
    const { container } = renderApp('/hospital/real')
    expect(screen.getByText(/Enter the staff key above/)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Load results/ })).not.toBeInTheDocument()
    expect(callsTo(fetchMock, '/lab/config')).toHaveLength(0)
    expect(callsTo(fetchMock, '/lab/real')).toHaveLength(0)
    for (const { id } of OUTPUT_SECTIONS) expect(container.querySelectorAll(`section#${id}`)).toHaveLength(1)   // anchors stay
  })

  it('loads the config and then the real panel with the key, and shows the label banner and the panel', async () => {
    const fetchMock = stubLabFetch()
    renderApp('/hospital/real')
    await userEvent.type(screen.getByLabelText('Staff key'), 'staff-secret')
    expect(callsTo(fetchMock, '/lab/real')).toHaveLength(0)                  // typing alone does not fire requests
    await userEvent.click(screen.getByRole('button', { name: 'Load results' }))

    expect(await screen.findByTestId('label-banner')).toHaveTextContent(REAL_RESULT.label)
    const calls = (fetchMock.mock.calls as unknown as [string, RequestInit][]).map(([url]) => url).filter((url) => url.includes('/lab/'))
    expect(calls.map((url) => url.replace(/^.*\/lab/, '/lab'))).toEqual(['/lab/config', '/lab/real'])
    for (const [, init] of callsTo(fetchMock, '/lab/real')) expect(new Headers(init?.headers).get('X-API-Key')).toBe('staff-secret')
    expect(screen.getByText('Average error (MAE)').nextSibling).toHaveTextContent('8.0 min')
    expect(screen.getByRole('button', { name: 'Reload results' })).toBeInTheDocument()
    expect(screen.queryByText(/Enter the staff key above/)).not.toBeInTheDocument()
  })

  it('shows a readable error when the key is not accepted', async () => {
    stubLabFetch({ status: 401 })
    renderApp('/hospital/real')
    await userEvent.type(screen.getByLabelText('Staff key'), 'nope')
    await userEvent.click(screen.getByRole('button', { name: 'Load results' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('The staff key is missing or was not accepted by the server.')
  })

  it('says "Reference data not bundled" when the config reports the backtest as unavailable', async () => {
    const config = { ...CONFIG, data: { ...CONFIG.data, real_backtest: { available: false, reason: 'The stored backtest predictions are not bundled.' } } }
    const fetchMock = stubLabFetch({ config })
    renderApp('/hospital/real')
    await userEvent.type(screen.getByLabelText('Staff key'), 'k')
    await userEvent.click(screen.getByRole('button', { name: 'Load results' }))
    expect(await screen.findByRole('alert')).toHaveTextContent(/Reference data not bundled.*not bundled/)
    expect(callsTo(fetchMock, '/lab/real')).toHaveLength(0)
  })
})

describe('Random tab', () => {
  async function openWithKey(config = CONFIG) {
    const fetchMock = stubLabFetch({ config })
    renderApp('/hospital/random')
    expect(screen.getByText(/Enter the staff key above to load the settings/)).toBeInTheDocument()
    await userEvent.type(screen.getByLabelText('Staff key'), 'staff-secret')
    expect(await screen.findByLabelText('Number of patients', { selector: 'input[type="number"]' }, { timeout: 3000 })).toBeInTheDocument()
    return fetchMock
  }

  it('builds the 8 controls (slider, number input, help text) from /lab/config and keeps Advanced collapsed', async () => {
    await openWithKey()
    for (const spec of CONFIG.controls) {
      expect(screen.getByLabelText(spec.label, { selector: 'input[type="number"]' })).toHaveValue(spec.default)
      expect(screen.getByLabelText(`${spec.label} slider`)).toHaveAttribute('type', 'range')
      expect(screen.getByText(spec.help)).toBeInTheDocument()
    }
    expect(document.querySelectorAll('.hx-control')).toHaveLength(8)
    const advanced = document.querySelector('details.hx-advanced') as HTMLDetailsElement
    expect(advanced.open).toBe(false)
    expect(within(advanced).getByText(/Department mix/)).toBeInTheDocument()
    expect(within(advanced).getByText('5 to 400')).toBeInTheDocument()
  })

  it('sends the 8 controls, then shows the synthetic banner, the warnings and the panel', async () => {
    const fetchMock = await openWithKey()
    const rows = screen.getByLabelText('Number of patients', { selector: 'input[type="number"]' })
    await userEvent.clear(rows)
    await userEvent.type(rows, '120')
    await userEvent.click(screen.getByRole('button', { name: 'Run on random data' }))

    expect(await screen.findByTestId('label-banner')).toHaveTextContent(SYNTHETIC)
    const [call] = callsTo(fetchMock, '/lab/random')
    expect(call[1]?.method).toBe('POST')
    expect(new Headers(call[1]?.headers).get('X-API-Key')).toBe('staff-secret')
    const body = JSON.parse(String(call[1]?.body))
    expect(Object.keys(body)).toEqual(CONTROL_NAMES)
    expect(body).toEqual({ rows: 120, avg_queue: 40, noise_sd: 5.3, surge_share: 0.1, doctors_mean: 5, wings: 3, avg_consult: 12, seed: 20261129 })

    const warnings = screen.getByRole('alert')
    expect(warnings).toHaveTextContent('Warnings about these settings')
    expect(within(warnings).getAllByRole('listitem').map((item) => item.textContent)).toEqual(RANDOM_RESULT.warnings)
    for (const { id } of OUTPUT_SECTIONS) expect(document.querySelectorAll(`section#${id}`)).toHaveLength(1)
    expect(screen.getByText('abc123def456')).toBeInTheDocument()
  })

  it('shows a rough duration for the chosen rows (one pass) from the server timing, and the long-run sentence above 120 s', async () => {
    await openWithKey()
    expect(screen.getByTestId('run-estimate')).toHaveTextContent('Scoring 200 generated visits takes roughly 18 seconds.') // 200 x 0.09 s
    const rows = screen.getByLabelText('Number of patients', { selector: 'input[type="number"]' })
    await userEvent.clear(rows)
    await userEvent.type(rows, '1500')
    expect(screen.getByTestId('run-estimate')).toHaveTextContent('Scoring 1500 generated visits takes roughly 135 seconds.')
    expect(screen.getByTestId('run-estimate')).toHaveTextContent('This can take several minutes on a slow machine; keep this tab open.')
    await userEvent.clear(rows)
    await userEvent.type(rows, '9999') // out of range: no estimate
    expect(screen.queryByTestId('run-estimate')).not.toBeInTheDocument()
  })

  it('doubles the estimate on the V4 profile and keeps it in the progress text while running', async () => {
    const fetchMock = await openWithKey(CONFIG_V4)
    expect(screen.getByTestId('run-estimate')).toHaveTextContent('takes roughly 40 seconds.') // 200 x 0.2 s
    expect(screen.getByTestId('run-estimate')).not.toHaveTextContent(/several minutes/)
    fetchMock.mockImplementation(() => new Promise<Response>(() => {})) // the run never answers
    await userEvent.click(screen.getByRole('button', { name: 'Run on random data' }))
    expect(screen.getByRole('status')).toHaveTextContent('Scoring 200 generated visits takes roughly 40 seconds.')
    expect(screen.queryByTestId('run-estimate')).not.toBeInTheDocument()
  })

  it('the same seed sends the same request twice (and so gets the same run ID)', async () => {
    const fetchMock = await openWithKey()
    await userEvent.click(screen.getByRole('button', { name: 'Run on random data' }))
    await screen.findByTestId('label-banner')
    await userEvent.click(screen.getByRole('button', { name: 'Run on random data' }))
    await screen.findByText('abc123def456')
    const [first, second] = callsTo(fetchMock, '/lab/random')
    expect(second[1]?.body).toBe(first[1]?.body)
  })

  it('refuses a value outside the bounds before sending anything', async () => {
    const fetchMock = await openWithKey()
    const queue = screen.getByLabelText('Average patients ahead', { selector: 'input[type="number"]' })
    await userEvent.clear(queue)
    await userEvent.type(queue, '500')
    expect(screen.getByText('Between 5 and 120')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Run on random data' })).toBeDisabled()
    expect(callsTo(fetchMock, '/lab/random')).toHaveLength(0)
  })
})
