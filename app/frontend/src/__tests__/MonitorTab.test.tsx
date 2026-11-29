import { screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import { renderApp } from './helpers'
import { MONITOR_CONFIG, MONITOR_RESULT, PROMOTE_RESULT, stubMonitorFetch } from './monitorFixtures'
import { callsTo } from './labFixtures'

async function openWithKey(options: Parameters<typeof stubMonitorFetch>[0] = {}) {
  const fetchMock = stubMonitorFetch(options)
  renderApp('/hospital/monitor')
  expect(screen.getByText(/Enter the staff key above to load the monitoring settings/)).toBeInTheDocument()
  await userEvent.type(screen.getByLabelText('Staff key'), 'staff-secret')
  expect(await screen.findByRole('radio', { name: /Real backtest/ }, { timeout: 3000 })).toBeChecked()
  return fetchMock
}

const run = () => userEvent.click(screen.getByRole('button', { name: 'Run monitoring' }))
const section = (id: string) => document.querySelector(`section#${id}`) as HTMLElement

describe('Monitoring tab: inputs', () => {
  it('offers the three sources and sends only the seed for the real backtest', async () => {
    const fetchMock = await openWithKey()
    expect(screen.getAllByRole('radio').map((radio) => radio.getAttribute('value'))).toEqual(['real', 'random', 'simulate'])
    expect(screen.queryByLabelText('Number of patients')).not.toBeInTheDocument()
    await run()
    await screen.findByTestId('verdict')
    const [call] = callsTo(fetchMock, '/lab/monitor')
    expect(call[1]?.method).toBe('POST')
    expect(new Headers(call[1]?.headers).get('X-API-Key')).toBe('staff-secret')
    expect(JSON.parse(String(call[1]?.body))).toEqual({ source: 'real', seed: 20261129 })
  })

  it('shows a progress state while a scored run is under way', async () => {
    let release: (value: Response) => void = () => {}
    const fetchMock = stubMonitorFetch()
    const base = fetchMock.getMockImplementation()!
    fetchMock.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) =>
      String(input).endsWith('/lab/monitor') ? new Promise<Response>((resolve) => { release = resolve }) : base(input, init))
    renderApp('/hospital/monitor')
    await userEvent.type(screen.getByLabelText('Staff key'), 'k')
    await userEvent.click(await screen.findByRole('radio', { name: /Random/ }, { timeout: 3000 }))
    await run()
    expect(await screen.findByText(/Scoring 200 visits with the champion and the challenger/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Running…' })).toBeDisabled()
    release(new Response(JSON.stringify(MONITOR_RESULT), { status: 200 }))
    expect(await screen.findByTestId('verdict')).toBeInTheDocument()
  })

  it('says how long a run takes: a few seconds for Real, 2 passes (champion and challenger) for Random and Simulated', async () => {
    await openWithKey()
    expect(screen.getByTestId('run-estimate')).toHaveTextContent('This reads the stored backtest and takes a few seconds.')
    await userEvent.click(screen.getByRole('radio', { name: /Random/ }))
    expect(screen.getByTestId('run-estimate')).toHaveTextContent('Scoring 200 visits with the champion and the challenger takes roughly 36 seconds.') // 200 x 2 x 0.09 s
    await userEvent.click(screen.getByRole('radio', { name: /Simulated/ }))
    expect(screen.getByTestId('run-estimate')).toHaveTextContent('Scoring 280 visits with the champion and the challenger takes roughly 50 seconds.') // 40 x 7 x 2 x 0.09 s = 50.4
    expect(screen.getByTestId('run-estimate')).not.toHaveTextContent(/several minutes/)
  })

  it('adds the several-minutes sentence above 120 s (timing 0.25 s, 300 rows x 2 passes = 150 s) and uses the timing while running', async () => {
    let release: (value: Response) => void = () => {}
    const config = { ...MONITOR_CONFIG, timing: { seconds_per_predict: 0.25, profile: 'v4' as const } }
    const fetchMock = stubMonitorFetch({ config })
    const base = fetchMock.getMockImplementation()!
    fetchMock.mockImplementation(async (input: RequestInfo | URL, init?: RequestInit) =>
      String(input).endsWith('/lab/monitor') ? new Promise<Response>((resolve) => { release = resolve }) : base(input, init))
    renderApp('/hospital/monitor')
    await userEvent.type(screen.getByLabelText('Staff key'), 'k')
    await userEvent.click(await screen.findByRole('radio', { name: /Random/ }, { timeout: 3000 }))
    const rows = screen.getByLabelText('Number of patients')
    await userEvent.clear(rows)
    await userEvent.type(rows, '300')
    expect(screen.getByTestId('run-estimate')).toHaveTextContent('roughly 150 seconds.')
    expect(screen.getByTestId('run-estimate')).toHaveTextContent('This can take several minutes on a slow machine; keep this tab open.')
    await run()
    expect(await screen.findByRole('status')).toHaveTextContent(/Scoring 300 visits .*roughly 150 seconds\). This can take several minutes/)
    release(new Response(JSON.stringify(MONITOR_RESULT), { status: 200 }))
    expect(await screen.findByTestId('verdict')).toBeInTheDocument()
  })

  it('random: sends the chosen controls and refuses more than 300 rows before sending anything', async () => {
    const fetchMock = await openWithKey()
    await userEvent.click(screen.getByRole('radio', { name: /Random/ }))
    const rows = screen.getByLabelText('Number of patients')
    await userEvent.clear(rows)
    await userEvent.type(rows, '301')
    expect(screen.getByText('Between 50 and 300')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Run monitoring' })).toBeDisabled()
    expect(callsTo(fetchMock, '/lab/monitor')).toHaveLength(0)
    await userEvent.clear(rows)
    await userEvent.type(rows, '120')
    await run()
    await screen.findByTestId('verdict')
    expect(JSON.parse(String(callsTo(fetchMock, '/lab/monitor')[0][1]?.body))).toEqual({
      source: 'random', random: { rows: 120, avg_queue: 40, noise_sd: 5.3 }, seed: 20261129,
    })
  })

  it('simulate: the preset and the days are sent, and patients x days above 300 is refused', async () => {
    const fetchMock = await openWithKey()
    await userEvent.click(screen.getByRole('radio', { name: /Simulated/ }))
    await userEvent.selectOptions(screen.getByLabelText('Preset'), 'surge')
    const patients = screen.getByLabelText('Patients per day')
    await userEvent.clear(patients)
    await userEvent.type(patients, '100')
    expect(screen.getByText(/Patients per day x forecast days = 700; at most 300/)).toBeInTheDocument() // 100 x default 7 days
    expect(screen.getByRole('button', { name: 'Run monitoring' })).toBeDisabled()
    const days = screen.getByLabelText('Forecast days')
    await userEvent.clear(days)
    await userEvent.type(days, '3')
    await run()
    await screen.findByTestId('verdict')
    expect(JSON.parse(String(callsTo(fetchMock, '/lab/monitor')[0][1]?.body))).toEqual({
      source: 'simulate', simulate: { preset: 'surge', patients_per_day: 100, horizon_days: 3 }, seed: 20261129,
    })
  })

  it('shows a readable error when the key is not accepted', async () => {
    stubMonitorFetch({ status: 401 })
    renderApp('/hospital/monitor')
    await userEvent.type(screen.getByLabelText('Staff key'), 'nope')
    expect(await screen.findByRole('alert', {}, { timeout: 3000 })).toHaveTextContent('The staff key is missing or was not accepted by the server.')
  })
})

describe('Monitoring tab: results', () => {
  async function runOnce(result = MONITOR_RESULT) {
    const fetchMock = await openWithKey({ result })
    await run()
    await screen.findByTestId('verdict')
    return fetchMock
  }

  it('shows the verdict banner with the words, the reasons and what to watch', async () => {
    await runOnce()
    const verdict = within(screen.getByTestId('verdict'))
    expect(verdict.getByRole('heading', { level: 2, name: 'KEEP the champion' })).toBeInTheDocument()
    expect(verdict.getByText(/11\.5% higher/)).toBeInTheDocument()
    expect(verdict.getByRole('heading', { name: 'What to watch' })).toBeInTheDocument()
    expect(verdict.getByText(/Worst segment: Department: Orthopaedics/)).toBeInTheDocument()
    expect(screen.getByTestId('verdict')).toHaveClass('hx-verdict-keep')
    expect(screen.getByTestId('label-banner')).toHaveTextContent('synthetic: describes the model under these settings, not real life')
  })

  it('a promote verdict says PROMOTE in words, not by colour alone', async () => {
    await runOnce(PROMOTE_RESULT)
    expect(within(screen.getByTestId('verdict')).getByRole('heading', { name: 'PROMOTE the challenger' })).toBeInTheDocument()
    expect(screen.getByTestId('verdict')).toHaveClass('hx-verdict-promote')
    expect(screen.getByTestId('champion-decision')).toHaveTextContent('Decision: PROMOTE the challenger')
  })

  it('shows the PSI table with a band chip per feature and the thresholds', async () => {
    await runOnce()
    const drift = within(section('drift'))
    expect(drift.getByText(/stable below 0\.10; warn from 0\.10 to below 0\.25; alert at 0\.25 or more/)).toBeInTheDocument()
    const table = drift.getByRole('table', { name: /PSI per feature/ })
    const rows = Object.fromEntries(within(table).getAllByRole('row').slice(1).map((row) => [row.querySelector('th')!.textContent, row.textContent]))
    expect(rows.patients_ahead).toMatch(/0\.169.*warn/)
    expect(rows.doctors_on_duty).toMatch(/0\.275.*alert/)
    expect(rows.arrival_hour).toMatch(/0\.010.*stable/)
    expect(rows.wing).toMatch(/chi-squared test, no PSI/)
    expect(drift.getByRole('heading', { level: 3, name: 'Target drift (the waits)' })).toBeInTheDocument()
    expect(drift.getByText('PSI of the wait').nextSibling).toHaveTextContent('0.204')
  })

  it('always shows the worst segment and highlights its row; flagged segments are marked', async () => {
    await runOnce()
    const drift = within(section('drift'))
    expect(drift.getByTestId('worst-segment')).toHaveTextContent('Worst segment: Department: Orthopaedics: MAE 9.50 min over 40 rows. It is flagged.')
    const highlighted = document.querySelectorAll('tr[data-worst="true"]')
    expect(highlighted).toHaveLength(1)
    expect(highlighted[0]).toHaveTextContent('Department: Orthopaedics')
    expect(highlighted[0]).toHaveTextContent('Worst segment')
    expect(highlighted[0]).toHaveTextContent('Flagged')
    const table = drift.getByRole('table', { name: /Error by segment/ })
    expect(within(table).getByRole('row', { name: /Department: General/ })).not.toHaveTextContent('Flagged')
    expect(within(table).getByRole('row', { name: /New wing/ })).toHaveTextContent('too few rows (under 20)')
  })

  it('shows the champion decision, the rule, the reasons and the retrain decision', async () => {
    await runOnce()
    const champion = within(section('champion'))
    expect(champion.getByTestId('champion-decision')).toHaveTextContent('Decision: KEEP the champion')
    expect(champion.getByText(/The challenger replaces the champion only if ALL of these hold/)).toBeInTheDocument()
    expect(champion.getByText('MAE 6.50 vs champion 5.80 (needs <= 5.51): FAIL')).toBeInTheDocument()
    expect(champion.getByTestId('retrain-decision')).toHaveTextContent('Retrain recommended: drift: 1 feature(s) flagged by the drift tests (doctors_on_duty)')
    expect(champion.getByRole('table', { name: 'Champion and challenger on the same rows' })).toBeInTheDocument()
  })

  it('shows performance with its interval, the operational card and the run IDs', async () => {
    await runOnce()
    expect(screen.getByText('95% interval of the MAE').nextSibling).toHaveTextContent('5.37 to 6.43 min')
    const ops = within(screen.getByRole('heading', { name: 'Operational' }).closest('section')!)
    expect(ops.getByText('Latency median (p50)').nextSibling).toHaveTextContent('60.0 ms')
    expect(ops.getByText('Error rate').nextSibling).toHaveTextContent('0.0%')
    expect(ops.getByText('Health').nextSibling).toHaveTextContent('ready (ready)')
    expect(within(section('latency')).getByText('Challenger median (p50)').nextSibling).toHaveTextContent('20.0 ms')
    expect(within(section('run-ids')).getByText('mon123abc456')).toBeInTheDocument()
  })

  it('Download monitoring report (JSON) posts the same request to /lab/monitor/report and saves the file', async () => {
    const fetchMock = await runOnce()
    const create = vi.fn(() => 'blob:fake')
    const revoke = vi.fn()
    vi.stubGlobal('URL', Object.assign(URL, { createObjectURL: create, revokeObjectURL: revoke }))
    const clicked = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {})
    await userEvent.click(screen.getByRole('button', { name: 'Download monitoring report (JSON)' }))
    expect(await screen.findByText('Report downloaded')).toBeInTheDocument()
    const [call] = callsTo(fetchMock, '/lab/monitor/report')
    expect(call[1]?.method).toBe('POST')
    expect(new Headers(call[1]?.headers).get('X-API-Key')).toBe('staff-secret')
    expect(call[1]?.body).toBe(callsTo(fetchMock, '/lab/monitor')[0][1]?.body)
    expect(create).toHaveBeenCalledTimes(1)
    expect(clicked).toHaveBeenCalledTimes(1)
    expect(revoke).toHaveBeenCalledWith('blob:fake')
  })
})
