import { screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import { CONFIG_V4, FLAT_NOTE, callsTo, simResult, stubLabFetch } from './labFixtures'
import { renderApp } from './helpers'

const SYNTHETIC = 'synthetic: describes the model under these settings, not real life'
const number = (label: string) => screen.getByLabelText(label, { selector: 'input[type="number"]' })

async function openWithKey(options: Parameters<typeof stubLabFetch>[0] = {}) {
  const fetchMock = stubLabFetch(options)
  renderApp('/hospital/simulate')
  expect(screen.getByText(/Enter the staff key above to load the settings/)).toBeInTheDocument()
  await userEvent.type(screen.getByLabelText('Staff key'), 'staff-secret')
  expect(await screen.findByLabelText('Doctors on duty', { selector: 'input[type="number"]' }, { timeout: 3000 })).toBeInTheDocument()
  return fetchMock
}

const run = () => userEvent.click(screen.getByRole('button', { name: 'Run simulation' }))
const lastBody = (fetchMock: ReturnType<typeof stubLabFetch>) => {
  const calls = callsTo(fetchMock, '/lab/simulate')
  return JSON.parse(String(calls[calls.length - 1][1]?.body)) as Record<string, unknown>
}

describe('Simulate tab', () => {
  it('builds the form from /lab/config: 4 presets, the controls with their range, day chips and the two toggles', async () => {
    await openWithKey()
    const presets = within(screen.getByRole('group', { name: 'Preset' })).getAllByRole('button')
    expect(presets.map((button) => button.textContent)).toEqual(['Calm', 'Busy', 'Surge', 'New wing opens'])
    expect(presets[0]).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByText('Range 1 to 10. Doctors each day.')).toBeInTheDocument()
    expect(number('Patients per day')).toHaveValue(40)
    expect(screen.getAllByRole('button', { name: /^Day \d+$/ }).map((chip) => chip.textContent)).toEqual(
      ['Day 1', 'Day 2', 'Day 3', 'Day 4', 'Day 5', 'Day 6', 'Day 7'])
    expect(screen.getByLabelText('Rolling (feed actual outcomes back as days pass)')).not.toBeChecked()
    expect(screen.getByLabelText('Reveal the truth')).not.toBeChecked()
  })

  it('sends the body with the preset, the selected days and both toggles, then shows the synthetic label', async () => {
    const fetchMock = await openWithKey()
    await userEvent.click(screen.getByRole('button', { name: 'Surge' }))
    await userEvent.click(screen.getByLabelText('Rolling (feed actual outcomes back as days pass)'))
    await run()

    expect(await screen.findByTestId('label-banner')).toHaveTextContent(SYNTHETIC)
    const [call] = callsTo(fetchMock, '/lab/simulate')
    expect(call[1]?.method).toBe('POST')
    expect(new Headers(call[1]?.headers).get('X-API-Key')).toBe('staff-secret')
    expect(lastBody(fetchMock)).toEqual({
      doctors: 5, wings: 3, patients_per_day: 40, avg_consult: 12, history_days: 30, horizon_days: 7, seed: 20261129,
      preset: 'surge', days: [1, 2, 3, 4, 5, 6, 7], rolling: true, reveal: false,
    })
  })

  it('shows a progress state while the run is in flight', async () => {
    let release: () => void = () => {}
    const gate = new Promise<void>((resolve) => {
      release = resolve
    })
    await openWithKey({
      simulate: async (body) => {
        await gate
        return simResult(body)
      },
    })
    await run()
    expect(screen.getByRole('button', { name: 'Running…' })).toBeDisabled()
    expect(screen.getByRole('status')).toHaveTextContent(/Scoring about 280 visits/)
    expect(screen.getByRole('status')).toHaveTextContent(/roughly 36 seconds/) // (280 + 2 x min(280, action_sample 60)) x 0.09 s
    release()
    expect(await screen.findByTestId('label-banner')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Run simulation' })).toBeEnabled()
  })

  it('uses the server timing: the default run takes roughly 80 seconds on the V4 profile, with no long-run warning', async () => {
    let release: () => void = () => {}
    const gate = new Promise<void>((resolve) => {
      release = resolve
    })
    await openWithKey({
      config: CONFIG_V4,
      simulate: async (body) => {
        await gate
        return simResult(body)
      },
    })
    await run()
    const status = screen.getByRole('status')
    expect(status).toHaveTextContent(/Scoring about 280 visits/)
    expect(status).toHaveTextContent(/roughly 80 seconds/) // (280 + 2 x min(280, 60)) x 0.2 s = 400 x 0.2
    expect(status).not.toHaveTextContent(/several minutes/)
    release()
    expect(await screen.findByTestId('label-banner')).toBeInTheDocument()
  })

  it('adds the several-minutes sentence when the estimate is above 120 seconds', async () => {
    let release: () => void = () => {}
    const gate = new Promise<void>((resolve) => {
      release = resolve
    })
    await openWithKey({
      config: CONFIG_V4,
      simulate: async (body) => {
        await gate
        return simResult(body)
      },
    })
    await userEvent.clear(number('Patients per day'))
    await userEvent.type(number('Patients per day'), '100') // 100 x 6 forecast days = 600 visits, the cap
    await userEvent.clear(number('Forecast days'))
    await userEvent.type(number('Forecast days'), '6')
    await run()
    const status = screen.getByRole('status')
    expect(status).toHaveTextContent(/Scoring about 600 visits/)
    expect(status).toHaveTextContent(/roughly 144 seconds/) // (600 + 2 x 60) x 0.2 s
    expect(status).toHaveTextContent('This can take several minutes on a slow machine; keep this tab open.')
    release()
    expect(await screen.findByTestId('label-banner')).toBeInTheDocument()
  })

  it('hides the truth until Reveal is on: no actual line, legend entry, column or panel', async () => {
    const fetchMock = await openWithKey()
    await run()
    await screen.findByTestId('label-banner')
    expect(lastBody(fetchMock).reveal).toBe(false)
    expect(screen.getByText('Turn on Reveal the truth to compare with the simulated outcome.')).toBeInTheDocument()
    const legend = screen.getByRole('list', { name: 'Chart legend' })
    expect(within(legend).getAllByRole('listitem').map((item) => item.textContent)).toEqual(['Predicted mean', 'Range: mean p10 to p90'])
    expect(screen.queryByText(/Actual mean/)).not.toBeInTheDocument()
    expect(screen.queryByRole('img', { name: /simulated actual mean/ })).not.toBeInTheDocument()
    expect(document.body.innerHTML).not.toContain('63.7')                              // the simulated truth is not in the DOM at all
    expect(screen.queryByText('Average error (MAE)')).not.toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Show as table' }))
    expect(screen.queryByRole('columnheader', { name: 'Actual mean (min)' })).not.toBeInTheDocument()
  })

  it('with Reveal on, sends reveal true and shows the actual line, its legend entry, the table column and the panel', async () => {
    const fetchMock = await openWithKey()
    await userEvent.click(screen.getByLabelText('Reveal the truth'))
    await run()
    await screen.findByTestId('label-banner')
    expect(lastBody(fetchMock).reveal).toBe(true)
    expect(within(screen.getByRole('list', { name: 'Chart legend' })).getByText('Actual mean (simulated truth)')).toBeInTheDocument()
    expect(screen.getByRole('img', { name: /simulated actual mean/ })).toBeInTheDocument()
    await userEvent.click(screen.getAllByRole('button', { name: 'Show as table' })[0])
    expect(screen.getByRole('columnheader', { name: 'Actual mean (min)' })).toBeInTheDocument()
    expect(screen.getByText('Average error (MAE)')).toBeInTheDocument()               // the shared OutputsPanel
    expect(screen.queryByText('Turn on Reveal the truth to compare with the simulated outcome.')).not.toBeInTheDocument()
  })

  it('charts exactly the selected days: deselecting a day sends it out and removes it from the chart and the table', async () => {
    const fetchMock = await openWithKey()
    await userEvent.clear(number('Forecast days'))
    await userEvent.type(number('Forecast days'), '3')
    expect(screen.getAllByRole('button', { name: /^Day \d+$/ })).toHaveLength(3)
    await userEvent.click(screen.getByRole('button', { name: 'Day 2' }))
    expect(screen.getByRole('button', { name: 'Day 2' })).toHaveAttribute('aria-pressed', 'false')
    await run()
    await screen.findByTestId('label-banner')
    expect(lastBody(fetchMock).days).toEqual([1, 3])
    expect(screen.getByRole('img', { name: /for Day 1, Day 3$/ })).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Show as table' }))
    const table = screen.getByRole('table', { name: 'Selected forecast days' })
    expect(within(table).getAllByRole('row').slice(1).map((row) => within(row).getAllByRole('rowheader')[0].textContent)).toEqual(['Day 1', 'Day 3'])
  })

  it('keeps at least one day selected', async () => {
    await openWithKey()
    await userEvent.clear(number('Forecast days'))
    await userEvent.type(number('Forecast days'), '2')
    await userEvent.click(screen.getByRole('button', { name: 'Day 1' }))
    await userEvent.click(screen.getByRole('button', { name: 'Day 2' }))               // the last selected day cannot be switched off
    expect(screen.getByRole('button', { name: 'Day 2' })).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByRole('button', { name: 'Run simulation' })).toBeEnabled()
  })

  it('shows the flat-forecast note, the typical state, the summary tiles and the action card', async () => {
    await openWithKey()
    await run()
    await screen.findByTestId('label-banner')
    const callout = screen.getByRole('complementary')
    expect(within(callout).getByRole('heading', { name: 'Why does the forecast go flat?' })).toBeInTheDocument()
    expect(within(callout).getByText(FLAT_NOTE)).toBeInTheDocument()
    expect(screen.getByText('Typical queue assumed').nextSibling).toHaveTextContent('38.4 patients')
    expect(screen.getByText('Mean predicted wait, selected days').nextSibling).toHaveTextContent('61.5 min')
    expect(screen.getByText('Expected share over 60 min').nextSibling).toHaveTextContent('50.0%')

    const action = screen.getByRole('region', { name: 'What if you add or cut a doctor?' })
    expect(within(action).getByRole('article', { name: 'Add a doctor' })).toHaveTextContent('Minutes saved')
    expect(within(action).getByText(/^Adding a doctor on these days lowers the expected wait by 6\.5 min \(share over 60 min: 52% -> 40%\)/)).toBeInTheDocument()
    expect(within(action).getByRole('article', { name: 'Cut a doctor' })).toHaveTextContent('Minutes added')
    expect(within(action).getByText(/^Cutting a doctor on these days raises the expected wait by 7\.0 min/)).toBeInTheDocument()
  })

  it('blocks Run and shows the range when a value is out of range', async () => {
    const fetchMock = await openWithKey()
    await userEvent.clear(number('Doctors on duty'))
    await userEvent.type(number('Doctors on duty'), '11')
    expect(screen.getByText('Between 1 and 10')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Run simulation' })).toBeDisabled()
    await userEvent.clear(number('Doctors on duty'))
    await userEvent.type(number('Doctors on duty'), '4')
    await userEvent.clear(number('History days'))
    await userEvent.type(number('History days'), '5')
    expect(screen.getByText('Between 14 and 60')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Run simulation' })).toBeDisabled()
    expect(callsTo(fetchMock, '/lab/simulate')).toHaveLength(0)
  })

  it('blocks Run when patients per day x forecast days is above the work cap, and says what to reduce', async () => {
    await openWithKey()
    await userEvent.clear(number('Patients per day'))
    await userEvent.type(number('Patients per day'), '200')
    expect(screen.getByRole('alert')).toHaveTextContent(/200 patients a day x 7 forecast days = 1400.*at most 600.*Reduce the forecast days or the patients per day/)
    expect(screen.getByRole('button', { name: 'Run simulation' })).toBeDisabled()
    await userEvent.clear(number('Patients per day'))
    await userEvent.type(number('Patients per day'), '80')
    expect(screen.getByRole('button', { name: 'Run simulation' })).toBeEnabled()          // 80 x 7 = 560
  })

  it('shows the server message when the run is refused', async () => {
    await openWithKey({ simulate: () => new Response(JSON.stringify({ detail: 'Too many visits to score' }), { status: 422, headers: { 'Content-Type': 'application/json' } }) })
    await run()
    expect(await screen.findByRole('alert')).toHaveTextContent('Too many visits to score')
  })
})
