import { render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { describe, expect, it } from 'vitest'
import OutputsHeader from '../components/OutputsHeader'
import { stubReadyFetch } from './helpers'

const renderHeader = (mode: 'user' | 'hospital') =>
  render(
    <MemoryRouter>
      <OutputsHeader mode={mode} />
    </MemoryRouter>,
  )

const chipGroup = () => screen.getByRole('group', { name: 'Outputs you get:' })

describe('OutputsHeader', () => {
  it('user mode shows exactly the four chips, each with a tooltip', () => {
    stubReadyFetch()
    renderHeader('user')
    const items = within(chipGroup()).getAllByRole('listitem')
    expect(items.map((item) => item.textContent)).toEqual(['Estimate', '80% range', 'What drives it', 'Warnings'])
    for (const item of items) expect(item.firstElementChild).toHaveAttribute('title')
    expect(within(chipGroup()).queryAllByRole('link')).toHaveLength(0)
    // the brand is shown only in hospital mode: UserApp has its own top bar with it
    expect(screen.queryByText('OPD Pulse')).not.toBeInTheDocument()
    expect(screen.getByRole('link', { name: /Switch interface/ })).toHaveAttribute('href', '/')
    // the user header does not call the API (UserApp has its own pill)
    expect(screen.queryByText(/Checking API|API online|API offline/)).not.toBeInTheDocument()
  })

  it('hospital mode shows exactly the nine chips, in order, as in-page anchors', async () => {
    stubReadyFetch()
    renderHeader('hospital')
    const links = within(chipGroup()).getAllByRole('link')
    expect(links.map((link) => [link.textContent, link.getAttribute('href')])).toEqual([
      ['Regression', '#regression'],
      ['Classification', '#classification'],
      ['Sure / Unsure / Wrong', '#sure-unsure-wrong'],
      ['Worst misses', '#worst-misses'],
      ['Charts + CSV', '#charts'],
      ['Latency', '#latency'],
      ['Drift + segments', '#drift'],
      ['Champion / challenger', '#champion'],
      ['Run IDs', '#run-ids'],
    ])
    for (const link of links) expect(link.getAttribute('title')).toBeTruthy()
    expect(within(chipGroup()).getAllByRole('listitem')).toHaveLength(9)
    expect(screen.getByText('OPD Pulse')).toBeInTheDocument()
    expect(await screen.findByText(/API online · model v-test/)).toBeInTheDocument()
  })
})
