import { screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { renderApp, stubReadyFetch } from './helpers'

describe('/user', () => {
  it('renders the predict form and an empty estimate', async () => {
    const fetchMock = stubReadyFetch()
    renderApp('/user')
    expect(screen.getByLabelText('Patients ahead')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Predict waiting time/ })).toBeInTheDocument()
    expect(screen.getByTestId('estimate')).toHaveTextContent('—')
    expect(screen.getByText('Synthetic data · not for clinical or real operational use')).toHaveClass('synthetic-banner')
    // the status pill is driven by GET /ready
    expect(await screen.findByText(/API online · model v-test/)).toBeInTheDocument()
    expect(fetchMock).toHaveBeenCalledWith(expect.stringMatching(/\/ready$/))
  })

  it('shows the outputs header in user mode above the screen', () => {
    stubReadyFetch()
    renderApp('/user')
    expect(screen.getByRole('link', { name: /Switch interface/ })).toHaveAttribute('href', '/')
    expect(screen.getByRole('group', { name: /Outputs you get/ })).toBeInTheDocument()
  })
})
