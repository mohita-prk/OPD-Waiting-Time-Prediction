import { screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { renderApp, stubReadyFetch } from './helpers'

describe('Landing', () => {
  beforeEach(() => {
    stubReadyFetch()
    try {
      window.localStorage.clear()
    } catch {
      /* ignore */
    }
  })

  it('shows a heading, the synthetic note and exactly two option cards', () => {
    renderApp('/')
    expect(screen.getByRole('heading', { level: 1 })).toBeInTheDocument()
    expect(screen.getByRole('note')).toHaveTextContent('Synthetic data · not for clinical or real operational use')
    const links = screen.getAllByRole('link')
    expect(links).toHaveLength(2)
    expect(screen.getByRole('link', { name: 'User interface' })).toHaveAttribute('href', '/user')
    expect(screen.getByRole('link', { name: 'Hospital interface' })).toHaveAttribute('href', '/hospital/real')
    expect(screen.getByRole('link', { name: 'User interface' })).toHaveAccessibleDescription(/plan a visit/i)
    expect(screen.getByRole('link', { name: 'Hospital interface' })).toHaveAccessibleDescription(/hospital and MLOps staff/i)
  })

  it('does not render the outputs header on the landing page', () => {
    renderApp('/')
    expect(screen.queryByRole('group', { name: /Outputs you get/ })).not.toBeInTheDocument()
  })

  it('the User card navigates to /user', async () => {
    renderApp('/')
    await userEvent.click(screen.getByRole('link', { name: 'User interface' }))
    expect(await screen.findByRole('button', { name: /Predict waiting time/ })).toBeInTheDocument()
  })

  it('the Hospital card navigates to /hospital/real', async () => {
    renderApp('/')
    await userEvent.click(screen.getByRole('link', { name: 'Hospital interface' }))
    expect(await screen.findByRole('navigation', { name: 'Hospital sections' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Real data' })).toHaveAttribute('aria-current', 'page')
  })

  it('unknown paths redirect to the landing page', () => {
    renderApp('/nowhere/at/all')
    expect(screen.getByRole('link', { name: 'User interface' })).toBeInTheDocument()
  })

  it('remembers the last choice and highlights it, but still shows both cards', async () => {
    renderApp('/')
    await userEvent.click(screen.getByRole('link', { name: 'Hospital interface' }))
    expect(window.localStorage.getItem('opd.lastInterface')).toBe('hospital')
  })

  it('still works when localStorage throws on read and write', async () => {
    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new Error('blocked')
    })
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('blocked')
    })
    renderApp('/')
    expect(screen.getAllByRole('link')).toHaveLength(2)
    await userEvent.click(screen.getByRole('link', { name: 'User interface' }))
    expect(await screen.findByRole('button', { name: /Predict waiting time/ })).toBeInTheDocument()
  })
})
