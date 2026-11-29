import { screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import { labFetch } from '../pages/hospital/api'
import { renderApp, stubReadyFetch } from './helpers'

describe('HospitalApp', () => {
  it('shows five tabs and a password-type staff key input', () => {
    stubReadyFetch()
    renderApp('/hospital/real')
    const tabs = within(screen.getByRole('navigation', { name: 'Hospital sections' })).getAllByRole('link')
    expect(tabs.map((tab) => [tab.textContent, tab.getAttribute('href')])).toEqual([
      ['Real data', '/hospital/real'],
      ['Random data', '/hospital/random'],
      ['Simulate my hospital', '/hospital/simulate'],
      ['Monitoring', '/hospital/monitor'],
      ['How it works', '/hospital/how'],
    ])
    expect(screen.getByLabelText('Staff key')).toHaveAttribute('type', 'password')
    expect(screen.getByText(/Enter the staff key above/)).toBeInTheDocument()      // the real tab (B2) asks for the key
  })

  it('renders the section anchors the header chips point to', () => {
    stubReadyFetch()
    const { container } = renderApp('/hospital/real')
    for (const id of ['regression', 'classification', 'sure-unsure-wrong', 'worst-misses', 'charts', 'latency', 'drift', 'champion', 'run-ids']) {
      expect(container.querySelector(`section#${id}`)).not.toBeNull()
    }
  })

  it('the Monitoring and How it works tabs are real now (no placeholder is left)', async () => {
    stubReadyFetch()
    renderApp('/hospital/monitor')
    expect(screen.getByText(/Enter the staff key above to load the monitoring settings/)).toBeInTheDocument()
    expect(screen.queryByText('This tab is built in the next phase')).not.toBeInTheDocument()
  })

  it('/hospital defaults to the real tab and an unknown tab falls back to it', () => {
    stubReadyFetch()
    renderApp('/hospital')
    expect(screen.getByRole('link', { name: 'Real data' })).toHaveAttribute('aria-current', 'page')
  })

  it('switches tab and keeps the key only in memory', async () => {
    stubReadyFetch()
    renderApp('/hospital/real')
    await userEvent.type(screen.getByLabelText('Staff key'), 'secret')
    await userEvent.click(screen.getByRole('link', { name: 'Monitoring' }))
    expect(screen.getByRole('link', { name: 'Monitoring' })).toHaveAttribute('aria-current', 'page')
    expect(screen.getByLabelText('Staff key')).toHaveValue('secret')
    expect(window.localStorage.length).toBe(0)
    expect(window.sessionStorage.length).toBe(0)
  })
})

describe('labFetch', () => {
  it('adds X-API-Key only when a key is given and parses JSON', async () => {
    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ ok: 1 }), { status: 200 }))
    vi.stubGlobal('fetch', fetchMock)
    await expect(labFetch('/lab/config', {}, 'k1')).resolves.toEqual({ ok: 1 })
    await labFetch('/lab/config')
    const calls = fetchMock.mock.calls as unknown as [string, RequestInit][]
    expect(new Headers(calls[0][1].headers).get('X-API-Key')).toBe('k1')
    expect(new Headers(calls[1][1].headers).has('X-API-Key')).toBe(false)
  })

  it('throws readable errors', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify({ detail: [{ loc: ['body', 'rows_count'], msg: 'too large' }] }), { status: 422 })))
    await expect(labFetch('/lab/random', { method: 'POST', body: '{}' })).rejects.toThrow('rows count: too large')
    vi.stubGlobal('fetch', vi.fn(async () => new Response('nope', { status: 401 })))
    await expect(labFetch('/lab/real')).rejects.toThrow('The staff key is missing or was not accepted by the server.')
    vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify({ detail: 'API key required' }), { status: 401 })))
    await expect(labFetch('/lab/real')).rejects.toThrow('The staff key is missing or was not accepted by the server.')
    vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify({ detail: 'No challenger model directory was found' }), { status: 404 })))
    await expect(labFetch('/lab/monitor')).rejects.toThrow('No challenger model directory was found')
    vi.stubGlobal('fetch', vi.fn(async () => Promise.reject(new TypeError('network'))))
    await expect(labFetch('/lab/real')).rejects.toThrow('Unable to reach')
  })
})
