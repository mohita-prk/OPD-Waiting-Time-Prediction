export const API_URL = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, '') || 'http://localhost:8000'

const KEY_MESSAGE = 'The staff key is missing or was not accepted by the server.'

async function errorMessage(response: Response): Promise<string> {
  // The server answers 401 'API key required' both for a missing and for a wrong key, so its text would mislead
  if (response.status === 401) return KEY_MESSAGE
  const body = await response.json().catch(() => null)
  const detail = body?.detail
  if (Array.isArray(detail) && detail.length > 0) {
    const field = String(detail[0]?.loc?.slice(-1)?.[0] ?? '').replace(/_/g, ' ')
    return field ? `${field}: ${detail[0].msg}` : String(detail[0].msg)
  }
  if (typeof detail === 'string') return detail
  if (response.status === 403) return 'The staff key is missing or not accepted'
  return 'The request failed'
}

/** Calls the API (staff endpoints need the key; it is sent as X-API-Key and never stored). Throws a readable Error. */
export async function labFetch<T = unknown>(path: string, init: RequestInit = {}, staffKey = ''): Promise<T> {
  const headers = new Headers(init.headers)
  if (init.body && !headers.has('Content-Type')) headers.set('Content-Type', 'application/json')
  if (staffKey) headers.set('X-API-Key', staffKey)
  let response: Response
  try {
    response = await fetch(`${API_URL}${path}`, { ...init, headers })
  } catch {
    throw new Error('Unable to reach the prediction API')
  }
  if (!response.ok) throw new Error(await errorMessage(response))
  return (await response.json()) as T
}

/** POSTs JSON and returns the response body as a Blob (the CSV download). Throws a readable Error. */
export async function labDownload(path: string, body: unknown, staffKey = ''): Promise<Blob> {
  const headers = new Headers({ 'Content-Type': 'application/json' })
  if (staffKey) headers.set('X-API-Key', staffKey)
  let response: Response
  try {
    response = await fetch(`${API_URL}${path}`, { method: 'POST', headers, body: JSON.stringify(body) })
  } catch {
    throw new Error('Unable to reach the prediction API')
  }
  if (!response.ok) throw new Error(await errorMessage(response))
  return await response.blob()
}
