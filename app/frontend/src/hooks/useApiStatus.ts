import { useEffect, useState } from 'react'
import { API_URL } from '../pages/hospital/api'

export type ApiState = { state: 'checking' | 'online' | 'degraded' | 'offline'; version?: string; database?: string }

// Same logic as the status pill in UserApp (GET /ready); UserApp keeps its own copy on purpose.
export function useApiStatus(): ApiState {
  const [api, setApi] = useState<ApiState>({ state: 'checking' })

  useEffect(() => {
    fetch(`${API_URL}/ready`)
      .then(async (response) => {
        if (!response.ok) throw new Error('not ready')
        const body = await response.json()
        setApi({ state: body.status === 'degraded' ? 'degraded' : 'online', version: body.model_version, database: body.database })
      })
      .catch(() => setApi({ state: 'offline' }))
  }, [])

  return api
}

export const apiStatusText = (api: ApiState): string =>
  api.state === 'checking'
    ? 'Checking API'
    : api.state === 'online'
      ? `API online · model ${api.version ?? ''}${api.database === 'unavailable' ? ' · live corrections paused' : ''}`
      : api.state === 'degraded'
        ? 'Backup model active'
        : 'API offline'
