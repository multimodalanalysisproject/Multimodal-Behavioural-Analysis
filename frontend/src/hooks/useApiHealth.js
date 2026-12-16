import { useCallback, useEffect, useState } from 'react'
import { fetchHealth } from '@/api/health.api'
import { toApiError } from '@/api/client'

const LOADING = { status: 'loading', data: null, error: null }
const success = (data) => ({ status: 'success', data, error: null })
const failure = (error) => ({ status: 'error', data: null, error: toApiError(error) })

/** Loads the backend health report. Returns { status, data, error, refresh }. */
export function useApiHealth() {
  const [state, setState] = useState(LOADING)
  const [requestId, setRequestId] = useState(0)

  useEffect(() => {
    let cancelled = false // ignore responses that arrive after unmount or a newer request
    fetchHealth()
      .then((data) => !cancelled && setState(success(data)))
      .catch((error) => !cancelled && setState(failure(error)))
    return () => {
      cancelled = true
    }
  }, [requestId])

  const refresh = useCallback(() => {
    setState((prev) => ({ ...prev, status: 'loading' }))
    setRequestId((id) => id + 1)
  }, [])

  return { ...state, refresh }
}
