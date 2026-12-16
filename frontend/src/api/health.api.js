import { apiClient } from './client'

/**
 * GET /health. The backend answers 200 when the database is reachable and
 * 503 (with the same body shape) when it is not, so both are valid health reports.
 */
export async function fetchHealth() {
  const response = await apiClient.get('/health', {
    validateStatus: (status) => status === 200 || status === 503,
  })
  return response.data
}
