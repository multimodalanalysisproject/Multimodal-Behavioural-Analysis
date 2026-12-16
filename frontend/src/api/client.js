import axios from 'axios'

// Single configured Axios instance. Interceptors for auth (401 handling, CSRF header)
// are added in Phase 7/8 once authentication exists.
export const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? 'http://localhost:8000/api/v1'

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  withCredentials: true,
  timeout: 15000,
})

/** Converts any Axios error into { status, code, message } using the backend's error shape. */
export function toApiError(error) {
  if (error.response) {
    const body = error.response.data?.error
    return {
      status: error.response.status,
      code: body?.code ?? `http_${error.response.status}`,
      message: body?.message ?? error.message,
    }
  }
  return { status: 0, code: 'network_error', message: 'The API server could not be reached.' }
}
