import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { createMemoryRouter, RouterProvider } from 'react-router'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { ThemeProvider } from '@/context/ThemeContext'
import { routes } from '@/app/routes'
import { fetchHealth } from '@/api/health.api'

vi.mock('@/api/health.api', () => ({ fetchHealth: vi.fn() }))

function renderAt(path = '/') {
  const router = createMemoryRouter(routes, { initialEntries: [path] })
  return render(
    <ThemeProvider>
      <RouterProvider router={router} />
    </ThemeProvider>,
  )
}

describe('DevStatus page', () => {
  beforeEach(() => {
    vi.mocked(fetchHealth).mockReset()
  })

  it('shows the health data returned by the API', async () => {
    vi.mocked(fetchHealth).mockResolvedValue({
      status: 'ok',
      app_version: '0.1.0',
      environment: 'development',
      database: 'ok',
      ml_package_version: '0.1.0',
    })
    renderAt('/')
    expect(await screen.findByText('Connected')).toBeInTheDocument()
    expect(screen.getByText('Reachable')).toBeInTheDocument()
    expect(screen.getByText('development')).toBeInTheDocument()
  })

  it('reports an unavailable database honestly', async () => {
    vi.mocked(fetchHealth).mockResolvedValue({
      status: 'degraded',
      app_version: '0.1.0',
      environment: 'development',
      database: 'unavailable',
      ml_package_version: '0.1.0',
    })
    renderAt('/')
    expect(await screen.findByText('Unavailable')).toBeInTheDocument()
  })

  it('shows an error when the API cannot be reached', async () => {
    vi.mocked(fetchHealth).mockRejectedValue(new Error('Network Error'))
    renderAt('/')
    expect(await screen.findByRole('alert')).toHaveTextContent('Unreachable')
  })

  it('re-checks health when the button is pressed', async () => {
    vi.mocked(fetchHealth).mockRejectedValueOnce(new Error('Network Error')).mockResolvedValue({
      status: 'ok',
      app_version: '0.1.0',
      environment: 'development',
      database: 'ok',
      ml_package_version: '0.1.0',
    })
    renderAt('/')
    await screen.findByRole('alert')
    await userEvent.click(screen.getByRole('button', { name: 'Check again' }))
    expect(await screen.findByText('Connected')).toBeInTheDocument()
    expect(fetchHealth).toHaveBeenCalledTimes(2)
  })

  it('renders the not-found page for unknown routes', async () => {
    vi.mocked(fetchHealth).mockResolvedValue({})
    renderAt('/missing')
    expect(screen.getByRole('heading', { name: 'Page not found' })).toBeInTheDocument()
  })
})
