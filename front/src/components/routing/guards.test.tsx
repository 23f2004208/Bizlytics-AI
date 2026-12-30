import { render, screen } from '@testing-library/react'
import { createMemoryRouter, Outlet, RouterProvider, useLocation } from 'react-router'
import { describe, expect, it, vi } from 'vitest'
import { AuthContext, type AuthContextValue } from '../../hooks/useAuth'
import type { Session } from '../../types/api'
import { PublicOnly, RequireAuth, RequireRole } from './guards'

const session: Session = {
  user: { id: 1, full_name: 'Olivia', email: 'o@example.com', role: 'USER', is_active: true, created_at: '' },
  business: { id: 1, business_name: 'Bakery', business_type: null, created_at: '' },
  onboarding: {
    has_data_source: false,
    has_successful_import: false,
    latest_data_source_id: null,
  },
}

function auth(overrides: Partial<AuthContextValue>): AuthContextValue {
  return {
    status: 'anonymous',
    session: null,
    login: vi.fn(),
    register: vi.fn(),
    logout: vi.fn(),
    refresh: vi.fn(),
    setSession: vi.fn(),
    ...overrides,
  }
}

function WhereAmI() {
  const location = useLocation()
  return <p data-testid="location">{`${location.pathname}${location.search}`}</p>
}

function renderAt(path: string, value: AuthContextValue) {
  const router = createMemoryRouter(
    [
      { path: '/login', element: <PublicOnly />, children: [{ index: true, element: <p>login form</p> }] },
      {
        element: <RequireAuth />,
        children: [
          { path: '/onboarding/google', element: <p>google page</p> },
          { path: '/onboarding', element: <WhereAmI /> },
          { element: <RequireRole role="ADMIN" />, children: [{ path: '/admin/users', element: <p>admin page</p> }] },
        ],
      },
      { path: '*', element: <><WhereAmI /><Outlet /></> },
    ],
    { initialEntries: [path] },
  )
  return render(
    <AuthContext.Provider value={value}>
      <RouterProvider router={router} />
    </AuthContext.Provider>,
  )
}

describe('route guards', () => {
  it('sends anonymous visitors to login, remembering where they were going', async () => {
    renderAt('/onboarding/google', auth({ status: 'anonymous' }))
    expect(await screen.findByText('login form')).toBeInTheDocument()
  })

  it('shows protected pages to signed-in users', async () => {
    renderAt('/onboarding/google', auth({ status: 'authenticated', session }))
    expect(await screen.findByText('google page')).toBeInTheDocument()
  })

  it('waits while the session is being checked', () => {
    renderAt('/onboarding/google', auth({ status: 'loading' }))
    expect(screen.getByText('Checking your session…')).toBeInTheDocument()
    expect(screen.queryByText('google page')).not.toBeInTheDocument()
  })

  it('offers a retry when the API is unreachable', () => {
    renderAt('/onboarding/google', auth({ status: 'unavailable' }))
    expect(screen.getByText("We can't reach Bizlytics")).toBeInTheDocument()
  })

  it('redirects signed-in users away from login to the requested page', async () => {
    renderAt('/login?next=%2Fonboarding%2Fgoogle', auth({ status: 'authenticated', session }))
    expect(await screen.findByText('google page')).toBeInTheDocument()
  })

  it('ignores off-site redirect targets after login', async () => {
    renderAt('/login?next=https%3A%2F%2Fevil.example', auth({ status: 'authenticated', session }))
    expect(await screen.findByTestId('location')).toHaveTextContent('/onboarding')
  })

  it('keeps regular users out of admin pages', async () => {
    renderAt('/admin/users', auth({ status: 'authenticated', session }))
    expect(await screen.findByText("You don't have access to this page")).toBeInTheDocument()
    expect(screen.queryByText('admin page')).not.toBeInTheDocument()
  })

  it('lets admins into admin pages', async () => {
    const admin = { ...session, user: { ...session.user, role: 'ADMIN' as const } }
    renderAt('/admin/users', auth({ status: 'authenticated', session: admin }))
    expect(await screen.findByText('admin page')).toBeInTheDocument()
  })
})
