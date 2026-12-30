import { render } from '@testing-library/react'
import type { ReactElement } from 'react'
import { createMemoryRouter, RouterProvider, type RouteObject } from 'react-router'
import { vi } from 'vitest'
import { ThemeProvider } from '../components/providers/ThemeProvider'
import { AuthContext, type AuthContextValue } from '../hooks/useAuth'
import type { Session } from '../types/api'

export interface Call {
  method: string
  path: string
  query: URLSearchParams
  body: unknown
}

/** A response other than 200 (or 202 for POST): `fail(409, 'SYNC_IN_PROGRESS', '…')`. */
export interface Failure {
  status: number
  body: unknown
}

export function fail(status: number, code: string, message: string): Failure {
  return { status, body: { error: { code, message } } }
}

function isFailure(value: unknown): value is Failure {
  return typeof value === 'object' && value !== null && 'status' in value && 'body' in value && Object.keys(value).length === 2
}

type Reply = unknown | ((call: Call) => unknown)

/**
 * Replace `fetch` with a table of replies keyed by "METHOD /path". A list is used up one
 * reply per request (the last one repeats); a function computes the reply from the request.
 * Anything not in the table is a 404, so a page asking for something unexpected fails loudly.
 */
export function mockApi(routes: Record<string, Reply | Reply[]>): Call[] {
  const calls: Call[] = []
  const queues = new Map<string, Reply[]>(Object.entries(routes).map(([key, reply]) => [key, Array.isArray(reply) ? [...reply] : [reply]]))
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: string, init?: RequestInit) => {
      const url = new URL(input, 'http://localhost')
      const method = init?.method ?? 'GET'
      const call: Call = { method, path: url.pathname, query: url.searchParams, body: init?.body ? JSON.parse(String(init.body)) : null }
      calls.push(call)
      const json = (body: unknown, status: number) =>
        status === 204 ? new Response(null, { status }) : new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
      const queue = queues.get(`${method} ${url.pathname}`)
      if (!queue) return json({ error: { code: 'NOT_FOUND', message: `No mock for ${method} ${url.pathname}` } }, 404)
      const next = queue.length > 1 ? queue.shift() : queue[0]
      const reply = typeof next === 'function' ? (next as (call: Call) => unknown)(call) : next
      if (isFailure(reply)) return json(reply.body, reply.status)
      if (reply === null && method === 'DELETE') return json(null, 204)
      return json(reply, 200)
    }),
  )
  return calls
}

export const ownerSession: Session = {
  user: { id: 1, full_name: 'Olivia Owner', email: 'o@example.com', role: 'USER', is_active: true, created_at: '2026-01-01T09:00:00Z' },
  business: { id: 1, business_name: "Olivia's Bakery", business_type: null, created_at: '2026-01-01T09:00:00Z' },
  onboarding: { has_data_source: true, has_successful_import: true, latest_data_source_id: 7 },
}

export const adminSession: Session = {
  user: { id: 99, full_name: 'Ada Admin', email: 'admin@example.com', role: 'ADMIN', is_active: true, created_at: '2026-01-01T09:00:00Z' },
  business: null,
  onboarding: { has_data_source: false, has_successful_import: false, latest_data_source_id: null },
}

export function authValue(session: Session, overrides: Partial<AuthContextValue> = {}): AuthContextValue {
  return {
    status: 'authenticated',
    session,
    login: vi.fn(),
    register: vi.fn(),
    logout: vi.fn(async () => undefined),
    refresh: vi.fn(async () => session),
    setSession: vi.fn(),
    ...overrides,
  }
}

/** Render routes at `entry` for a signed-in `session`. Returns the router and the auth value. */
export function renderApp(routes: RouteObject[] | ReactElement, entry: string, session: Session = ownerSession, path = '*') {
  const auth = authValue(session)
  const table = Array.isArray(routes) ? routes : [{ path, element: routes }]
  const router = createMemoryRouter(table, { initialEntries: [entry] })
  render(
    <ThemeProvider>
      <AuthContext.Provider value={auth}>
        <RouterProvider router={router} />
      </AuthContext.Provider>
    </ThemeProvider>,
  )
  return { router, auth }
}
