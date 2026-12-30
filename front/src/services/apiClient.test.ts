import { afterEach, describe, expect, it, vi } from 'vitest'
import { api, ApiError, NETWORK_ERROR_MESSAGE, onUnauthorized } from './apiClient'

function jsonResponse(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe('api client', () => {
  it('sends JSON with the session cookie and returns the parsed body', async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse(200, { ok: true }))
    vi.stubGlobal('fetch', fetchMock)

    await expect(api.post('/api/auth/login', { email: 'a@b.com' })).resolves.toEqual({ ok: true })

    const [url, init] = fetchMock.mock.calls[0]
    expect(url).toBe('/api/auth/login')
    expect(init.credentials).toBe('include')
    expect(init.headers['Content-Type']).toBe('application/json')
    expect(init.body).toBe('{"email":"a@b.com"}')
  })

  it('drops empty query parameters', async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse(200, {}))
    vi.stubGlobal('fetch', fetchMock)
    await api.get('/api/google/spreadsheets', { query: { search: '', page_token: 'abc', other: null } })
    expect(fetchMock.mock.calls[0][0]).toBe('/api/google/spreadsheets?page_token=abc')
  })

  it('turns the backend error shape into an ApiError with field messages', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        jsonResponse(422, {
          error: { code: 'VALIDATION_ERROR', message: 'Please correct the highlighted fields.', fields: { email: 'Enter a valid email address.' } },
        }),
      ),
    )
    const error = await api.post('/api/auth/register', {}).catch((e: unknown) => e)
    expect(error).toBeInstanceOf(ApiError)
    expect(error).toMatchObject({
      status: 422,
      code: 'VALIDATION_ERROR',
      message: 'Please correct the highlighted fields.',
      fields: { email: 'Enter a valid email address.' },
    })
  })

  it('never surfaces non-JSON server output to the user', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response('<html>Traceback ...</html>', { status: 502 })))
    const error = (await api.get('/api/health').catch((e: unknown) => e)) as ApiError
    expect(error.code).toBe('HTTP_ERROR')
    expect(error.message).toBe('Something went wrong. Please try again.')
  })

  it('reports network failures with a friendly message', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')))
    const error = (await api.get('/api/auth/me').catch((e: unknown) => e)) as ApiError
    expect(error.code).toBe('NETWORK_ERROR')
    expect(error.message).toBe(NETWORK_ERROR_MESSAGE)
  })

  it('notifies listeners when the session is no longer valid', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(jsonResponse(401, { error: { code: 'NOT_AUTHENTICATED', message: 'Please sign in to continue.' } })))
    const listener = vi.fn()
    const unsubscribe = onUnauthorized(listener)
    await api.get('/api/auth/me').catch(() => undefined)
    unsubscribe()
    await api.get('/api/auth/me').catch(() => undefined)
    expect(listener).toHaveBeenCalledTimes(1)
  })

  it('returns undefined for 204 responses', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(null, { status: 204 })))
    await expect(api.post('/api/auth/logout')).resolves.toBeUndefined()
  })
})
