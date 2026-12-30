import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'
import { AuthContext, type AuthContextValue, type AuthStatus } from '../../hooks/useAuth'
import { ApiError, onUnauthorized } from '../../services/apiClient'
import { authService } from '../../services/bizlyticsApi'
import type { LoginPayload, RegisterPayload, Session } from '../../types/api'

export function AuthProvider({ children }: { children: ReactNode }) {
  const [status, setStatus] = useState<AuthStatus>('loading')
  const [session, setSessionState] = useState<Session | null>(null)

  const setSession = useCallback((next: Session) => {
    setSessionState(next)
    setStatus('authenticated')
  }, [])

  const clearSession = useCallback(() => {
    setSessionState(null)
    setStatus('anonymous')
  }, [])

  const handleSessionError = useCallback(
    (error: unknown) => {
      if (error instanceof ApiError && error.status === 401) clearSession()
      // Network/server trouble: keep an existing session, otherwise report it.
      else setStatus((previous) => (previous === 'authenticated' ? previous : 'unavailable'))
    },
    [clearSession],
  )

  const refresh = useCallback(async (): Promise<Session | null> => {
    try {
      const current = await authService.me()
      setSession(current)
      return current
    } catch (error) {
      handleSessionError(error)
      return null
    }
  }, [handleSessionError, setSession])

  // Ask the API who is signed in when the app starts.
  useEffect(() => {
    const controller = new AbortController()
    authService
      .me(controller.signal)
      .then(setSession)
      .catch((error: unknown) => {
        if (!controller.signal.aborted) handleSessionError(error)
      })
    return () => controller.abort()
  }, [handleSessionError, setSession])

  // Any 401 from the API means the session cookie expired or was revoked.
  useEffect(() => onUnauthorized(clearSession), [clearSession])

  const login = useCallback(
    async (payload: LoginPayload) => {
      const next = await authService.login(payload)
      setSession(next)
      return next
    },
    [setSession],
  )

  const register = useCallback(
    async (payload: RegisterPayload) => {
      const next = await authService.register(payload)
      setSession(next)
      return next
    },
    [setSession],
  )

  const logout = useCallback(async () => {
    try {
      await authService.logout()
    } finally {
      clearSession()
    }
  }, [clearSession])

  const value = useMemo<AuthContextValue>(
    () => ({ status, session, login, register, logout, refresh, setSession }),
    [status, session, login, register, logout, refresh, setSession],
  )

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}
