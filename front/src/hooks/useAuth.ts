import { createContext, useContext } from 'react'
import type { LoginPayload, RegisterPayload, Session } from '../types/api'

/**
 * loading      — asking the API who is signed in
 * authenticated — a valid session cookie exists
 * anonymous    — nobody is signed in
 * unavailable  — the API could not be reached, so we don't know yet
 */
export type AuthStatus = 'loading' | 'authenticated' | 'anonymous' | 'unavailable'

export interface AuthContextValue {
  status: AuthStatus
  session: Session | null
  login: (payload: LoginPayload) => Promise<Session>
  register: (payload: RegisterPayload) => Promise<Session>
  logout: () => Promise<void>
  /** Re-read the session (e.g. after onboarding progress) and return it. */
  refresh: () => Promise<Session | null>
  setSession: (session: Session) => void
}

export const AuthContext = createContext<AuthContextValue | null>(null)

export function useAuth(): AuthContextValue {
  const value = useContext(AuthContext)
  if (!value) throw new Error('useAuth must be used inside <AuthProvider>')
  return value
}

/** For components that only render when signed in (inside <RequireAuth>). */
export function useSession(): Session {
  const { session } = useAuth()
  if (!session) throw new Error('useSession requires an authenticated session')
  return session
}
