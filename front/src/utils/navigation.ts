import type { Session } from '../types/api'

/**
 * Only allow same-app relative paths as post-login redirects ("/profile"),
 * never absolute or protocol-relative URLs ("https://evil", "//evil").
 */
export function safeNextPath(next: string | null | undefined): string | null {
  if (!next || !next.startsWith('/') || next.startsWith('//') || next.startsWith('/\\')) return null
  return next
}

/** Where a signed-in user should land when no explicit destination was requested. */
export function homePathFor(session: Session): string {
  if (session.user.role === 'ADMIN' && !session.business) return '/admin'
  return session.onboarding.has_successful_import ? '/dashboard' : '/onboarding'
}

export interface NavEntry {
  to: string
  label: string
  /** Match the path exactly (for a section's index page). */
  end?: boolean
}

/** The product's navigation. Sales, analytics, ML and AI only — there is no inventory section. */
export const USER_NAV: NavEntry[] = [
  { to: '/dashboard', label: 'Dashboard' },
  { to: '/ml', label: 'ML Analytics' },
  { to: '/insights', label: 'AI Insights' },
  { to: '/data', label: 'Data Source' },
  { to: '/profile', label: 'Profile' },
]

export const ADMIN_NAV: NavEntry[] = [
  { to: '/admin', label: 'Overview', end: true },
  { to: '/admin/users', label: 'Users' },
  { to: '/admin/sync', label: 'Sync Health' },
]

/**
 * Which navigation a signed-in user sees. An administrator without a business only
 * administers; one who also runs a business (a promoted account) sees the admin
 * navigation inside /admin and the normal one elsewhere, with a link across.
 */
export function navigationFor(session: Session, pathname: string): NavEntry[] {
  const isAdmin = session.user.role === 'ADMIN'
  if (!session.business) return isAdmin ? ADMIN_NAV : [{ to: '/profile', label: 'Profile' }]
  if (!isAdmin) return USER_NAV
  return pathname.startsWith('/admin') ? [...ADMIN_NAV, { to: '/dashboard', label: 'Back to app' }] : [...USER_NAV, { to: '/admin', label: 'Admin' }]
}
