import {
  Activity,
  ArrowLeft,
  BrainCircuit,
  Database,
  LayoutDashboard,
  LayoutGrid,
  LogOut,
  Menu,
  Plug,
  ShieldCheck,
  Sparkles,
  UserRound,
  Users,
  X,
  type LucideIcon,
} from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { Link, NavLink, Outlet, useLocation, useNavigate } from 'react-router'
import { useAuth } from '../../hooks/useAuth'
import { cn } from '../../utils/format'
import { homePathFor, navigationFor } from '../../utils/navigation'
import { ButtonLink } from '../ui/Button'
import { Logo, ThemeToggle } from '../ui/Brand'

const CURRENT_YEAR = new Date().getFullYear()

export function PublicLayout() {
  const { status, session } = useAuth()
  return (
    <div className="flex min-h-dvh flex-col">
      <header className="glass sticky top-0 z-20 border-b">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-4 px-4 sm:px-6">
          <Logo />
          <div className="flex items-center gap-2 sm:gap-3">
            <ThemeToggle />
            {status === 'authenticated' && session ? (
              <ButtonLink to={homePathFor(session)} size="sm">
                Open workspace
              </ButtonLink>
            ) : (
              <>
                <ButtonLink to="/login" variant="ghost" size="sm">
                  Sign in
                </ButtonLink>
                <ButtonLink to="/register" size="sm" className="hidden sm:inline-flex">
                  Get started
                </ButtonLink>
              </>
            )}
          </div>
        </div>
      </header>
      <main className="flex-1">
        <Outlet />
      </main>
      <footer className="border-t border-muted/25 py-8 text-sm text-muted">
        <div className="mx-auto flex max-w-6xl flex-col gap-2 px-4 sm:flex-row sm:justify-between sm:px-6">
          <span>© {CURRENT_YEAR} Bizlytics AI</span>
          <span>No Google sign-in · Your data stays yours</span>
        </div>
      </footer>
    </div>
  )
}

export function AuthLayout() {
  return (
    <div className="grid min-h-dvh lg:grid-cols-[minmax(0,1fr)_minmax(0,1.05fr)]">
      <div className="flex flex-col px-4 py-6 sm:px-10">
        <div className="flex items-center justify-between">
          <Logo />
          <ThemeToggle />
        </div>
        <div className="flex flex-1 items-center justify-center py-10">
          <div className="w-full max-w-md">
            <Outlet />
          </div>
        </div>
      </div>
      <aside className="glass relative hidden overflow-hidden border-l text-ink lg:block">
        <div
          className="absolute inset-0 opacity-[0.07]"
          style={{
            backgroundImage:
              'linear-gradient(to right, var(--text-muted) 1px, transparent 1px), linear-gradient(to bottom, var(--text-muted) 1px, transparent 1px)',
            backgroundSize: '48px 48px',
          }}
          aria-hidden
        />
        <div className="relative flex h-full flex-col justify-between p-12">
          <p className="text-sm font-medium tracking-label text-muted uppercase">Adaptive sales intelligence</p>
          <div className="max-w-md">
            <h2 className="text-3xl font-semibold tracking-heading">Your sales sheet, understood.</h2>
            <p className="mt-4 text-muted">
              Connect the Google Sheet you already use. Bizlytics reads its structure, keeps a clean copy, and builds
              your analytics on top of it.
            </p>
            <ul className="mt-8 space-y-4 text-sm text-ink">
              {[
                { icon: <Plug className="size-4" />, text: 'Upload a file or paste a sheet link — no Google sign-in' },
                { icon: <Database className="size-4" />, text: 'Headers, rows and data types detected automatically' },
                { icon: <ShieldCheck className="size-4" />, text: 'Your data isolated per business' },
              ].map((item) => (
                <li key={item.text} className="flex items-center gap-3">
                  <span className="flex size-8 items-center justify-center rounded-lg bg-accent/25 text-ink">
                    {item.icon}
                  </span>
                  {item.text}
                </li>
              ))}
            </ul>
          </div>
          <p className="text-xs text-muted">Sales analytics · Machine-learning analytics · AI insights</p>
        </div>
      </aside>
    </div>
  )
}

const NAV_ICONS: Record<string, LucideIcon> = {
  '/dashboard': LayoutDashboard,
  '/ml': BrainCircuit,
  '/insights': Sparkles,
  '/data': Database,
  '/profile': UserRound,
  '/admin': LayoutGrid,
  '/admin/users': Users,
  '/admin/sync': Activity,
}

export function AppLayout() {
  const { session, logout } = useAuth()
  const navigate = useNavigate()
  const location = useLocation()
  const [menuOpen, setMenuOpen] = useState(false)
  const [signingOut, setSigningOut] = useState(false)

  const items = (session ? navigationFor(session, location.pathname) : []).map((entry) => {
    // The two links that cross between the app and the admin area get their own icons.
    const Icon =
      entry.label === 'Admin' ? ShieldCheck : entry.label === 'Back to app' ? ArrowLeft : (NAV_ICONS[entry.to] ?? UserRound)
    return { ...entry, icon: <Icon className="size-4" aria-hidden /> }
  })

  async function handleSignOut() {
    setSigningOut(true)
    try {
      await logout()
    } finally {
      navigate('/login', { replace: true })
    }
  }

  const linkClass = ({ isActive }: { isActive: boolean }) =>
    cn(
      'flex items-center gap-2 rounded-lg px-3 py-2 text-sm font-medium transition-colors',
      isActive
        ? 'bg-accent/25 text-ink'
        : 'text-muted hover:bg-surface/50 hover:text-ink',
    )

  return (
    <div className="flex min-h-dvh flex-col">
      <header className="glass sticky top-0 z-20 border-b">
        <div className="mx-auto flex h-16 max-w-6xl items-center gap-6 px-4 sm:px-6">
          <Logo to={session ? homePathFor(session) : '/'} />
          <nav className="hidden flex-1 items-center gap-1 lg:flex" aria-label="Main">
            {items.map((item) => (
              <NavLink key={item.to} to={item.to} end={item.end} className={linkClass}>
                {item.icon}
                {item.label}
              </NavLink>
            ))}
            <button type="button" onClick={handleSignOut} disabled={signingOut} className={linkClass({ isActive: false })}>
              <LogOut className="size-4" aria-hidden />
              Logout
            </button>
          </nav>
          <div className="ml-auto flex items-center gap-3">
            <ThemeToggle />
            <Link to="/profile" className="hidden text-right xl:block" title="Your profile">
              <p className="text-sm leading-tight font-medium">{session?.user.full_name}</p>
              <p className="text-xs leading-tight text-muted">
                {session?.business?.business_name ?? 'Administrator'}
              </p>
            </Link>
            <button
              type="button"
              className="flex size-9 items-center justify-center rounded-lg text-muted hover:bg-surface/50 lg:hidden"
              onClick={() => setMenuOpen((open) => !open)}
              aria-expanded={menuOpen}
              aria-label="Toggle menu"
            >
              {menuOpen ? <X className="size-5" /> : <Menu className="size-5" />}
            </button>
          </div>
        </div>
        {menuOpen && (
          <nav className="border-t border-muted/15 px-4 py-3 lg:hidden" aria-label="Mobile">
            <div className="flex flex-col gap-1">
              {items.map((item) => (
                <NavLink key={item.to} to={item.to} end={item.end} className={linkClass} onClick={() => setMenuOpen(false)}>
                  {item.icon}
                  {item.label}
                </NavLink>
              ))}
              <button type="button" onClick={handleSignOut} disabled={signingOut} className={linkClass({ isActive: false })}>
                <LogOut className="size-4" aria-hidden />
                Logout
              </button>
            </div>
          </nav>
        )}
      </header>
      <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-8 sm:px-6 sm:py-10">
        <Outlet />
      </main>
    </div>
  )
}

/** Placeholder used on marketing surfaces for capabilities that arrive in later phases. */
export function ComingNext({ children }: { children: ReactNode }) {
  return (
    <span className="inline-flex items-center gap-1 rounded-full border border-muted/25 px-2 py-0.5 text-[11px] font-medium text-muted">
      <Sparkles className="size-3" />
      {children}
    </span>
  )
}

