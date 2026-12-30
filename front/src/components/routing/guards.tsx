import { CloudOff, ShieldAlert } from 'lucide-react'
import { Navigate, Outlet, useLocation, useSearchParams } from 'react-router'
import { useAuth } from '../../hooks/useAuth'
import type { UserRole } from '../../types/api'
import { homePathFor, safeNextPath } from '../../utils/navigation'
import { Button, ButtonLink } from '../ui/Button'
import { Card } from '../ui/Card'
import { EmptyState, PageLoader } from '../ui/Feedback'

function ServiceUnavailable({ onRetry }: { onRetry: () => void }) {
  return (
    <div className="mx-auto max-w-md px-4 py-24">
      <Card>
        <EmptyState
          icon={<CloudOff className="size-6" />}
          title="We can't reach Bizlytics"
          description="The server didn't respond. Check your connection, then try again."
          action={<Button onClick={onRetry}>Try again</Button>}
        />
      </Card>
    </div>
  )
}

/** Renders child routes only for signed-in users; otherwise sends them to /login?next=… */
export function RequireAuth() {
  const { status, refresh } = useAuth()
  const location = useLocation()

  if (status === 'loading') return <PageLoader label="Checking your session…" />
  if (status === 'unavailable') return <ServiceUnavailable onRetry={() => void refresh()} />
  if (status === 'anonymous') {
    const next = encodeURIComponent(`${location.pathname}${location.search}`)
    return <Navigate to={`/login?next=${next}`} replace />
  }
  return <Outlet />
}

/** Role-based guard. The API enforces roles too; this only keeps the UI honest. */
export function RequireRole({ role }: { role: UserRole }) {
  const { session } = useAuth()
  if (session?.user.role !== role) {
    return (
      <div className="mx-auto max-w-md px-4 py-16">
        <Card>
          <EmptyState
            icon={<ShieldAlert className="size-6" />}
            title="You don't have access to this page"
            description="This area is only available to administrators."
            action={<ButtonLink to="/">Go back home</ButtonLink>}
          />
        </Card>
      </div>
    )
  }
  return <Outlet />
}

/** Login/register pages: signed-in users are sent on to where they were going. */
export function PublicOnly() {
  const { status, session } = useAuth()
  const [params] = useSearchParams()

  if (status === 'loading') return <PageLoader />
  if (status === 'authenticated' && session) {
    return <Navigate to={safeNextPath(params.get('next')) ?? homePathFor(session)} replace />
  }
  return <Outlet />
}
