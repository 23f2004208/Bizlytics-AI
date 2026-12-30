import { CircleAlert, Compass } from 'lucide-react'
import { isRouteErrorResponse, useRouteError } from 'react-router'
import { ButtonLink } from '../components/ui/Button'
import { Card } from '../components/ui/Card'
import { EmptyState } from '../components/ui/Feedback'

export function NotFoundPage() {
  return (
    <div className="mx-auto max-w-md px-4 py-24">
      <Card>
        <EmptyState
          icon={<Compass className="size-6" />}
          title="Page not found"
          description="The page you’re looking for doesn’t exist or has moved."
          action={<ButtonLink to="/">Go home</ButtonLink>}
        />
      </Card>
    </div>
  )
}

/** Shown if rendering a route throws. Never displays stack traces to users. */
export function RouteErrorPage() {
  const error = useRouteError()
  if (isRouteErrorResponse(error) && error.status === 404) return <NotFoundPage />
  console.error(error)
  return (
    <div className="mx-auto max-w-md px-4 py-24">
      <Card>
        <EmptyState
          icon={<CircleAlert className="size-6" />}
          title="Something went wrong"
          description="An unexpected error occurred while showing this page. Please reload and try again."
          action={<ButtonLink to="/">Go home</ButtonLink>}
        />
      </Card>
    </div>
  )
}
