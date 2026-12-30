import { useState, type FormEvent } from 'react'
import { Link, useSearchParams } from 'react-router'
import { Button } from '../components/ui/Button'
import { TextField } from '../components/ui/Field'
import { Alert } from '../components/ui/Feedback'
import { useAuth } from '../hooks/useAuth'
import { ApiError, errorMessage } from '../services/apiClient'

export function LoginPage() {
  const { login } = useAuth()
  const [params] = useSearchParams()
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({})

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setSubmitting(true)
    setError(null)
    setFieldErrors({})
    try {
      // On success the session updates and <PublicOnly> redirects to ?next or home.
      await login({ email, password })
    } catch (err) {
      if (err instanceof ApiError && err.code === 'VALIDATION_ERROR') setFieldErrors(err.fields)
      else setError(errorMessage(err))
      setSubmitting(false)
    }
  }

  const registerLink = params.get('next') ? `/register?next=${encodeURIComponent(params.get('next') ?? '')}` : '/register'

  return (
    <div>
      <h1 className="text-2xl font-semibold tracking-heading">Welcome back</h1>
      <p className="mt-2 text-muted">Sign in to your Bizlytics workspace.</p>

      {error && (
        <Alert tone="error" className="mt-6">
          {error}
        </Alert>
      )}

      <form onSubmit={handleSubmit} className="mt-8 space-y-5" noValidate>
        <TextField
          label="Email"
          type="email"
          name="email"
          autoComplete="email"
          required
          value={email}
          onChange={(event) => setEmail(event.target.value)}
          error={fieldErrors.email}
        />
        <TextField
          label="Password"
          type="password"
          name="password"
          autoComplete="current-password"
          required
          value={password}
          onChange={(event) => setPassword(event.target.value)}
          error={fieldErrors.password}
        />
        <Button type="submit" size="lg" className="w-full" loading={submitting}>
          Sign in
        </Button>
      </form>

      <p className="mt-8 text-center text-sm text-muted">
        New to Bizlytics?{' '}
        <Link to={registerLink} className="font-medium text-ink underline decoration-accent decoration-2 underline-offset-2 hover:decoration-accent-hover">
          Create an account
        </Link>
      </p>
    </div>
  )
}
