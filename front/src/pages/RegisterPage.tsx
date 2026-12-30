import { useState, type FormEvent } from 'react'
import { Link } from 'react-router'
import { Button } from '../components/ui/Button'
import { SelectField, TextField } from '../components/ui/Field'
import { Alert } from '../components/ui/Feedback'
import { useAuth } from '../hooks/useAuth'
import { ApiError, errorMessage } from '../services/apiClient'
import { businessTypeOptions } from '../utils/businessTypes'

const typeOptions = businessTypeOptions()

interface FormState {
  full_name: string
  business_name: string
  email: string
  password: string
  business_type: string
}

function clientSideErrors(form: FormState): Record<string, string> {
  const errors: Record<string, string> = {}
  if (!form.full_name.trim()) errors.full_name = 'This field is required.'
  if (!form.business_name.trim()) errors.business_name = 'This field is required.'
  if (!/^\S+@\S+\.\S+$/.test(form.email.trim())) errors.email = 'Enter a valid email address.'
  if (form.password.length < 8) errors.password = 'Must be at least 8 characters.'
  else if (!/[A-Za-z]/.test(form.password) || !/\d/.test(form.password))
    errors.password = 'Password must contain at least one letter and one number.'
  return errors
}

export function RegisterPage() {
  const { register } = useAuth()
  const [form, setForm] = useState<FormState>({
    full_name: '',
    business_name: '',
    email: '',
    password: '',
    business_type: '',
  })
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({})

  const update = (key: keyof FormState) => (event: { target: { value: string } }) =>
    setForm((current) => ({ ...current, [key]: event.target.value }))

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setError(null)
    const localErrors = clientSideErrors(form)
    setFieldErrors(localErrors)
    if (Object.keys(localErrors).length > 0) return

    setSubmitting(true)
    try {
      // Success starts a session; <PublicOnly> then moves on to Google Sheet onboarding.
      await register({ ...form, business_type: form.business_type || null })
    } catch (err) {
      if (err instanceof ApiError && err.code === 'VALIDATION_ERROR') setFieldErrors(err.fields)
      else if (err instanceof ApiError && err.code === 'EMAIL_ALREADY_REGISTERED') setFieldErrors({ email: err.message })
      else setError(errorMessage(err))
      setSubmitting(false)
    }
  }

  return (
    <div>
      <h1 className="text-2xl font-semibold tracking-heading">Create your account</h1>
      <p className="mt-2 text-muted">
        Set up your workspace, then connect the Google Sheet with your sales data.
      </p>

      {error && (
        <Alert tone="error" className="mt-6">
          {error}
        </Alert>
      )}

      <form onSubmit={handleSubmit} className="mt-8 space-y-5" noValidate>
        <div className="grid gap-5 sm:grid-cols-2">
          <TextField
            label="Full name"
            name="full_name"
            autoComplete="name"
            value={form.full_name}
            onChange={update('full_name')}
            error={fieldErrors.full_name}
            maxLength={120}
          />
          <TextField
            label="Business name"
            name="business_name"
            autoComplete="organization"
            value={form.business_name}
            onChange={update('business_name')}
            error={fieldErrors.business_name}
            maxLength={160}
          />
        </div>
        <TextField
          label="Work email"
          type="email"
          name="email"
          autoComplete="email"
          value={form.email}
          onChange={update('email')}
          error={fieldErrors.email}
        />
        <TextField
          label="Password"
          type="password"
          name="password"
          autoComplete="new-password"
          value={form.password}
          onChange={update('password')}
          error={fieldErrors.password}
          hint="At least 8 characters, including a letter and a number."
          maxLength={128}
        />
        <SelectField
          label="Business type"
          optional
          name="business_type"
          value={form.business_type}
          onChange={update('business_type')}
          options={typeOptions}
          error={fieldErrors.business_type}
          hint="Just for your profile — Bizlytics adapts to your data, not to this label."
        />
        <Button type="submit" size="lg" className="w-full" loading={submitting}>
          Create account
        </Button>
      </form>

      <p className="mt-8 text-center text-sm text-muted">
        Already have an account?{' '}
        <Link to="/login" className="font-medium text-ink underline decoration-accent decoration-2 underline-offset-2 hover:decoration-accent-hover">
          Sign in
        </Link>
      </p>
    </div>
  )
}
