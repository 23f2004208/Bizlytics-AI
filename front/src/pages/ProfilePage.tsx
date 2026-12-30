import { FileSpreadsheet, LogOut, Trash2, UserRound } from 'lucide-react'
import { useState, type FormEvent, type ReactNode } from 'react'
import { useNavigate } from 'react-router'
import { PageHeader } from '../components/ui/Brand'
import { Button } from '../components/ui/Button'
import { Card, CardBody, CardHeader } from '../components/ui/Card'
import { SelectField, TextField } from '../components/ui/Field'
import { Alert, Badge, ConnectionStatusBadge, Spinner } from '../components/ui/Feedback'
import { useAuth, useSession } from '../hooks/useAuth'
import { useResource } from '../hooks/useResource'
import { ApiError, errorMessage } from '../services/apiClient'
import { authService, dataSourceService } from '../services/bizlyticsApi'
import { businessTypeOptions } from '../utils/businessTypes'
import { formatDateTime, formatNumber } from '../utils/format'

function ReadOnly({ label, value }: { label: string; value: ReactNode }) {
  return (
    <div>
      <p className="mb-1.5 text-sm font-medium">{label}</p>
      <div className="rounded-lg border border-muted/15 bg-canvas/50 px-3.5 py-2.5 text-sm text-muted">
        {value}
      </div>
    </div>
  )
}

export function ProfilePage() {
  const session = useSession()
  const { setSession, logout } = useAuth()
  const navigate = useNavigate()
  const hasBusiness = session.business !== null

  const [form, setForm] = useState({
    full_name: session.user.full_name,
    business_name: session.business?.business_name ?? '',
    business_type: session.business?.business_type ?? '',
  })
  const [saving, setSaving] = useState(false)
  const [saved, setSaved] = useState(false)
  const [saveError, setSaveError] = useState<string | null>(null)
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({})

  const sources = useResource((signal) => dataSourceService.list(signal), hasBusiness ? 'sources' : null)
  const [confirmDelete, setConfirmDelete] = useState<number | null>(null)
  const [deleting, setDeleting] = useState(false)
  const [deleteError, setDeleteError] = useState<string | null>(null)

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setSaving(true)
    setSaved(false)
    setSaveError(null)
    setFieldErrors({})
    try {
      const updated = await authService.updateProfile(
        hasBusiness
          ? { full_name: form.full_name, business_name: form.business_name, business_type: form.business_type || null }
          : { full_name: form.full_name },
      )
      setSession(updated)
      setSaved(true)
    } catch (error) {
      if (error instanceof ApiError && error.code === 'VALIDATION_ERROR') setFieldErrors(error.fields)
      else setSaveError(errorMessage(error))
    } finally {
      setSaving(false)
    }
  }

  async function removeSource(id: number) {
    setDeleting(true)
    setDeleteError(null)
    try {
      await dataSourceService.remove(id)
      setConfirmDelete(null)
      sources.reload()
    } catch (error) {
      setDeleteError(errorMessage(error))
    } finally {
      setDeleting(false)
    }
  }

  async function signOut() {
    await logout()
    navigate('/login', { replace: true })
  }

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <PageHeader eyebrow="Settings" title="Profile" description="Your account, business and connected data." />

      <Card>
        <CardHeader icon={<UserRound className="size-5" />} title="Account" />
        <CardBody>
          <form onSubmit={save} className="space-y-5" noValidate>
            {saved && <Alert tone="success" onDismiss={() => setSaved(false)}>Profile saved.</Alert>}
            {saveError && <Alert tone="error">{saveError}</Alert>}
            <div className="grid gap-5 sm:grid-cols-2">
              <TextField
                label="Full name"
                value={form.full_name}
                onChange={(event) => setForm({ ...form, full_name: event.target.value })}
                error={fieldErrors.full_name}
                maxLength={120}
              />
              <ReadOnly label="Email" value={session.user.email} />
              {hasBusiness && (
                <>
                  <TextField
                    label="Business name"
                    value={form.business_name}
                    onChange={(event) => setForm({ ...form, business_name: event.target.value })}
                    error={fieldErrors.business_name}
                    maxLength={160}
                  />
                  <SelectField
                    label="Business type"
                    optional
                    value={form.business_type}
                    onChange={(event) => setForm({ ...form, business_type: event.target.value })}
                    options={businessTypeOptions(session.business?.business_type)}
                    hint="Informational only — it doesn’t change your analytics."
                  />
                </>
              )}
              <ReadOnly
                label="Role"
                value={<Badge tone={session.user.role === 'ADMIN' ? 'info' : 'neutral'}>{session.user.role}</Badge>}
              />
              <ReadOnly label="Member since" value={formatDateTime(session.user.created_at)} />
            </div>
            <Button type="submit" loading={saving}>
              Save changes
            </Button>
          </form>
        </CardBody>
      </Card>

      {hasBusiness && (
        <Card>
          <CardHeader icon={<FileSpreadsheet className="size-5" />} title="Data sources" />
          {deleteError && (
            <div className="px-6 pt-5">
              <Alert tone="error">{deleteError}</Alert>
            </div>
          )}
          {sources.loading && (
            <CardBody>
              <Spinner />
            </CardBody>
          )}
          {sources.data?.length === 0 && (
            <CardBody className="text-sm text-muted">No data sources yet.</CardBody>
          )}
          <ul className="divide-y divide-muted/15">
            {sources.data?.map((source) => (
              <li key={source.id} className="flex flex-col gap-3 px-6 py-4 sm:flex-row sm:items-center">
                <div className="min-w-0 flex-1">
                  <p className="truncate text-sm font-medium">
                    {source.spreadsheet_name} / {source.sheet_name}
                  </p>
                  <p className="mt-0.5 flex flex-wrap items-center gap-2 text-xs text-muted">
                    <ConnectionStatusBadge status={source.connection_status} />
                    {source.row_count !== null && `${formatNumber(source.row_count)} rows`}
                  </p>
                </div>
                {confirmDelete === source.id ? (
                  <div className="flex gap-2">
                    <Button variant="danger" size="sm" loading={deleting} onClick={() => removeSource(source.id)}>
                      Delete source & imported data
                    </Button>
                    <Button variant="ghost" size="sm" onClick={() => setConfirmDelete(null)} disabled={deleting}>
                      Cancel
                    </Button>
                  </div>
                ) : (
                  <Button variant="ghost" size="sm" icon={<Trash2 className="size-4" />} onClick={() => setConfirmDelete(source.id)}>
                    Remove
                  </Button>
                )}
              </li>
            ))}
          </ul>
        </Card>
      )}

      <Card>
        <CardBody className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <p className="font-medium">Sign out</p>
            <p className="text-sm text-muted">End your session on this device.</p>
          </div>
          <Button variant="secondary" icon={<LogOut className="size-4" />} onClick={signOut}>
            Sign out
          </Button>
        </CardBody>
      </Card>
    </div>
  )
}
