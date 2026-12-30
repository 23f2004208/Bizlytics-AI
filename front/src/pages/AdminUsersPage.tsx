import { Eye, Search, Trash2, UserCheck, UserX, Users, X } from 'lucide-react'
import { useState, type FormEvent } from 'react'
import { useSearchParams } from 'react-router'
import { Pagination } from '../components/admin/Pagination'
import { PageHeader } from '../components/ui/Brand'
import { Button } from '../components/ui/Button'
import { Card, CardBody, CardHeader } from '../components/ui/Card'
import { Alert, Badge, PageLoader, Spinner } from '../components/ui/Feedback'
import { DataTable } from '../components/ui/Layout'
import { useSession } from '../hooks/useAuth'
import { useResource } from '../hooks/useResource'
import { errorMessage } from '../services/apiClient'
import { ADMIN_PAGE_SIZE, adminService } from '../services/bizlyticsApi'
import type { AdminDataSource, AdminUser } from '../types/api'
import { formatDateTime, formatRelative } from '../utils/format'
import { sourceStatus } from '../utils/sync'

function UserDetail({ userId, onClose }: { userId: number; onClose: () => void }) {
  const detail = useResource((signal) => adminService.user(userId, signal), `admin-user:${userId}`)
  const user = detail.data
  return (
    <Card aria-label="User details">
      <CardHeader
        title={user ? user.full_name : 'User'}
        description={user ? `${user.email} · joined ${formatDateTime(user.created_at)}` : undefined}
        action={
          <Button size="sm" variant="ghost" onClick={onClose} icon={<X className="size-4" />}>
            Close
          </Button>
        }
      />
      {detail.loading && (
        <CardBody>
          <Spinner label="Loading user…" />
        </CardBody>
      )}
      {detail.error && (
        <CardBody>
          <Alert tone="error">{detail.error.message}</Alert>
        </CardBody>
      )}
      {user && (
        <>
          <CardBody>
            <dl className="grid gap-x-6 gap-y-4 text-sm sm:grid-cols-2 lg:grid-cols-4">
              {[
                ['Business', user.business_name ?? '—'],
                ['Business type', user.business_type ?? '—'],
                ['Role', user.role],
                ['Status', user.is_active ? 'Active' : 'Disabled'],
                ['Last sync', formatRelative(user.last_sync_at)],
              ].map(([label, value]) => (
                <div key={label}>
                  <dt className="text-xs font-medium tracking-label text-muted uppercase">{label}</dt>
                  <dd className="mt-1 font-medium">{value}</dd>
                </div>
              ))}
            </dl>
          </CardBody>
          <DataTable<AdminDataSource>
            caption="Data sources of this user"
            rows={user.sources}
            rowKey={(source) => source.id}
            empty={<CardBody className="border-t border-muted/15 text-sm text-muted">No data sources connected.</CardBody>}
            columns={[
              { key: 'source', header: 'Data source', render: (s) => `${s.spreadsheet_name} · ${s.sheet_name}` },
              {
                key: 'status',
                header: 'Status',
                render: (s) => {
                  const status = sourceStatus(s.connection_status, s.sync_status)
                  return <Badge tone={status.tone}>{status.label}</Badge>
                },
              },
              { key: 'sync', header: 'Last sync', render: (s) => formatRelative(s.last_sync_at) },
              { key: 'error', header: 'Error', className: 'text-muted', render: (s) => s.error ?? '—' },
            ]}
          />
        </>
      )}
    </Card>
  )
}

export function AdminUsersPage() {
  const session = useSession()
  const [params, setParams] = useSearchParams()
  const search = params.get('search') ?? ''
  const page = Math.max(1, Number(params.get('page')) || 1)
  const [draft, setDraft] = useState(search)
  const users = useResource((signal) => adminService.users({ search, page }, signal), `admin-users:${search}:${page}`, { keepPrevious: true })

  const [viewing, setViewing] = useState<number | null>(null)
  const [confirmDelete, setConfirmDelete] = useState<number | null>(null)
  const [busy, setBusy] = useState<number | null>(null)
  const [notice, setNotice] = useState<{ tone: 'success' | 'error'; text: string } | null>(null)

  function goTo(next: { search?: string; page?: number }) {
    const query: Record<string, string> = {}
    const term = next.search ?? search
    if (term) query.search = term
    if ((next.page ?? 1) > 1) query.page = String(next.page)
    setParams(query)
  }

  function submitSearch(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    goTo({ search: draft.trim(), page: 1 })
  }

  async function act(user: AdminUser, action: () => Promise<unknown>, done: string) {
    setBusy(user.id)
    setNotice(null)
    try {
      await action()
      setNotice({ tone: 'success', text: done })
      setConfirmDelete(null)
      users.reload()
    } catch (error) {
      setNotice({ tone: 'error', text: errorMessage(error) })
    } finally {
      setBusy(null)
    }
  }

  /** Why this account cannot be disabled or deleted here, if it cannot. */
  function protectedReason(user: AdminUser): string | null {
    if (user.id === session.user.id) return 'This is your own account.'
    if (user.role === 'ADMIN') return 'Administrator accounts are changed from the server command line.'
    return null
  }

  return (
    <div className="space-y-6">
      <PageHeader eyebrow="Administration" title="Users" description="Every account on this Bizlytics server." />

      <form onSubmit={submitSearch} className="flex flex-col gap-2 sm:flex-row" role="search">
        <label htmlFor="user-search" className="sr-only">
          Search users
        </label>
        <input
          id="user-search"
          type="search"
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
          maxLength={100}
          placeholder="Search by name, email or business"
          className="h-10 min-w-0 flex-1 glass rounded-lg border border-muted/25 px-3.5 text-sm placeholder:text-muted sm:max-w-sm"
        />
        <Button type="submit" variant="secondary" icon={<Search className="size-4" />}>
          Search
        </Button>
        {search && (
          <Button
            variant="ghost"
            onClick={() => {
              setDraft('')
              setParams({})
            }}
          >
            Clear
          </Button>
        )}
      </form>

      {notice && (
        <Alert tone={notice.tone} onDismiss={() => setNotice(null)}>
          {notice.text}
        </Alert>
      )}
      {users.loading && !users.data && <PageLoader label="Loading users…" />}
      {users.error && <Alert tone="error">{users.error.message}</Alert>}

      {viewing !== null && <UserDetail key={viewing} userId={viewing} onClose={() => setViewing(null)} />}

      {users.data && (
        <Card className="overflow-hidden">
          <DataTable<AdminUser>
            caption="Users"
            rows={users.data.items}
            rowKey={(user) => user.id}
            empty={
              <div className="flex items-center gap-2 px-5 py-6 text-sm text-muted">
                <Users className="size-4" /> {search ? `No users match “${search}”.` : 'No users yet.'}
              </div>
            }
            columns={[
              {
                key: 'name',
                header: 'Name',
                render: (user) => (
                  <span className="font-medium whitespace-nowrap">
                    {user.full_name}
                    {user.role === 'ADMIN' && (
                      <Badge tone="info" className="ml-2">
                        Admin
                      </Badge>
                    )}
                  </span>
                ),
              },
              { key: 'email', header: 'Email', className: 'text-muted', render: (user) => user.email },
              { key: 'business', header: 'Business', className: 'text-muted', render: (user) => user.business_name ?? '—' },
              {
                key: 'status',
                header: 'Status',
                render: (user) => <Badge tone={user.is_active ? 'success' : 'error'}>{user.is_active ? 'Active' : 'Disabled'}</Badge>,
              },
              { key: 'joined', header: 'Joined Date', className: 'whitespace-nowrap text-muted', render: (user) => formatDateTime(user.created_at) },
              { key: 'sync', header: 'Last Sync', className: 'whitespace-nowrap text-muted', render: (user) => formatRelative(user.last_sync_at) },
              {
                key: 'actions',
                header: 'Actions',
                render: (user) => {
                  const reason = protectedReason(user)
                  if (confirmDelete === user.id) {
                    return (
                      <div className="flex flex-wrap items-center gap-2">
                        <Button
                          size="sm"
                          variant="danger"
                          loading={busy === user.id}
                          onClick={() => act(user, () => adminService.remove(user.id), `${user.full_name}’s account and all of its data were deleted.`)}
                        >
                          Delete account and all its data
                        </Button>
                        <Button size="sm" variant="ghost" disabled={busy === user.id} onClick={() => setConfirmDelete(null)}>
                          Cancel
                        </Button>
                      </div>
                    )
                  }
                  return (
                    <div className="flex flex-wrap items-center gap-1">
                      <Button size="sm" variant="ghost" icon={<Eye className="size-4" />} onClick={() => setViewing(user.id)} aria-label={`View ${user.full_name}`}>
                        View
                      </Button>
                      <Button
                        size="sm"
                        variant="ghost"
                        disabled={reason !== null}
                        title={reason ?? undefined}
                        loading={busy === user.id}
                        icon={user.is_active ? <UserX className="size-4" /> : <UserCheck className="size-4" />}
                        aria-label={`${user.is_active ? 'Disable' : 'Enable'} ${user.full_name}`}
                        onClick={() =>
                          act(
                            user,
                            () => adminService.setActive(user.id, !user.is_active),
                            user.is_active
                              ? `${user.full_name} was disabled: they are signed out and their sheets are no longer synchronised.`
                              : `${user.full_name} can sign in again.`,
                          )
                        }
                      >
                        {user.is_active ? 'Disable' : 'Enable'}
                      </Button>
                      <Button
                        size="sm"
                        variant="ghost"
                        disabled={reason !== null}
                        title={reason ?? undefined}
                        icon={<Trash2 className="size-4" />}
                        aria-label={`Delete ${user.full_name}`}
                        onClick={() => setConfirmDelete(user.id)}
                      >
                        Delete
                      </Button>
                    </div>
                  )
                },
              },
            ]}
          />
          <Pagination page={users.data.page} pageSize={ADMIN_PAGE_SIZE} total={users.data.total} noun="users" onPage={(next) => goTo({ page: next })} />
        </Card>
      )}
    </div>
  )
}
