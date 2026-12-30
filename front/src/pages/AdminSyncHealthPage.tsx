import { CircleCheck } from 'lucide-react'
import { useSearchParams } from 'react-router'
import { Pagination } from '../components/admin/Pagination'
import { PageHeader } from '../components/ui/Brand'
import { Card } from '../components/ui/Card'
import { Alert, Badge, PageLoader } from '../components/ui/Feedback'
import { DataTable } from '../components/ui/Layout'
import { useResource } from '../hooks/useResource'
import { ADMIN_PAGE_SIZE, adminService } from '../services/bizlyticsApi'
import type { SyncHealthRow, SyncStatus } from '../types/api'
import { formatDateTime, formatRelative } from '../utils/format'
import { sourceStatus } from '../utils/sync'

const FILTERS: { value: SyncStatus | ''; label: string }[] = [
  { value: '', label: 'All data sources' },
  { value: 'FAILED', label: 'Failed' },
  { value: 'SYNCING', label: 'Syncing now' },
  { value: 'SUCCESS', label: 'Synchronised' },
  { value: 'CONNECTED', label: 'Connected, not synchronised yet' },
]
const STATUSES = new Set<string>(['FAILED', 'SYNCING', 'SUCCESS', 'CONNECTED'])

export function AdminSyncHealthPage() {
  const [params, setParams] = useSearchParams()
  const requested = params.get('status') ?? ''
  const status = (STATUSES.has(requested) ? requested : '') as SyncStatus | ''
  const page = Math.max(1, Number(params.get('page')) || 1)
  const health = useResource(
    (signal) => adminService.syncHealth({ status: status || null, page }, signal),
    `admin-sync:${status}:${page}`,
    { keepPrevious: true },
  )

  function goTo(next: { status?: string; page?: number }) {
    const query: Record<string, string> = {}
    const chosen = next.status ?? status
    if (chosen) query.status = chosen
    if ((next.page ?? 1) > 1) query.page = String(next.page)
    setParams(query)
  }

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Administration"
        title="Sync Health"
        description="Every connected sheet, with the state of its last synchronisation. Problems are listed first."
      />

      <div className="flex flex-wrap items-center gap-3">
        <label htmlFor="sync-status" className="text-sm font-medium">
          Show
        </label>
        <select
          id="sync-status"
          value={status}
          onChange={(event) => goTo({ status: event.target.value, page: 1 })}
          className="glass rounded-lg border border-muted/25 px-3 py-2 text-sm"
        >
          {FILTERS.map((filter) => (
            <option key={filter.value} value={filter.value}>
              {filter.label}
            </option>
          ))}
        </select>
      </div>

      {health.loading && !health.data && <PageLoader label="Loading sync health…" />}
      {health.error && <Alert tone="error">{health.error.message}</Alert>}

      {health.data && (
        <Card className="overflow-hidden">
          <DataTable<SyncHealthRow>
            caption="Sync health by data source"
            rows={health.data.items}
            rowKey={(row) => row.data_source_id}
            empty={
              <div className="flex items-center gap-2 px-5 py-6 text-sm text-muted">
                <CircleCheck className="size-4" />
                {status === 'FAILED' ? 'No data source is failing to synchronise.' : 'No data sources match.'}
              </div>
            }
            columns={[
              {
                key: 'user',
                header: 'User',
                render: (row) => (
                  <span>
                    <span className="font-medium whitespace-nowrap">{row.user_name}</span>
                    <span className="block text-xs text-muted">
                      {row.user_email} · {row.business_name}
                    </span>
                  </span>
                ),
              },
              { key: 'source', header: 'Data Source', render: (row) => `${row.spreadsheet_name} · ${row.sheet_name}` },
              {
                key: 'sync',
                header: 'Last Sync',
                className: 'whitespace-nowrap text-muted',
                render: (row) => <span title={formatDateTime(row.last_sync_at)}>{formatRelative(row.last_sync_at)}</span>,
              },
              {
                key: 'status',
                header: 'Status',
                render: (row) => {
                  const shown = sourceStatus(row.connection_status, row.status)
                  return (
                    <span className="flex flex-wrap items-center gap-2">
                      <Badge tone={shown.tone}>{shown.label}</Badge>
                      {row.consecutive_failures > 1 && (
                        <span className="text-xs text-muted">{row.consecutive_failures} in a row</span>
                      )}
                    </span>
                  )
                },
              },
              { key: 'error', header: 'Error', className: 'min-w-56 text-muted', render: (row) => row.error ?? '—' },
            ]}
          />
          <Pagination page={health.data.page} pageSize={ADMIN_PAGE_SIZE} total={health.data.total} noun="data sources" onPage={(next) => goTo({ page: next })} />
        </Card>
      )}
    </div>
  )
}
