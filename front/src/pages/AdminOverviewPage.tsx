import { Activity, Users } from 'lucide-react'
import { StatTile } from '../components/analytics/StatTile'
import { PageHeader } from '../components/ui/Brand'
import { ButtonLink } from '../components/ui/Button'
import { Card, CardBody } from '../components/ui/Card'
import { Alert } from '../components/ui/Feedback'
import { Skeleton } from '../components/ui/Layout'
import { useResource } from '../hooks/useResource'
import { adminService } from '../services/bizlyticsApi'
import { formatNumber } from '../utils/format'
import { describeAutoSync } from '../utils/sync'

export function AdminOverviewPage() {
  const overview = useResource((signal) => adminService.overview(signal), 'admin-overview')
  const data = overview.data

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Administration"
        title="Overview"
        description="Accounts and the health of sheet synchronisation. Business sales data is not shown here."
      />
      {overview.loading && (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4" aria-busy="true" aria-label="Loading overview">
          {[0, 1, 2, 3].map((i) => (
            <Skeleton key={i} className="h-28" />
          ))}
        </div>
      )}
      {overview.error && (
        <Alert tone="error" action={<button className="text-sm font-medium underline" onClick={overview.reload}>Try again</button>}>
          {overview.error.message}
        </Alert>
      )}
      {data && (
        <>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <StatTile label="Total users" value={formatNumber(data.total_users)} />
            <StatTile
              label="Active users"
              value={formatNumber(data.active_users)}
              hint={data.disabled_users ? `${formatNumber(data.disabled_users)} disabled` : 'No disabled accounts'}
            />
            <StatTile
              label="Connected sheets"
              value={formatNumber(data.connected_sheets)}
              hint={`of ${formatNumber(data.data_sources)} data ${data.data_sources === 1 ? 'source' : 'sources'}`}
            />
            <StatTile
              label="Sync failures"
              value={formatNumber(data.sync_failures)}
              hint={
                data.sync_failures
                  ? `${formatNumber(data.failed_syncs_24h)} failed ${data.failed_syncs_24h === 1 ? 'attempt' : 'attempts'} in the last 24 hours`
                  : 'Every data source synchronised at its last attempt'
              }
            />
          </div>

          <Card>
            <CardBody className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
              <div className="text-sm">
                <p className="font-medium">Background synchronisation</p>
                <p className="mt-1 text-muted">
                  {data.auto_sync.enabled
                    ? describeAutoSync(true, data.auto_sync.interval_minutes).replace('Checked', 'Every connected sheet is checked')
                    : 'Scheduled synchronisation is switched off on this server; users can still sync manually.'}
                  {data.syncing_now > 0 && ` ${formatNumber(data.syncing_now)} syncing right now.`}
                </p>
              </div>
              <div className="flex shrink-0 flex-wrap gap-2">
                <ButtonLink to="/admin/users" variant="secondary" size="sm" icon={<Users className="size-4" />}>
                  Users
                </ButtonLink>
                <ButtonLink
                  to={data.sync_failures ? '/admin/sync?status=FAILED' : '/admin/sync'}
                  variant="secondary"
                  size="sm"
                  icon={<Activity className="size-4" />}
                >
                  Sync Health
                </ButtonLink>
              </div>
            </CardBody>
          </Card>
        </>
      )}
    </div>
  )
}
