import { BrainCircuit, ChartLine, ExternalLink, FileSpreadsheet, Plug, Plus, Table2 } from 'lucide-react'
import { PageHeader } from '../components/ui/Brand'
import { ButtonAnchor, ButtonLink } from '../components/ui/Button'
import { Card, CardBody, CardHeader } from '../components/ui/Card'
import { Alert, Badge, EmptyState, ImportStatusBadge, Spinner } from '../components/ui/Feedback'
import { useSession } from '../hooks/useAuth'
import { useResource } from '../hooks/useResource'
import { dataSourceService } from '../services/bizlyticsApi'
import { formatNumber, formatRelative } from '../utils/format'
import { sourceStatus } from '../utils/sync'

export function WorkspacePage() {
  const session = useSession()
  const sources = useResource((signal) => dataSourceService.list(signal), 'sources')
  const firstName = session.user.full_name.split(' ')[0]

  return (
    <div className="space-y-8">
      <PageHeader
        eyebrow={session.business?.business_name ?? 'Workspace'}
        title={`Welcome, ${firstName}`}
        description="Your connected sales data. Each sheet is kept in sync and analysed on its own."
        actions={
          <ButtonLink to="/onboarding/source" variant="secondary" icon={<Plus className="size-4" />}>
            Add data source
          </ButtonLink>
        }
      />

      <Card>
        <CardHeader icon={<FileSpreadsheet className="size-5" />} title="Data sources" />
        {sources.loading && (
          <CardBody>
            <Spinner label="Loading data sources…" />
          </CardBody>
        )}
        {sources.error && (
          <CardBody>
            <Alert tone="error">{sources.error.message}</Alert>
          </CardBody>
        )}
        {sources.data && sources.data.length === 0 && (
          <EmptyState
            icon={<Plug className="size-6" />}
            title="No sales data connected yet"
            description="Connect a Google Sheet to get started."
            action={<ButtonLink to="/onboarding">Connect your sales data</ButtonLink>}
          />
        )}
        {sources.data && sources.data.length > 0 && (
          <ul className="divide-y divide-muted/15">
            {sources.data.map((source) => (
              <li key={source.id} className="flex flex-col gap-4 px-6 py-5 sm:flex-row sm:items-center">
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <p className="truncate font-medium">{source.spreadsheet_name}</p>
                    <span className="text-muted">/</span>
                    <p className="truncate text-muted">{source.sheet_name}</p>
                    <Badge tone={sourceStatus(source.connection_status, source.sync_status).tone}>
                      {sourceStatus(source.connection_status, source.sync_status).label}
                    </Badge>
                    {source.latest_import && source.latest_import.status !== 'SUCCEEDED' && (
                      <ImportStatusBadge status={source.latest_import.status} />
                    )}
                    {source.latest_import?.status === 'SUCCEEDED' && source.latest_import.processing_status !== 'COMPLETED' && (
                      <Badge tone="warning">
                        {source.latest_import.processing_status === 'NEEDS_MAPPING'
                          ? 'Needs column mapping'
                          : source.latest_import.processing_status === 'FAILED'
                            ? 'Analysis failed'
                            : 'Not analysed yet'}
                      </Badge>
                    )}
                  </div>
                  <p className="mt-1 text-sm text-muted">
                    {source.row_count !== null
                      ? `${formatNumber(source.row_count)} rows · ${formatNumber(source.column_count)} columns · synced ${formatRelative(source.last_sync_at)}`
                      : 'Not imported yet'}
                  </p>
                  {source.last_error && <p className="mt-1 text-sm text-danger">{source.last_error}</p>}
                </div>
                <div className="flex shrink-0 gap-2">
                  {source.spreadsheet_url && (
                    <ButtonAnchor href={source.spreadsheet_url} size="sm" icon={<ExternalLink className="size-3.5" />}>
                      Sheet
                    </ButtonAnchor>
                  )}
                  <ButtonLink to={`/data/${source.id}`} size="sm" icon={<Table2 className="size-3.5" />}>
                    View data
                  </ButtonLink>
                </div>
              </li>
            ))}
          </ul>
        )}
      </Card>

      <div className="grid gap-6 md:grid-cols-2">
        {[
          { icon: <ChartLine className="size-5" />, title: 'Machine-learning analytics', text: 'Forecasts, anomalies, product trends, market baskets and customer segments — for whichever your sheet can support.', to: '/ml', action: 'Open ML Analytics' },
          { icon: <BrainCircuit className="size-5" />, title: 'AI insights', text: 'What to consider doing, written from your computed analytics with the evidence shown — and Ask Bizlytics for questions.', to: '/insights', action: 'Open AI Insights' },
        ].map((item) => (
          <Card key={item.title}>
            <CardBody className="flex gap-4">
              <div className="flex size-10 shrink-0 items-center justify-center rounded-xl bg-surface/60 text-muted">
                {item.icon}
              </div>
              <div>
                <p className="font-medium">{item.title}</p>
                <p className="mt-1 text-sm text-muted">{item.text}</p>
                <ButtonLink to={item.to} size="sm" variant="secondary" className="mt-3">
                  {item.action}
                </ButtonLink>
              </div>
            </CardBody>
          </Card>
        ))}
      </div>
    </div>
  )
}
