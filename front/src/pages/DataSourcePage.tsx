import { ChartColumn, DatabaseZap, ExternalLink, Layers, SlidersHorizontal, Sparkles } from 'lucide-react'
import { useState } from 'react'
import { useParams, useSearchParams } from 'react-router'
import { CapabilitiesPanel, DetectedAttributes, MappingEditor, QualitySummary } from '../components/analytics/DatasetPanels'
import { ColumnTypeLabel, DatasetPreview } from '../components/onboarding/DatasetPreview'
import { ConnectedSource } from '../components/sync/ConnectedSource'
import { PageHeader } from '../components/ui/Brand'
import { Button, ButtonAnchor, ButtonLink } from '../components/ui/Button'
import { Card, CardBody, CardHeader } from '../components/ui/Card'
import { Alert, Badge, EmptyState, PageLoader, Spinner } from '../components/ui/Feedback'
import { DataTable, Skeleton, Tabs } from '../components/ui/Layout'
import { useAuth } from '../hooks/useAuth'
import { useResource } from '../hooks/useResource'
import { useSync } from '../hooks/useSync'
import { errorMessage } from '../services/apiClient'
import { analyticsService, dataSourceService, datasetService } from '../services/bizlyticsApi'
import type { ColumnProfileDetail, ProcessingSummary, RejectedRow } from '../types/api'
import { formatCell, formatDay, formatNumber, formatPercent } from '../utils/format'
import { PROVIDER_LABELS } from '../utils/sync'

type Tab = 'overview' | 'columns' | 'rejected' | 'raw'
const TABS: Tab[] = ['overview', 'columns', 'rejected', 'raw']

const FIELD_LABELS: Record<string, string> = {
  date: 'Date',
  sales_amount: 'Sales Amount',
  transaction_id: 'Transaction ID',
  product: 'Product',
  category: 'Category',
  quantity: 'Quantity',
  unit_price: 'Unit Price',
  customer_id: 'Customer ID',
  discount: 'Discount',
  location: 'Location',
}

function ProcessingNotice({ summary }: { summary: ProcessingSummary }) {
  if (summary.status === 'COMPLETED') {
    return (
      <Alert tone="success" title="Connected Successfully">
        {formatNumber(summary.rows_accepted)} of {formatNumber(summary.rows_received)} rows became sales records
        {summary.rows_rejected > 0 && ` (${formatNumber(summary.rows_rejected)} set aside — see below)`}.
        {summary.dropped_overrides.length > 0 &&
          ` Saved column choices for ${summary.dropped_overrides.join(', ')} were reset because those columns are no longer in the sheet.`}
      </Alert>
    )
  }
  if (summary.status === 'NEEDS_MAPPING') {
    return (
      <Alert tone="warning" title="Imported — columns need mapping">
        {summary.missing_fields.join(' and ')} could not be detected. Choose the right columns below to see analytics.
      </Alert>
    )
  }
  return <Alert tone="error" title="Imported, but the analysis failed">{summary.error}</Alert>
}

export function DataSourcePage() {
  const params = useParams()
  const id = Number(params.dataSourceId)
  const validId = Number.isInteger(id) && id > 0
  const [search, setSearch] = useSearchParams()
  const tabParam = search.get('tab') as Tab | null
  const tab: Tab = tabParam && TABS.includes(tabParam) ? tabParam : 'overview'
  const { refresh } = useAuth()

  const source = useResource((signal) => dataSourceService.get(id, signal), validId ? `source:${id}` : null)
  const status = source.data?.latest_import?.processing_status ?? null
  const analysed = status === 'COMPLETED' || status === 'NEEDS_MAPPING'
  const version = source.data?.latest_import?.processed_at ?? 'none'
  const quality = useResource((signal) => datasetService.quality(id, signal), analysed ? `quality:${id}:${version}` : null)
  const capabilities = useResource(
    (signal) => analyticsService.capabilities(id, signal),
    analysed ? `caps:${id}:${version}` : null,
  )
  const profile = useResource(
    (signal) => datasetService.profile(id, signal),
    analysed && tab === 'columns' ? `profile:${id}:${version}` : null,
  )
  const rejected = useResource(
    (signal) => datasetService.rejectedRows(id, signal),
    analysed && tab === 'rejected' ? `rejected:${id}:${version}` : null,
  )
  const preview = useResource(
    (signal) => dataSourceService.preview(id, signal),
    validId && tab === 'raw' ? `preview:${id}:${version}` : null,
  )

  const [editingMapping, setEditingMapping] = useState(search.get('mapping') === '1')
  const mapping = useResource((signal) => datasetService.mapping(id, signal), editingMapping && analysed ? `mapping:${id}:${version}` : null)
  const [busy, setBusy] = useState<'import' | 'process' | null>(null)
  const [actionError, setActionError] = useState<string | null>(null)
  const [lastProcessing, setLastProcessing] = useState<ProcessingSummary | null>(null)
  // When a sync ends, reload the source: a changed sheet has a new import, and everything keyed on it follows.
  const sync = useSync(validId ? id : null, {
    onFinished: () => {
      setLastProcessing(null)
      source.reload()
      void refresh()
    },
  })

  function selectTab(next: Tab) {
    const nextParams = new URLSearchParams(search)
    nextParams.set('tab', next)
    nextParams.delete('mapping')
    setSearch(nextParams, { replace: true })
  }

  async function reimport() {
    setBusy('import')
    setActionError(null)
    try {
      const result = await dataSourceService.runImport(id)
      setLastProcessing(result.processing)
      source.reload()
      sync.reload()
      void refresh()
    } catch (error) {
      setActionError(errorMessage(error))
      source.reload()
    } finally {
      setBusy(null)
    }
  }

  async function analyse() {
    setBusy('process')
    setActionError(null)
    try {
      setLastProcessing(await datasetService.process(id))
      source.reload()
      void refresh()
    } catch (error) {
      setActionError(errorMessage(error))
    } finally {
      setBusy(null)
    }
  }

  if (!validId || source.error?.status === 404) {
    return (
      <div className="mx-auto max-w-md">
        <Card>
          <EmptyState
            icon={<DatabaseZap className="size-6" />}
            title="Data source not found"
            description="It may have been removed, or it belongs to a different account."
            action={<ButtonLink to="/workspace">Back to data sources</ButtonLink>}
          />
        </Card>
      </div>
    )
  }
  if (source.loading && !source.data) return <PageLoader label="Loading data source…" />
  if (source.error || !source.data) {
    return <Alert tone="error">{source.error?.message ?? 'This data source could not be loaded.'}</Alert>
  }

  const data = source.data
  const latest = data.latest_import
  const justImported = search.get('imported') === '1'

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Data source"
        title={data.spreadsheet_name}
        description={`${data.provider === 'FILE_UPLOAD' ? 'File' : 'Sheet'} “${data.sheet_name}” · ${PROVIDER_LABELS[data.provider]}`}
        actions={
          <>
            <ButtonLink to="/workspace" variant="ghost" icon={<Layers className="size-4" />}>
              All data sources
            </ButtonLink>
            {data.spreadsheet_url && (
              <ButtonAnchor href={data.spreadsheet_url} icon={<ExternalLink className="size-4" />}>
                Open in Google Sheets
              </ButtonAnchor>
            )}
            {status === 'COMPLETED' && (
              <ButtonLink to={`/dashboard?source=${data.id}`} icon={<ChartColumn className="size-4" />}>
                Dashboard
              </ButtonLink>
            )}
          </>
        }
      />

      {actionError && <Alert tone="error">{actionError}</Alert>}
      {lastProcessing ? (
        <ProcessingNotice summary={lastProcessing} />
      ) : (
        justImported &&
        status === 'COMPLETED' && (
          <Alert tone="success" title="Connected Successfully" onDismiss={() => setSearch({}, { replace: true })}>
            Your data was imported, cleaned and analysed.
          </Alert>
        )
      )}
      {latest?.status === 'SUCCEEDED' && status === null && (
        <Alert
          tone="info"
          title="This import hasn’t been analysed yet"
          action={
            <Button size="sm" onClick={analyse} loading={busy === 'process'} icon={<Sparkles className="size-4" />}>
              Analyse now
            </Button>
          }
        >
          It was imported before data profiling was available. Analysing it uses the stored copy — nothing is read again.
        </Alert>
      )}
      {status === 'FAILED' && (
        <Alert tone="error" title="The analysis failed" action={<Button size="sm" variant="secondary" onClick={analyse} loading={busy === 'process'}>Try again</Button>}>
          {latest?.processing_error}
        </Alert>
      )}
      {latest?.status === 'FAILED' && <Alert tone="error" title="The last import failed">{latest.error_message}</Alert>}

      <ConnectedSource
        source={data}
        sync={sync}
        healthScore={quality.data?.health_score ?? null}
        onChanged={() => {
          source.reload()
          void refresh()
        }}
      />

      <Tabs<Tab>
        label="Data source sections"
        active={tab}
        onChange={selectTab}
        tabs={[
          { id: 'overview', label: 'Overview' },
          { id: 'columns', label: 'Columns' },
          {
            id: 'rejected',
            label: 'Set-aside rows',
            badge: quality.data && quality.data.rows_rejected > 0 ? <Badge tone="warning">{formatNumber(quality.data.rows_rejected)}</Badge> : undefined,
          },
          { id: 'raw', label: 'Raw data' },
        ]}
      />

      <div role="tabpanel" aria-label={tab} className="space-y-6">
        {tab === 'overview' && (
          <>
            {!analysed && latest?.status !== 'SUCCEEDED' && (
              <Card>
                <EmptyState icon={<DatabaseZap className="size-6" />} title="No data imported yet" description="Run an import to read and analyse this sheet." action={<Button onClick={reimport} loading={busy === 'import'}>Import now</Button>} />
              </Card>
            )}
            {status === 'NEEDS_MAPPING' && !editingMapping && (
              <Alert tone="warning" title="Map your columns" action={<Button size="sm" onClick={() => setEditingMapping(true)} icon={<SlidersHorizontal className="size-4" />}>Map columns</Button>}>
                Bizlytics needs a date column and a sales amount column (or quantity and unit price) to build analytics.
              </Alert>
            )}
            {analysed && (quality.loading || capabilities.loading) && <Skeleton className="h-48 w-full" />}
            {quality.data && <QualitySummary report={quality.data} />}
            {editingMapping && mapping.loading && <Spinner label="Loading columns…" />}
            {editingMapping && mapping.data && (
              <MappingEditor
                dataSourceId={id}
                mapping={mapping.data}
                onCancel={() => setEditingMapping(false)}
                onSaved={() => {
                  setEditingMapping(false)
                  setLastProcessing(null)
                  source.reload()
                  void refresh()
                }}
              />
            )}
            {capabilities.data && !editingMapping && (
              <DetectedAttributes fields={capabilities.data.detected_fields} onEdit={() => setEditingMapping(true)} />
            )}
            {capabilities.data && <CapabilitiesPanel capabilities={capabilities.data.capabilities} />}
          </>
        )}

        {tab === 'columns' && (
          <Card className="overflow-hidden">
            <CardHeader
              title="Column profile"
              description={
                profile.data?.date_parsing
                  ? `Dates read ${profile.data.date_parsing.order === 'dmy' ? 'day-first' : 'month-first'} (${
                      { data: 'proven by the values', locale: `from the sheet locale ${profile.data.locale}`, default: 'by default — ambiguous' }[profile.data.date_parsing.source]
                    })${profile.data.currency ? ` · amounts in ${profile.data.currency}` : ''}`
                  : 'Types, completeness and the role each column plays.'
              }
            />
            {!analysed && <CardBody className="text-sm text-muted">Analyse this import to see its column profile.</CardBody>}
            {profile.loading && <CardBody><Skeleton className="h-40 w-full" /></CardBody>}
            {profile.data && (
              <DataTable<ColumnProfileDetail>
                caption="Column profile"
                rows={profile.data.columns}
                rowKey={(column) => column.index}
                columns={[
                  { key: 'name', header: 'Column', render: (c) => <span className="font-medium">{c.name}</span> },
                  { key: 'type', header: 'Type', render: (c) => <ColumnTypeLabel type={c.inferred_type} /> },
                  {
                    key: 'role',
                    header: 'Used as',
                    render: (c) => {
                      const used = profile.data?.mapping.find((m) => m.column === c.name && m.method !== 'none')
                      return used ? <Badge tone="success">{used.label}</Badge> : <span className="text-muted">—</span>
                    },
                  },
                  { key: 'filled', header: 'Filled', align: 'right', render: (c) => formatPercent(1 - c.missing_pct / 100) },
                  { key: 'unique', header: 'Unique', align: 'right', render: (c) => formatNumber(c.unique) },
                  {
                    key: 'detail',
                    header: 'Details',
                    className: 'text-xs text-muted',
                    render: (c) =>
                      c.date_range
                        ? `${formatDay(c.date_range.min)} – ${formatDay(c.date_range.max)}`
                        : c.numeric_stats
                          ? `min ${formatNumber(c.numeric_stats.min)} · max ${formatNumber(c.numeric_stats.max)} · avg ${formatNumber(c.numeric_stats.mean)}`
                          : c.top_values.length
                            ? c.top_values.slice(0, 3).map((t) => t.value).join(', ')
                            : c.sample_values.slice(0, 3).map(formatCell).join(', '),
                  },
                ]}
              />
            )}
          </Card>
        )}

        {tab === 'rejected' && (
          <Card className="overflow-hidden">
            <CardHeader
              title="Set-aside rows"
              description="Rows that couldn’t become sales records. They are kept here — and untouched in your sheet — so nothing is lost."
            />
            {!analysed && <CardBody className="text-sm text-muted">Analyse this import first.</CardBody>}
            {rejected.loading && <CardBody><Skeleton className="h-32 w-full" /></CardBody>}
            {rejected.data && (
              <DataTable<RejectedRow>
                caption="Rows set aside during cleaning"
                rows={rejected.data.items}
                rowKey={(row) => row.row_number}
                empty={<CardBody className="text-sm text-muted">No rows were set aside. Every row is a valid sales record.</CardBody>}
                columns={[
                  { key: 'row', header: 'Sheet row', align: 'right', render: (row) => row.row_number },
                  {
                    key: 'reason',
                    header: 'Why',
                    render: (row) => (
                      <ul className="space-y-0.5">
                        {row.reasons.map((reason) => (
                          <li key={reason.code + reason.message}>
                            {reason.message}
                            {reason.field && <span className="text-muted"> · {FIELD_LABELS[reason.field] ?? reason.field}</span>}
                          </li>
                        ))}
                      </ul>
                    ),
                  },
                  {
                    key: 'values',
                    header: 'Values in the sheet',
                    className: 'text-xs text-muted',
                    render: (row) => row.values.map((value) => (value === null ? '∅' : formatCell(value))).join(' | '),
                  },
                ]}
              />
            )}
            {rejected.data && rejected.data.total > rejected.data.items.length && (
              <CardBody className="text-xs text-muted">
                Showing the first {rejected.data.items.length} of {formatNumber(rejected.data.total)} rows.
              </CardBody>
            )}
          </Card>
        )}

        {tab === 'raw' && (
          <>
            {preview.loading && <Skeleton className="h-64 w-full" />}
            {preview.error && preview.error.code !== 'NO_IMPORT_YET' && <Alert tone="error">{preview.error.message}</Alert>}
            {preview.error?.code === 'NO_IMPORT_YET' && (
              <Card>
                <EmptyState icon={<DatabaseZap className="size-6" />} title="No data imported yet" action={<Button onClick={reimport} loading={busy === 'import'}>Import now</Button>} />
              </Card>
            )}
            {preview.data && <DatasetPreview preview={preview.data} />}
          </>
        )}
      </div>
    </div>
  )
}
