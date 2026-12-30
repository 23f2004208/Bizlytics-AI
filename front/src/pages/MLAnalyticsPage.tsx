import { Lock, Plug, SlidersHorizontal } from 'lucide-react'
import { useSearchParams } from 'react-router'
import { AnomalyPanel } from '../components/ml/AnomalyPanel'
import { BasketPanel } from '../components/ml/BasketPanel'
import { ForecastPanel } from '../components/ml/ForecastPanel'
import { ProductPanel } from '../components/ml/ProductPanel'
import { SegmentationPanel } from '../components/ml/SegmentationPanel'
import { PageHeader } from '../components/ui/Brand'
import { ButtonLink } from '../components/ui/Button'
import { Card, CardBody, CardHeader } from '../components/ui/Card'
import { Alert, EmptyState } from '../components/ui/Feedback'
import { Skeleton, Tabs } from '../components/ui/Layout'
import { useSession } from '../hooks/useAuth'
import { useResource } from '../hooks/useResource'
import { analyticsService, dataSourceService } from '../services/bizlyticsApi'
import type { MlModule, MlModuleKey } from '../types/api'

export function MLAnalyticsPage() {
  const session = useSession()
  const [params, setParams] = useSearchParams()
  const requested = Number(params.get('source')) || null

  const sources = useResource((signal) => dataSourceService.list(signal), 'sources')
  // Capability detection decides which modules exist for this dataset — and with which models.
  const capabilities = useResource((signal) => analyticsService.capabilities(requested, signal), `ml-capabilities:${requested}`)

  const dataset = capabilities.data?.dataset ?? null
  const sourceId = dataset?.data_source_id ?? null
  const version = dataset?.processed_at ?? 'unprocessed'
  const modules = capabilities.data?.modules ?? []
  const available = modules.filter((module) => module.available)
  const unavailable = modules.filter((module) => !module.available)

  const requestedTab = params.get('tab')
  const active: MlModule | undefined = available.find((module) => module.key === requestedTab) ?? available[0]
  const productId = Number(params.get('product')) || null

  function update(changes: Record<string, string | null>) {
    const next = new URLSearchParams(params)
    for (const [name, value] of Object.entries(changes)) {
      if (value === null) next.delete(name)
      else next.set(name, value)
    }
    setParams(next)
  }

  const analysedSources = (sources.data ?? []).filter((source) =>
    ['COMPLETED', 'NEEDS_MAPPING'].includes(source.latest_import?.processing_status ?? ''),
  )

  const header = (
    <PageHeader
      eyebrow={`${session.business?.business_name ?? 'Bizlytics'} · ML Analytics`}
      title="What patterns can we discover, and what might happen?"
      description={
        dataset
          ? `${dataset.spreadsheet_name} · ${dataset.sheet_name} — each analysis runs only when this sheet can support it, with the simplest model that does the job.`
          : 'Forecasts, anomalies, product trends, baskets and customer segments from your sales data.'
      }
    />
  )

  if (capabilities.error?.code === 'NO_DATASET') {
    return (
      <div>
        {header}
        <Card>
          <EmptyState
            icon={<Plug className="size-6" />}
            title="No sales data analysed yet"
            description="Connect a Google Sheet and import it — the analyses that fit your data appear here."
            action={<ButtonLink to="/onboarding">Connect your sales data</ButtonLink>}
          />
        </Card>
      </div>
    )
  }

  return (
    <div className="space-y-6">
      {header}

      {analysedSources.length > 1 && (
        <div className="flex flex-wrap items-center gap-3">
          <label htmlFor="ml-source" className="text-sm font-medium">
            Data source
          </label>
          <select
            id="ml-source"
            value={sourceId ?? requested ?? ''}
            onChange={(event) => setParams(event.target.value ? { source: event.target.value } : {})}
            className="glass rounded-lg border border-muted/25 px-3 py-2 text-sm"
          >
            {analysedSources.map((source) => (
              <option key={source.id} value={source.id}>
                {source.spreadsheet_name} · {source.sheet_name}
              </option>
            ))}
          </select>
        </div>
      )}

      {capabilities.loading && (
        <div className="space-y-4" aria-busy="true" aria-label="Loading ML analytics">
          <Skeleton className="h-10 w-full" />
          <Skeleton className="h-72 w-full" />
        </div>
      )}
      {capabilities.error && (
        <Alert tone="error" action={<button className="text-sm font-medium underline" onClick={capabilities.reload}>Try again</button>}>
          {capabilities.error.message}
        </Alert>
      )}

      {dataset?.processing_status === 'NEEDS_MAPPING' && (
        <Alert
          tone="warning"
          title="Map your columns first"
          action={
            <ButtonLink to={`/data/${dataset.data_source_id}?tab=overview&mapping=1`} size="sm" icon={<SlidersHorizontal className="size-4" />}>
              Map columns
            </ButtonLink>
          }
        >
          Bizlytics couldn’t find a date and a sales amount column, so there are no sales records to analyse yet.
        </Alert>
      )}

      {capabilities.data && sourceId !== null && (
        <>
          {active ? (
            <>
              <Tabs<MlModuleKey>
                label="ML analyses available for this dataset"
                active={active.key}
                onChange={(key) => update({ tab: key, product: null })}
                tabs={available.map((module) => ({ id: module.key, label: module.label }))}
              />
              <div role="tabpanel" aria-label={active.label} className="space-y-6">
                <p className="text-sm text-muted">{active.description}</p>
                {active.key === 'forecast' && (
                  <ForecastPanel
                    // A product forecast is a different result with its own options.
                    key={`forecast-${sourceId}-${productId ?? 'total'}`}
                    sourceId={sourceId}
                    version={version}
                    module={active}
                    productId={productId}
                    onShowTotal={() => update({ product: null })}
                  />
                )}
                {active.key === 'anomalies' && <AnomalyPanel key={sourceId} sourceId={sourceId} version={version} module={active} />}
                {active.key === 'products' && (
                  <ProductPanel
                    sourceId={sourceId}
                    version={version}
                    onForecast={(id) => update({ tab: 'forecast', product: String(id) })}
                  />
                )}
                {active.key === 'market_basket' && <BasketPanel key={sourceId} sourceId={sourceId} version={version} />}
                {active.key === 'customer_segmentation' && <SegmentationPanel sourceId={sourceId} version={version} />}
              </div>
            </>
          ) : (
            dataset?.processing_status !== 'NEEDS_MAPPING' && (
              <Alert tone="info" title="No ML analysis fits this dataset yet">
                The reasons are listed below; they tell you what the sheet would need.
              </Alert>
            )
          )}

          {unavailable.length > 0 && (
            <Card>
              <CardHeader
                title="Not available for this dataset"
                description="These analyses need columns or history this sheet doesn’t have. Nothing is estimated in their place."
              />
              <CardBody>
                <ul className="space-y-3">
                  {unavailable.map((module) => (
                    <li key={module.key} className="flex items-start gap-2.5 text-sm">
                      <Lock className="mt-0.5 size-4 shrink-0 text-muted" aria-hidden />
                      <span>
                        <span className="font-medium">{module.label}</span>
                        <span className="block text-muted">{module.reason}</span>
                      </span>
                    </li>
                  ))}
                </ul>
              </CardBody>
            </Card>
          )}
        </>
      )}
    </div>
  )
}
