import { Download, FileSpreadsheet, Plug, SlidersHorizontal } from 'lucide-react'
import { useState } from 'react'
import { Link, useSearchParams } from 'react-router'
import { ChartCard, UnavailableNotice } from '../components/analytics/ChartCard'
import { BreakdownBars, DistributionChart, SalesTrendChart } from '../components/analytics/charts'
import { CapabilitiesPanel, DetectedAttributes } from '../components/analytics/DatasetPanels'
import { StatTile } from '../components/analytics/StatTile'
import { PageHeader } from '../components/ui/Brand'
import { Button, ButtonLink } from '../components/ui/Button'
import { Card } from '../components/ui/Card'
import { Alert, EmptyState } from '../components/ui/Feedback'
import { Skeleton } from '../components/ui/Layout'
import { useSession } from '../hooks/useAuth'
import { useResource } from '../hooks/useResource'
import { analyticsService, dataSourceService } from '../services/bizlyticsApi'
import type { DashboardSummary, Granularity, Metric } from '../types/api'
import { cn, formatCompact, formatDay, formatMoney, formatNumber, formatSignedPercent } from '../utils/format'

const GRANULARITIES: { id: Granularity; label: string }[] = [
  { id: 'auto', label: 'Auto' },
  { id: 'day', label: 'Daily' },
  { id: 'week', label: 'Weekly' },
  { id: 'month', label: 'Monthly' },
]

function growthDelta(metric: Metric) {
  if (!metric.available || metric.value === null) return undefined
  const direction = metric.value > 0 ? 'up' : metric.value < 0 ? 'down' : 'flat'
  return {
    text: `${formatSignedPercent(metric.value)} vs previous ${metric.window_days} days`,
    direction: direction as 'up' | 'down' | 'flat',
    upIsGood: true,
  }
}

function KpiRow({ summary }: { summary: DashboardSummary }) {
  const { metrics, currency } = summary
  const average = metrics.average_transaction_value
  return (
    <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
      {metrics.total_transactions.available ? (
        <StatTile label="Transactions" value={formatNumber(metrics.total_transactions.value)} />
      ) : (
        <StatTile
          label="Sales records"
          value={formatNumber(metrics.sales_records.value)}
          hint="Transaction ID not detected, so rows are counted instead."
        />
      )}
      {average.available ? (
        <StatTile label="Average transaction value" value={formatMoney(average.value, currency)} />
      ) : (
        <StatTile
          label={average.fallback?.label ?? 'Average transaction value'}
          value={average.fallback ? formatMoney(average.fallback.value, currency) : undefined}
          unavailableReason={average.fallback ? null : average.reason}
        />
      )}
      <StatTile
        label="Units sold"
        value={formatCompact(metrics.total_quantity.value)}
        unavailableReason={metrics.total_quantity.available ? null : metrics.total_quantity.reason}
      />
      <StatTile
        label="Customers"
        value={formatNumber(metrics.customer_count.value)}
        unavailableReason={metrics.customer_count.available ? null : metrics.customer_count.reason}
      />
    </div>
  )
}

export function DashboardPage() {
  const session = useSession()
  const [params, setParams] = useSearchParams()
  const requested = Number(params.get('source')) || null
  const [granularity, setGranularity] = useState<Granularity>('auto')

  const sources = useResource((signal) => dataSourceService.list(signal), 'sources')
  const summary = useResource((signal) => analyticsService.summary(requested, signal), `summary:${requested}`)
  const capabilities = useResource((signal) => analyticsService.capabilities(requested, signal), `caps:${requested}`)

  // Every chart uses the dataset the summary resolved, so all numbers agree.
  const sourceId = summary.data?.dataset.data_source_id ?? null
  const flags = capabilities.data?.flags ?? {}
  const key = (name: string) => (sourceId ? `${name}:${sourceId}` : null)

  // Switching granularity keeps the previous chart on screen (dimmed) until the new one arrives.
  const trend = useResource(
    (signal) => analyticsService.salesTrend(sourceId, granularity, signal),
    sourceId ? `trend:${sourceId}:${granularity}` : null,
    { keepPrevious: true },
  )
  const shownTrend = trend.data

  const products = useResource((signal) => analyticsService.breakdown('products', sourceId, signal), key('products'))
  const categories = useResource((signal) => analyticsService.breakdown('categories', sourceId, signal), key('categories'))
  const locations = useResource((signal) => analyticsService.breakdown('locations', sourceId, signal), key('locations'))
  const customers = useResource((signal) => analyticsService.breakdown('customers', sourceId, signal), key('customers'))
  const distribution = useResource((signal) => analyticsService.distribution(sourceId, signal), key('distribution'))

  // The report holds what the page shows, so it waits until every section has settled.
  const [exporting, setExporting] = useState(false)
  const [exportFailed, setExportFailed] = useState(false)
  const reportReady =
    summary.data !== null &&
    ![summary, capabilities, trend, products, categories, locations, customers, distribution].some((section) => section.loading)

  const downloadReport = async () => {
    if (!summary.data) return
    setExporting(true)
    setExportFailed(false)
    const showQuantity = summary.data.metrics.total_quantity.available
    try {
      const { downloadDashboardReport } = await import('../utils/dashboardReport')
      await downloadDashboardReport({
        businessName: session.business?.business_name ?? 'Bizlytics',
        summary: summary.data,
        trend: trend.data,
        trendUnavailableReason:
          capabilities.data && !flags.sales_trends
            ? capabilities.data.capabilities.find((c) => c.key === 'sales_trends')?.reason
            : null,
        breakdowns: [
          ...(flags.product_analysis ? [{ title: 'Top products', entity: 'Product', data: products.data, showQuantity }] : []),
          ...(flags.category_analysis
            ? [{ title: 'Category performance', entity: 'Category', data: categories.data, showQuantity }]
            : []),
          ...(flags.location_analysis ? [{ title: 'Sales by location', entity: 'Location', data: locations.data }] : []),
          { title: 'Customer analytics', entity: 'Customer', data: customers.data },
        ],
        distribution: distribution.data,
      })
    } catch {
      setExportFailed(true)
    } finally {
      setExporting(false)
    }
  }

  const errorCode = summary.error?.code
  const analysedSources = (sources.data ?? []).filter((source) =>
    ['COMPLETED', 'NEEDS_MAPPING'].includes(source.latest_import?.processing_status ?? ''),
  )

  const header = (
    <PageHeader
      eyebrow={`${session.business?.business_name ?? 'Bizlytics'} · Dashboard`}
      title="What happened?"
      description={
        summary.data
          ? `${summary.data.dataset.spreadsheet_name} · ${summary.data.dataset.sheet_name} · ${formatDay(summary.data.date_range.start)} – ${formatDay(summary.data.date_range.end)}`
          : 'Sales performance from your connected Google Sheet.'
      }
      actions={
        summary.data && (
          <Button
            variant="secondary"
            icon={<Download className="size-4" />}
            loading={exporting}
            disabled={!reportReady}
            onClick={() => void downloadReport()}
          >
            Download PDF report
          </Button>
        )
      }
    />
  )

  if (errorCode === 'NO_DATASET') {
    return (
      <div>
        {header}
        <Card>
          <EmptyState
            icon={<Plug className="size-6" />}
            title="No sales data analysed yet"
            description="Connect a Google Sheet and import it — the dashboard builds itself from whatever columns your sheet has."
            action={<ButtonLink to="/onboarding">Connect your sales data</ButtonLink>}
          />
        </Card>
      </div>
    )
  }

  const needsMappingId = errorCode === 'DATASET_NEEDS_MAPPING' ? capabilities.data?.dataset.data_source_id : null

  return (
    <div className="space-y-6">
      {header}
      {exportFailed && <Alert tone="error">The PDF report could not be created. Please try again.</Alert>}

      {/* Filters: one row, above everything they scope. */}
      {analysedSources.length > 1 && (
        <div className="flex flex-wrap items-center gap-3">
          <label htmlFor="dashboard-source" className="text-sm font-medium">
            Data source
          </label>
          <select
            id="dashboard-source"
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

      {needsMappingId !== null && needsMappingId !== undefined && (
        <Alert
          tone="warning"
          title="Map your columns to see analytics"
          action={
            <ButtonLink to={`/data/${needsMappingId}?tab=overview&mapping=1`} size="sm" icon={<SlidersHorizontal className="size-4" />}>
              Map columns
            </ButtonLink>
          }
        >
          {summary.error?.message}
        </Alert>
      )}
      {summary.error && errorCode !== 'DATASET_NEEDS_MAPPING' && (
        <Alert tone="error" action={<button className="text-sm font-medium underline" onClick={summary.reload}>Try again</button>}>
          {summary.error.message}
        </Alert>
      )}

      {summary.loading && (
        <div className="space-y-4" aria-busy="true" aria-label="Loading dashboard">
          <Skeleton className="h-36 w-full" />
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {[0, 1, 2, 3].map((i) => (
              <Skeleton key={i} className="h-28" />
            ))}
          </div>
        </div>
      )}

      {summary.data && (
        <>
          <div className="grid gap-4 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
            <StatTile
              hero
              label="Total revenue"
              value={formatMoney(summary.data.metrics.total_revenue.value, summary.data.currency)}
              delta={growthDelta(summary.data.metrics.revenue_growth)}
              hint={
                summary.data.metrics.revenue_growth.available
                  ? undefined
                  : (summary.data.metrics.revenue_growth.reason ?? undefined)
              }
            />
            <Card className="flex flex-col justify-between gap-4 p-5">
              <div>
                <p className="text-sm font-medium tracking-label text-muted uppercase">Data behind these numbers</p>
                <p className="mt-1 font-mono text-2xl font-semibold tracking-kpi">
                  {formatNumber(summary.data.quality.rows_accepted)} valid records
                </p>
                <p className="mt-1 text-sm text-muted">
                  {summary.data.quality.health_score}% healthy · {formatNumber(summary.data.quality.rows_rejected)} set aside ·{' '}
                  {summary.data.date_range.days_with_sales} days with sales
                </p>
              </div>
              <ButtonLink
                to={`/data/${summary.data.dataset.data_source_id}`}
                variant="secondary"
                size="sm"
                className="self-start"
                icon={<FileSpreadsheet className="size-4" />}
              >
                Data quality & mapping
              </ButtonLink>
            </Card>
          </div>

          <KpiRow summary={summary.data} />

          <ChartCard
            title="Sales trend"
            subtitle={
              shownTrend
                ? `Revenue per ${shownTrend.granularity}${shownTrend.points.length ? ` · ${shownTrend.points.length} periods` : ''}`
                : 'Revenue over time'
            }
            loading={!shownTrend && trend.loading}
            refreshing={trend.stale}
            error={trend.error?.message}
            unavailableReason={capabilities.data && !flags.sales_trends ? capabilities.data.capabilities.find((c) => c.key === 'sales_trends')?.reason : null}
            skeletonHeight="h-72"
            actions={
              <div role="radiogroup" aria-label="Time granularity" className="flex rounded-lg border border-muted/25 p-0.5">
                {GRANULARITIES.map((option) => (
                  <button
                    key={option.id}
                    type="button"
                    role="radio"
                    aria-checked={granularity === option.id}
                    onClick={() => setGranularity(option.id)}
                    className={cn(
                      'rounded-md px-2.5 py-1 text-xs font-medium',
                      granularity === option.id
                        ? 'bg-accent/30 text-ink'
                        : 'text-muted hover:text-ink',
                    )}
                  >
                    {option.label}
                  </button>
                ))}
              </div>
            }
          >
            {(view) => shownTrend && <SalesTrendChart trend={shownTrend} view={view} />}
          </ChartCard>

          <div className="grid gap-6 lg:grid-cols-2">
            {flags.product_analysis && (
              <ChartCard
                title="Top products"
                subtitle={products.data ? `By revenue · top ${products.data.items.length} of ${products.data.total}` : undefined}
                loading={products.loading}
                error={products.error?.message}
              >
                {(view) =>
                  products.data && (
                    <BreakdownBars
                      items={products.data.items}
                      currency={products.data.currency}
                      view={view}
                      entity="product"
                      showQuantity={summary.data?.metrics.total_quantity.available}
                    />
                  )
                }
              </ChartCard>
            )}
            {flags.category_analysis && (
              <ChartCard
                title="Category performance"
                subtitle={categories.data ? `By revenue · ${categories.data.total} categories` : undefined}
                loading={categories.loading}
                error={categories.error?.message}
              >
                {(view) =>
                  categories.data && (
                    <BreakdownBars
                      items={categories.data.items}
                      currency={categories.data.currency}
                      view={view}
                      entity="category"
                      showQuantity={summary.data?.metrics.total_quantity.available}
                    />
                  )
                }
              </ChartCard>
            )}
            {flags.location_analysis && (
              <ChartCard
                title="Sales by location"
                subtitle={locations.data ? `By revenue · ${locations.data.total} locations` : undefined}
                loading={locations.loading}
                error={locations.error?.message}
              >
                {(view) =>
                  locations.data && (
                    <BreakdownBars items={locations.data.items} currency={locations.data.currency} view={view} entity="location" />
                  )
                }
              </ChartCard>
            )}
            <ChartCard
              title="Sales distribution"
              subtitle={
                distribution.data?.available
                  ? `Value of each ${distribution.data.basis === 'transaction' ? 'transaction' : 'sales record'} · median ${formatMoney(distribution.data.median, distribution.data.currency)}`
                  : undefined
              }
              loading={distribution.loading}
              error={distribution.error?.message}
              unavailableReason={distribution.data && !distribution.data.available ? distribution.data.reason : null}
            >
              {(view) => distribution.data && <DistributionChart distribution={distribution.data} view={view} />}
            </ChartCard>
            <ChartCard
              title="Customer analytics"
              subtitle={flags.customer_analytics && customers.data ? `Top customers by revenue · ${customers.data.total} customers` : undefined}
              loading={capabilities.loading || (flags.customer_analytics && customers.loading)}
              error={customers.error?.message}
            >
              {(view) =>
                flags.customer_analytics ? (
                  customers.data && (
                    <BreakdownBars items={customers.data.items} currency={customers.data.currency} view={view} entity="customer" />
                  )
                ) : (
                  <UnavailableNotice
                    reason={
                      capabilities.data?.capabilities.find((c) => c.key === 'customer_analytics')?.reason ??
                      'Customer ID was not detected.'
                    }
                  />
                )
              }
            </ChartCard>
          </div>

          {capabilities.data && (
            <div className="grid gap-6 xl:grid-cols-[minmax(0,1.3fr)_minmax(0,1fr)]">
              <CapabilitiesPanel capabilities={capabilities.data.capabilities} />
              <DetectedAttributes fields={capabilities.data.detected_fields} />
            </div>
          )}

          <p className="text-sm text-muted">
            This page shows what happened. What patterns the data holds and what might happen next — forecasts,
            anomalies, product trends, market baskets and customer segments — are in{' '}
            <Link to={`/ml?source=${summary.data.dataset.data_source_id}`} className="font-medium text-ink underline decoration-accent decoration-2 underline-offset-2 hover:decoration-accent-hover">
              ML Analytics
            </Link>
            , and what the business could consider doing is in{' '}
            <Link to={`/insights?source=${summary.data.dataset.data_source_id}`} className="font-medium text-ink underline decoration-accent decoration-2 underline-offset-2 hover:decoration-accent-hover">
              AI Insights
            </Link>
            .
          </p>
        </>
      )}
    </div>
  )
}
