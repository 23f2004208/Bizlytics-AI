import { ChartSpline } from 'lucide-react'
import { useResource } from '../../hooks/useResource'
import { mlService } from '../../services/bizlyticsApi'
import type { MlResult, ProductInsight, ProductsResult } from '../../types/api'
import { formatDay, formatMoney, formatNumber, formatPercent } from '../../utils/format'
import { StatTile } from '../analytics/StatTile'
import { Button } from '../ui/Button'
import { Card, CardHeader } from '../ui/Card'
import { DataTable } from '../ui/Layout'
import { Change, JobState, Meter, ModelInfo, Notes, Sparkline, TrendLabel } from './common'

interface ProductPanelProps {
  sourceId: number
  version: string
  onForecast: (productId: number) => void
}

export function ProductPanel({ sourceId, version, onForecast }: ProductPanelProps) {
  const products = useResource((signal) => mlService.products(sourceId, signal), `ml-products:${sourceId}:${version}`)
  return (
    <div className="space-y-6">
      <JobState
        subject="Product analytics"
        data={products.data}
        error={products.error}
        loading={products.loading}
        running={false}
        onRetry={products.reload}
      >
        {(result, envelope) => <ProductView result={result} envelope={envelope} onForecast={onForecast} />}
      </JobState>
    </div>
  )
}

function ProductView({ result, envelope, onForecast }: { result: ProductsResult; envelope: MlResult<ProductsResult>; onForecast: (id: number) => void }) {
  const { currency } = envelope
  const { highlights, growth_window: window } = result
  const bucket = result.trend_bucket === 'week' ? 'week' : 'day'
  const rising = result.products.filter((product) => product.trend.direction === 'rising').length
  const falling = result.products.filter((product) => product.trend.direction === 'falling').length
  const growthHeader = window ? `Growth (last ${window.days} days)` : 'Growth'

  return (
    <>
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatTile label="Products" value={formatNumber(result.total_products)} hint={`Ranked by revenue, ${formatDay(result.date_range.start)} – ${formatDay(result.date_range.end)}.`} />
        <StatTile
          label="Top seller"
          value={highlights.top_seller?.name ?? '—'}
          hint={highlights.top_seller?.share != null ? `${formatPercent(highlights.top_seller.share)} of all revenue.` : undefined}
        />
        <StatTile
          label="Biggest gain"
          value={highlights.biggest_gain?.name}
          hint={highlights.biggest_gain ? `${formatMoney(highlights.biggest_gain.change, currency)} more than the previous ${window?.days} days.` : undefined}
          unavailableReason={highlights.biggest_gain ? null : (result.growth_unavailable_reason ?? 'No product sold more than in the previous period.')}
        />
        <StatTile
          label="Biggest decline"
          value={highlights.biggest_decline?.name}
          hint={highlights.biggest_decline ? `${formatMoney(Math.abs(highlights.biggest_decline.change), currency)} less than the previous ${window?.days} days.` : undefined}
          unavailableReason={highlights.biggest_decline ? null : (result.growth_unavailable_reason ?? 'No product sold less than in the previous period.')}
        />
      </div>

      <Card className="overflow-hidden">
        <CardHeader
          title="Product performance"
          description={`Revenue, contribution and ranking for every product; ${rising} rising and ${falling} falling among those shown.`}
        />
        <DataTable<ProductInsight>
          caption="Product revenue, contribution, growth and trend"
          rows={result.products}
          rowKey={(row) => row.product_id}
          columns={[
            { key: 'rank', header: '#', align: 'right', render: (row) => row.rank },
            {
              key: 'name',
              header: 'Product',
              render: (row) => (
                <>
                  <span className="font-medium">{row.name}</span>
                  {row.category && <span className="block text-xs text-muted">{row.category}</span>}
                </>
              ),
            },
            { key: 'revenue', header: 'Revenue', align: 'right', render: (row) => formatMoney(row.revenue, currency) },
            {
              key: 'share',
              header: 'Contribution',
              className: 'min-w-36',
              render: (row) => (
                <div className="flex items-center gap-2">
                  <span className="w-12 text-right font-mono tabular-nums">{row.share === null ? '—' : formatPercent(row.share)}</span>
                  <Meter value={row.share} label={`${row.name}: share of revenue`} />
                </div>
              ),
            },
            ...(result.has_quantity
              ? [{ key: 'units', header: 'Units', align: 'right' as const, render: (row: ProductInsight) => formatNumber(row.quantity) }]
              : []),
            {
              key: 'growth',
              header: growthHeader,
              align: 'right',
              render: (row) =>
                row.growth.available && row.growth.value !== null ? (
                  <Change value={row.growth.value} />
                ) : (
                  <span className="text-xs text-muted" title={row.growth.reason ?? undefined}>
                    {row.growth.current && !row.growth.previous ? 'New' : '—'}
                  </span>
                ),
            },
            { key: 'trend', header: 'Trend', render: (row) => <TrendLabel direction={row.trend.direction} /> },
            {
              key: 'series',
              header: `Revenue per ${bucket}`,
              render: (row) => (
                <Sparkline values={row.series.map((point) => point.revenue)} label={`${row.name}: revenue per ${bucket}, ${row.series.length} ${bucket}s`} />
              ),
            },
            {
              key: 'forecast',
              header: 'Forecast',
              render: (row) =>
                row.forecast.available ? (
                  <Button size="sm" variant="secondary" onClick={() => onForecast(row.product_id)} icon={<ChartSpline className="size-3.5" />} aria-label={`Forecast ${row.name}`}>
                    Forecast
                  </Button>
                ) : (
                  <span className="text-xs text-muted" title={row.forecast.reason ?? undefined}>
                    Not enough history
                  </span>
                ),
            },
          ]}
        />
      </Card>

      <ModelInfo
        title="How these numbers are produced"
        envelope={envelope}
        dataUsed={
          <>
            Sales of {formatNumber(result.total_products)} products, {formatDay(result.date_range.start)} – {formatDay(result.date_range.end)}.
          </>
        }
        evaluation="Not applicable: these are exact totals of your sales records, not predictions. A trend is only called rising or falling when it is statistically significant (5% level)."
      />

      <Notes notes={result.notes} />
    </>
  )
}
