import { RefreshCw } from 'lucide-react'
import { useMlJob } from '../../hooks/useMlJob'
import { mlService } from '../../services/bizlyticsApi'
import type { CustomerSegment, MlResult, Quartiles, SegmentationResult } from '../../types/api'
import { formatDay, formatDecimal, formatMoney, formatNumber, formatPercent, formatPeriods } from '../../utils/format'
import { StatTile } from '../analytics/StatTile'
import { Button } from '../ui/Button'
import { Card, CardBody, CardHeader } from '../ui/Card'
import { Alert, Badge } from '../ui/Feedback'
import { DataTable } from '../ui/Layout'
import { JobState, Meter, ModelInfo, Notes } from './common'
import { SegmentRulesCard } from './Explain'

interface SegmentationPanelProps {
  sourceId: number
  version: string
}

const QUALITY: Record<SegmentationResult['silhouette']['quality'], { label: string; tone: 'success' | 'info' | 'warning' | 'neutral' }> = {
  strong: { label: 'Strong separation', tone: 'success' },
  reasonable: { label: 'Reasonable separation', tone: 'info' },
  weak: { label: 'Weak separation', tone: 'warning' },
  none: { label: 'No clear groups', tone: 'neutral' },
}

export function SegmentationPanel({ sourceId, version }: SegmentationPanelProps) {
  const job = useMlJob<SegmentationResult>(
    `segmentation:${sourceId}:${version}`,
    (signal) => mlService.segmentation(sourceId, signal),
    () => mlService.runSegmentation(sourceId),
  )
  const rerun = () => job.run(() => mlService.runSegmentation(sourceId, { force: true }))

  return (
    <div className="space-y-6">
      <JobState
        subject="Customer segmentation"
        data={job.data}
        error={job.error}
        loading={job.loading}
        running={job.running}
        runningText="Calculating RFM and grouping customers…"
        onRetry={rerun}
      >
        {(result, envelope) => <SegmentationView result={result} envelope={envelope} onRerun={rerun} />}
      </JobState>
    </div>
  )
}

function SegmentCard({ segment, currency, basis }: { segment: CustomerSegment; currency: string | null; basis: string }) {
  const facts: [string, string][] = [
    ['Recency', formatPeriods(segment.median_recency_days, 'day')],
    [basis === 'transactions' ? 'Transactions' : 'Purchase days', formatNumber(segment.median_frequency)],
    ['Total spend', formatMoney(segment.median_monetary, currency)],
  ]
  return (
    <li className="glass flex flex-col gap-4 rounded-2xl border p-5">
      <div>
        <h4 className="font-semibold tracking-heading">{segment.label}</h4>
        <p className="mt-1 text-sm text-muted">{segment.description}</p>
      </div>
      <div className="space-y-3 text-sm">
        <div>
          <p className="mb-1 flex justify-between">
            <span>
              <span className="font-semibold">{formatNumber(segment.customers)}</span> customers
            </span>
            <span className="font-mono tabular-nums">{formatPercent(segment.customer_share)}</span>
          </p>
          <Meter value={segment.customer_share} label={`${segment.label}: share of customers`} />
        </div>
        <div>
          <p className="mb-1 flex justify-between">
            <span>
              <span className="font-semibold">{formatMoney(segment.revenue, currency, true)}</span> revenue
            </span>
            <span className="font-mono tabular-nums">{segment.revenue_share === null ? '—' : formatPercent(segment.revenue_share)}</span>
          </p>
          <Meter value={segment.revenue_share} label={`${segment.label}: share of revenue`} />
        </div>
      </div>
      <dl className="mt-auto grid grid-cols-3 gap-3 border-t border-muted/15 pt-4">
        {facts.map(([label, value]) => (
          <div key={label}>
            <dt className="text-xs text-muted">{label}</dt>
            <dd className="mt-0.5 text-sm font-semibold">{value}</dd>
          </div>
        ))}
      </dl>
      <p className="-mt-2 text-xs text-muted">
        The median customer in this group. Recency is the time between their last purchase and the latest sale in the data.
      </p>
    </li>
  )
}

interface RfmRow {
  name: string
  meaning: string
  quartiles: Quartiles
  money: boolean
}

function SegmentationView({ result, envelope, onRerun }: { result: SegmentationResult; envelope: MlResult<SegmentationResult>; onRerun: () => void }) {
  const { currency } = envelope
  const { rfm, silhouette } = result
  const basis = rfm.frequency_basis
  const quality = QUALITY[silhouette.quality]
  const show = (row: RfmRow, value: number) => (row.money ? formatMoney(value, currency) : formatNumber(value))
  const rows: RfmRow[] = [
    { name: 'Recency', meaning: `Days since the last purchase, as of ${formatDay(rfm.reference_date)}`, quartiles: rfm.recency_days, money: false },
    { name: 'Frequency', meaning: `Number of ${basis}`, quartiles: rfm.frequency, money: false },
    { name: 'Monetary', meaning: 'Total net spend', quartiles: rfm.monetary, money: true },
  ]

  return (
    <>
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatTile label="Customers" value={formatNumber(rfm.customers)} hint={`With a Customer ID, up to ${formatDay(rfm.reference_date)}.`} />
        <StatTile label="Repeat customers" value={formatPercent(rfm.repeat_share, 0)} hint={`${formatNumber(rfm.repeat_customers)} bought more than once.`} />
        <StatTile
          label="Customer groups"
          value={result.clustered ? formatNumber(result.segments.length) : undefined}
          unavailableReason={result.clustered ? null : 'Customers do not form clearly distinct groups.'}
        />
        <StatTile
          label="Silhouette score"
          value={silhouette.score === null ? '—' : formatDecimal(silhouette.score)}
          hint={`${quality.label}. From −1 to 1: higher means better-separated groups.`}
        />
      </div>

      {result.clustered ? (
        <section aria-labelledby="segments-heading">
          <div className="mb-4 flex flex-wrap items-center gap-3">
            <h3 id="segments-heading" className="font-semibold tracking-heading">
              Customer segments
            </h3>
            <Badge tone={quality.tone}>{quality.label}</Badge>
          </div>
          {silhouette.quality === 'weak' && (
            <Alert tone="warning" className="mb-4" title="These groups overlap">
              {silhouette.interpretation} Treat them as a convenient way to split customers, not as sharply different kinds of customer.
            </Alert>
          )}
          <ul className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
            {result.segments.map((segment) => (
              <SegmentCard key={segment.cluster} segment={segment} currency={currency} basis={basis} />
            ))}
          </ul>
        </section>
      ) : (
        <Card className="border-dashed shadow-none">
          <CardBody className="text-sm text-muted">
            <p className="font-medium text-ink">No customer segments are shown</p>
            <p className="mt-1">{envelope.model?.reason}</p>
          </CardBody>
        </Card>
      )}

      {result.clustered && result.explanation && <SegmentRulesCard rules={result.explanation} />}

      <Card className="overflow-hidden">
        <CardHeader title="RFM analysis" description="How recently, how often and how much customers buy. Half of all customers lie between the lower and upper quartile." />
        <DataTable<RfmRow>
          caption="Recency, frequency and monetary value across customers"
          rows={rows}
          rowKey={(row) => row.name}
          columns={[
            {
              key: 'name',
              header: 'Measure',
              render: (row) => (
                <>
                  <span className="font-medium">{row.name}</span>
                  <span className="block text-xs text-muted">{row.meaning}</span>
                </>
              ),
            },
            { key: 'min', header: 'Lowest', align: 'right', render: (row) => show(row, row.quartiles.min) },
            { key: 'q1', header: 'Lower quartile', align: 'right', render: (row) => show(row, row.quartiles.q1) },
            { key: 'median', header: 'Median', align: 'right', render: (row) => show(row, row.quartiles.median) },
            { key: 'q3', header: 'Upper quartile', align: 'right', render: (row) => show(row, row.quartiles.q3) },
            { key: 'max', header: 'Highest', align: 'right', render: (row) => show(row, row.quartiles.max) },
          ]}
        />
      </Card>

      <Card className="overflow-hidden">
        <CardHeader title="Top customers by spend" />
        <DataTable
          caption="Top customers by total spend"
          rows={result.top_customers}
          rowKey={(row) => row.customer}
          columns={[
            { key: 'customer', header: 'Customer', render: (row) => <span className="font-medium">{row.customer}</span> },
            { key: 'monetary', header: 'Total spend', align: 'right', render: (row) => formatMoney(row.monetary, currency) },
            { key: 'frequency', header: basis === 'transactions' ? 'Transactions' : 'Purchase days', align: 'right', render: (row) => formatNumber(row.frequency) },
            { key: 'last', header: 'Last purchase', align: 'right', className: 'whitespace-nowrap', render: (row) => formatDay(row.last_purchase) },
            { key: 'recency', header: 'Recency', align: 'right', className: 'whitespace-nowrap', render: (row) => formatPeriods(row.recency_days, 'day') },
            ...(result.clustered ? [{ key: 'segment', header: 'Segment', render: (row: SegmentationResult['top_customers'][number]) => row.segment ?? '—' }] : []),
          ]}
        />
      </Card>

      <ModelInfo
        title="Segmentation model"
        envelope={envelope}
        action={
          <Button size="sm" variant="secondary" onClick={onRerun} icon={<RefreshCw className="size-4" />}>
            Run again
          </Button>
        }
        dataUsed={
          <>
            Recency, frequency and monetary value of {formatNumber(rfm.customers)} customers, log-transformed and standardised so no single measure
            dominates.
          </>
        }
        evaluation={
          silhouette.score === null ? (
            'No grouping could be evaluated.'
          ) : (
            <>
              Silhouette score {formatDecimal(silhouette.score)}. {silhouette.interpretation}
              {result.k_candidates.length > 1 &&
                ` Tried ${result.k_candidates.map((candidate) => `${candidate.k} groups (${formatDecimal(candidate.silhouette)})`).join(', ')}.`}
            </>
          )
        }
      />

      <Notes notes={result.notes} />
    </>
  )
}
