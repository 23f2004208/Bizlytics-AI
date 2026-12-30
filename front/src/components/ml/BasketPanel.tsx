import { ArrowRight, Info, RefreshCw } from 'lucide-react'
import { useState } from 'react'
import { useMlJob } from '../../hooks/useMlJob'
import { mlService } from '../../services/bizlyticsApi'
import type { AssociationRule, BasketResult, MlResult } from '../../types/api'
import { formatDecimal, formatNumber, formatPercent, formatTimes } from '../../utils/format'
import { StatTile } from '../analytics/StatTile'
import { Button } from '../ui/Button'
import { Card, CardBody, CardHeader } from '../ui/Card'
import { Badge } from '../ui/Feedback'
import { DataTable } from '../ui/Layout'
import { JobState, ModelInfo, Notes } from './common'

interface BasketPanelProps {
  sourceId: number
  version: string
}

const CONFIDENCE_OPTIONS = [0.1, 0.25, 0.5, 0.75]
const LIFT_OPTIONS = [1.1, 1.5, 2, 3]
const selectClass = 'glass rounded-lg border border-muted/25 px-3 py-2 text-sm'

export function BasketPanel({ sourceId, version }: BasketPanelProps) {
  const [minConfidence, setMinConfidence] = useState<number | null>(null)
  const [minLift, setMinLift] = useState<number | null>(null)
  const job = useMlJob<BasketResult>(
    `basket:${sourceId}:${version}`,
    (signal) => mlService.marketBasket(sourceId, signal),
    () => mlService.runMarketBasket(sourceId),
  )
  const rerun = () => job.run(() => mlService.runMarketBasket(sourceId, { minConfidence, minLift, force: true }))

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end gap-3">
        <label className="text-sm">
          <span className="mb-1 block font-medium">Minimum confidence</span>
          <select
            value={minConfidence ?? ''}
            onChange={(event) => setMinConfidence(event.target.value ? Number(event.target.value) : null)}
            className={selectClass}
          >
            <option value="">Default (25%)</option>
            {CONFIDENCE_OPTIONS.map((option) => (
              <option key={option} value={option}>
                {formatPercent(option, 0)}
              </option>
            ))}
          </select>
        </label>
        <label className="text-sm">
          <span className="mb-1 block font-medium">Minimum lift</span>
          <select value={minLift ?? ''} onChange={(event) => setMinLift(event.target.value ? Number(event.target.value) : null)} className={selectClass}>
            <option value="">Default (1.1×)</option>
            {LIFT_OPTIONS.map((option) => (
              <option key={option} value={option}>
                {formatTimes(option)}
              </option>
            ))}
          </select>
        </label>
        <Button onClick={rerun} loading={job.running} icon={<RefreshCw className="size-4" />}>
          {job.running ? 'Analysing…' : 'Update rules'}
        </Button>
      </div>

      <JobState
        subject="Market basket analysis"
        data={job.data}
        error={job.error}
        loading={job.loading}
        running={job.running}
        runningText="Looking for products that are bought together…"
        onRetry={rerun}
      >
        {(result, envelope) => <BasketView result={result} envelope={envelope} />}
      </JobState>
    </div>
  )
}

function RuleCard({ rule }: { rule: AssociationRule }) {
  const stats: [string, string][] = [
    ['Support', formatPercent(rule.support)],
    ['Confidence', formatPercent(rule.confidence, 0)],
    ['Lift', formatDecimal(rule.lift, 1)],
  ]
  return (
    <li className="glass rounded-2xl border p-5">
      <p className="flex flex-wrap items-center gap-2 font-semibold tracking-heading">
        {rule.antecedents.join(' + ')}
        <ArrowRight className="size-4 text-muted" aria-label="is bought with" />
        {rule.consequents.join(' + ')}
      </p>
      <dl className="mt-3 flex flex-wrap gap-x-6 gap-y-2">
        {stats.map(([label, value]) => (
          <div key={label}>
            <dt className="text-xs text-muted">{label}</dt>
            <dd className="text-lg font-semibold">{value}</dd>
          </div>
        ))}
      </dl>
      <p className="mt-3 text-sm text-muted">{rule.explanation}</p>
    </li>
  )
}

function BasketView({ result, envelope }: { result: BasketResult; envelope: MlResult<BasketResult> }) {
  const parameters = envelope.model?.parameters as { min_support?: number; min_confidence?: number; min_lift?: number; min_count?: number } | undefined
  const strongest = result.rules[0]

  return (
    <>
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatTile label="Transactions analysed" value={formatNumber(result.transactions)} hint={`${formatNumber(result.multi_item_transactions)} contain two or more products.`} />
        <StatTile label="Average basket" value={`${formatDecimal(result.average_basket_size, 1)} products`} />
        <StatTile label="Rules found" value={formatNumber(result.rules.length)} hint="Pairs bought together reliably more often than chance." />
        <StatTile
          label="Strongest lift"
          value={strongest ? formatTimes(strongest.lift) : '—'}
          hint={strongest ? `${strongest.antecedents.join(' + ')} with ${strongest.consequents.join(' + ')}` : undefined}
        />
      </div>

      <section aria-labelledby="basket-rules">
        <h3 id="basket-rules" className="mb-1 font-semibold tracking-heading">
          Products bought together
        </h3>
        <p className="mb-4 flex items-start gap-2 text-sm text-muted">
          <Info className="mt-0.5 size-4 shrink-0" aria-hidden />
          {result.caveat}
        </p>
        {result.rules.length > 0 ? (
          <ul className="grid gap-4 lg:grid-cols-2">
            {result.rules.map((rule) => (
              <RuleCard key={`${rule.antecedents.join('+')}>${rule.consequents.join('+')}`} rule={rule} />
            ))}
          </ul>
        ) : (
          <Card className="border-dashed shadow-none">
            <CardBody className="text-sm text-muted">
              No pair of products is bought together reliably more often than chance in this dataset. That is a real finding, not an error:
              nothing was invented to fill this space.
            </CardBody>
          </Card>
        )}
      </section>

      {result.frequent_pairs.length > 0 && (
        <Card className="overflow-hidden">
          <CardHeader
            title="Most common pairs"
            description="How often two products appear in the same transaction. Two popular products are often seen together by chance alone, so only pairs marked as an association go beyond that."
          />
          <DataTable
            caption="Most common product pairs"
            rows={result.frequent_pairs}
            rowKey={(row) => row.items.join('+')}
            columns={[
              { key: 'pair', header: 'Pair', render: (row) => <span className="font-medium">{row.items.join(' + ')}</span> },
              { key: 'count', header: 'Transactions', align: 'right', render: (row) => formatNumber(row.count) },
              { key: 'support', header: 'Support', align: 'right', render: (row) => formatPercent(row.support) },
              { key: 'lift', header: 'Lift', align: 'right', render: (row) => formatDecimal(row.lift, 1) },
              {
                key: 'verdict',
                header: 'More than chance?',
                render: (row) => (row.significant ? <Badge tone="success">Association</Badge> : <span className="text-muted">Not shown to be</span>),
              },
            ]}
          />
        </Card>
      )}

      <ModelInfo
        title="Algorithm"
        envelope={envelope}
        dataUsed={
          <>
            {formatNumber(result.transactions)} transactions ({formatNumber(result.multi_item_transactions)} with two or more products) across{' '}
            {formatNumber(result.data_used?.products ?? 0)} products.
          </>
        }
        evaluation={
          parameters ? (
            <>
              Rules must reach support ≥ {formatPercent(parameters.min_support ?? 0)} (at least {parameters.min_count} transactions), confidence ≥{' '}
              {formatPercent(parameters.min_confidence ?? 0, 0)} and lift ≥ {formatDecimal(parameters.min_lift ?? 1, 1)}, and pass a significance test
              (Fisher’s exact test, 5% false-discovery rate).
            </>
          ) : (
            'Support, confidence and lift are reported for every rule.'
          )
        }
      />

      <Notes notes={result.notes} />
    </>
  )
}
