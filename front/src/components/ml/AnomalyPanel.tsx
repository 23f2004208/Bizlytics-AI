import { useState } from 'react'
import { useResource } from '../../hooks/useResource'
import { mlService } from '../../services/bizlyticsApi'
import type { Anomaly, AnomalyResult, MlModule, MlResult } from '../../types/api'
import { formatDay, formatDecimal, formatMoney, formatNumber, formatPercent, formatPeriod, formatPeriods, formatSignedPercent } from '../../utils/format'
import { PERIOD_ADJECTIVE } from '../../utils/ml'
import { ChartCard } from '../analytics/ChartCard'
import { StatTile } from '../analytics/StatTile'
import { Card, CardBody, CardHeader } from '../ui/Card'
import { DataTable } from '../ui/Layout'
import { JobState, ModelInfo, Notes, SeverityBadge } from './common'
import { AnomalyContributors } from './Explain'
import { AnomalyChart } from './mlCharts'

interface AnomalyPanelProps {
  sourceId: number
  version: string
  module: MlModule
}

const MEASURE_LABELS: Record<string, string> = { revenue: 'revenue', transactions: 'transactions', quantity: 'units sold' }

export function AnomalyPanel({ sourceId, version, module }: AnomalyPanelProps) {
  const [method, setMethod] = useState('auto')
  // Quick to compute, so the server works it out on the first read and stores it.
  const anomalies = useResource(
    (signal) => mlService.anomalies(sourceId, method, signal),
    `anomalies:${sourceId}:${version}:${method}`,
    { keepPrevious: true },
  )

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end gap-3">
        <label className="text-sm">
          <span className="mb-1 block font-medium">Detection method</span>
          <select
            value={method}
            onChange={(event) => setMethod(event.target.value)}
            className="glass rounded-lg border border-muted/25 px-3 py-2 text-sm"
          >
            <option value="auto">Automatic (recommended)</option>
            {module.models.map((option) => (
              <option key={option.key} value={option.key} disabled={!option.applicable} title={option.reason ?? undefined}>
                {option.label}
                {option.applicable ? '' : ' — not applicable'}
              </option>
            ))}
          </select>
        </label>
      </div>

      <div className={anomalies.stale ? 'space-y-6 opacity-50 transition-opacity' : 'space-y-6'} aria-busy={anomalies.stale || undefined}>
        <JobState
          subject="Anomaly detection"
          data={anomalies.data}
          error={anomalies.error}
          loading={anomalies.loading && !anomalies.data}
          running={false}
          onRetry={anomalies.reload}
        >
          {(result, envelope) => <AnomalyView result={result} envelope={envelope} />}
        </JobState>
      </div>
    </div>
  )
}

function AnomalyView({ result, envelope }: { result: AnomalyResult; envelope: MlResult<AnomalyResult> }) {
  const { currency } = envelope
  const { frequency, summary, method } = result
  const used = result.data_used
  const measures = (used?.measures ?? ['revenue']).map((name) => MEASURE_LABELS[name] ?? name)

  return (
    <>
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatTile
          label={`Unusual ${frequency}s`}
          value={formatNumber(summary.anomalies)}
          hint={`of ${formatPeriods(summary.periods, frequency)} analysed (${formatPercent(summary.anomalies / summary.periods)})`}
        />
        <StatTile label="High severity" value={formatNumber(summary.high)} hint="At least twice as far out as the point where a period starts to count as unusual." />
        <StatTile label="Unusually high" value={formatNumber(summary.spikes)} hint="Sales above the expected value." />
        <StatTile label="Unusually low" value={formatNumber(summary.drops)} hint="Sales below the expected value." />
      </div>

      <ChartCard title="Sales against what was expected" subtitle={`${method.label} · ${PERIOD_ADJECTIVE[frequency]} sales`} skeletonHeight="h-80">
        {(view) => <AnomalyChart result={result} currency={currency} view={view} />}
      </ChartCard>

      <Card className="overflow-hidden">
        <CardHeader title={`Unusual ${frequency}s`} description={method.description} />
        <DataTable<Anomaly>
          caption="Periods with unusual sales"
          rows={result.anomalies}
          rowKey={(row) => row.period}
          empty={
            <CardBody className="text-sm text-muted">
              Nothing unusual was found: every {frequency} is within the normal range for this business.
            </CardBody>
          }
          columns={[
            { key: 'date', header: 'Date', className: 'whitespace-nowrap', render: (row) => formatPeriod(row.period, frequency) },
            { key: 'actual', header: 'Actual', align: 'right', render: (row) => formatMoney(row.actual, currency) },
            { key: 'expected', header: 'Expected', align: 'right', render: (row) => formatMoney(row.expected, currency) },
            {
              key: 'difference',
              header: 'Difference',
              align: 'right',
              render: (row) => (row.difference_pct === null ? formatMoney(row.difference, currency) : formatSignedPercent(row.difference_pct)),
            },
            { key: 'score', header: method.score_label, align: 'right', render: (row) => formatDecimal(row.score) },
            { key: 'severity', header: 'Severity', render: (row) => <SeverityBadge severity={row.severity} /> },
            {
              key: 'why',
              header: 'What happened',
              className: 'min-w-64 text-muted',
              render: (row) => (
                <>
                  {row.explanation}
                  {row.contributors_text && <span className="mt-1 block">{row.contributors_text}</span>}
                  <AnomalyContributors anomaly={row} currency={currency} />
                </>
              ),
            },
          ]}
        />
      </Card>

      <ModelInfo
        title="Detection method"
        envelope={envelope}
        dataUsed={
          used ? (
            <>
              {formatPeriods(used.observations, frequency)} of {PERIOD_ADJECTIVE[frequency]} {measures.join(', ')}, {formatDay(used.start)} –{' '}
              {formatDay(used.end)}.
            </>
          ) : (
            `${formatPeriods(summary.periods, frequency)} of sales.`
          )
        }
        evaluation={
          <>
            {formatNumber(summary.anomalies)} of {formatNumber(summary.periods)} periods flagged ({formatPercent(summary.anomalies / summary.periods)}). There
            is no accuracy score: a sales sheet has no list of “true” anomalies to check against.
          </>
        }
      />

      <Notes notes={result.notes} />
    </>
  )
}
