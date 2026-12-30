import { ArrowLeft, RefreshCw } from 'lucide-react'
import { useState } from 'react'
import { useMlJob } from '../../hooks/useMlJob'
import { mlService } from '../../services/bizlyticsApi'
import type { ForecastCandidate, ForecastMetrics, ForecastResult, MlModule, MlResult } from '../../types/api'
import { formatDay, formatMoney, formatPercent, formatPeriods, formatSignedPercent } from '../../utils/format'
import { HORIZON_OPTIONS, PERIOD_ADJECTIVE, percentageError } from '../../utils/ml'
import { ChartCard } from '../analytics/ChartCard'
import { StatTile } from '../analytics/StatTile'
import { Button } from '../ui/Button'
import { Card, CardHeader } from '../ui/Card'
import { Badge } from '../ui/Feedback'
import { DataTable } from '../ui/Layout'
import { JobState, ModelInfo, Notes } from './common'
import { ForecastExplanationCard } from './Explain'
import { ForecastChart } from './mlCharts'

interface ForecastPanelProps {
  sourceId: number
  /** Changes when the data is re-processed, so stored results are re-read. */
  version: string
  module: MlModule
  productId: number | null
  onShowTotal: () => void
}

const CANDIDATE_STATUS: Record<ForecastCandidate['status'], { label: string; tone: 'success' | 'neutral' | 'warning' }> = {
  selected: { label: 'Selected', tone: 'success' },
  evaluated: { label: 'Tested', tone: 'neutral' },
  not_applicable: { label: 'Not applicable', tone: 'neutral' },
  failed: { label: 'Could not be fitted', tone: 'warning' },
}

const selectClass = 'glass rounded-lg border border-muted/25 px-3 py-2 text-sm'

export function ForecastPanel({ sourceId, version, module, productId, onShowTotal }: ForecastPanelProps) {
  const [horizon, setHorizon] = useState<number | null>(null)
  const [model, setModel] = useState('auto')
  const job = useMlJob<ForecastResult, ForecastMetrics>(
    `forecast:${sourceId}:${version}:${productId ?? 'total'}`,
    (signal) => mlService.forecast(sourceId, productId, signal),
    () => mlService.runForecast(sourceId, { productId }),
  )
  const result = job.data?.result ?? null
  const frequency = result?.frequency ?? 'day'
  const subject = result?.subject?.kind === 'product' ? result.subject.name : null
  const train = () => job.run(() => mlService.runForecast(sourceId, { horizon, model, productId, force: true }))

  return (
    <div className="space-y-6">
      {/* Options sit in one row above everything they change. */}
      <div className="flex flex-wrap items-end gap-3">
        {productId !== null && (
          <Button variant="secondary" onClick={onShowTotal} icon={<ArrowLeft className="size-4" />}>
            Total sales
          </Button>
        )}
        <label className="text-sm">
          <span className="mb-1 block font-medium">Forecast length</span>
          <select
            value={horizon ?? ''}
            onChange={(event) => setHorizon(event.target.value ? Number(event.target.value) : null)}
            className={selectClass}
          >
            <option value="">Default</option>
            {HORIZON_OPTIONS[frequency].map((option) => (
              <option key={option} value={option}>
                {formatPeriods(option, frequency)}
              </option>
            ))}
          </select>
        </label>
        <label className="text-sm">
          <span className="mb-1 block font-medium">Model</span>
          <select value={model} onChange={(event) => setModel(event.target.value)} className={selectClass}>
            <option value="auto">Automatic (recommended)</option>
            {module.models.map((option) => (
              <option key={option.key} value={option.key} disabled={!option.applicable} title={option.reason ?? undefined}>
                {option.label}
                {option.applicable ? '' : ' — not applicable'}
              </option>
            ))}
          </select>
        </label>
        <Button onClick={train} loading={job.running} icon={<RefreshCw className="size-4" />}>
          {job.running ? 'Training…' : 'Update forecast'}
        </Button>
      </div>

      <JobState
        subject="Forecast"
        data={job.data}
        error={job.error}
        loading={job.loading}
        running={job.running}
        runningText="Testing forecasting models on your sales history…"
        onRetry={train}
      >
        {(forecast, envelope) => <ForecastView forecast={forecast} envelope={envelope} subject={subject} />}
      </JobState>
    </div>
  )
}

function ForecastView({ forecast, envelope, subject }: { forecast: ForecastResult; envelope: MlResult<ForecastResult, ForecastMetrics>; subject: string | null }) {
  const { currency, metrics, model } = envelope
  const { frequency, horizon, evaluation } = forecast
  const span = formatPeriods(horizon, frequency)
  const change = forecast.previous_total > 0 ? (forecast.total_forecast - forecast.previous_total) / forecast.previous_total : null
  const percent = metrics ? percentageError(metrics) : null
  const per = frequency

  return (
    <>
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatTile
          label={`${subject ? `${subject}: forecast` : 'Forecast sales'}, next ${span}`}
          value={formatMoney(forecast.total_forecast, currency)}
          delta={
            change === null
              ? undefined
              : {
                  text: `${formatSignedPercent(change)} vs the last ${span}`,
                  direction: change > 0 ? 'up' : change < 0 ? 'down' : 'flat',
                  upIsGood: true,
                }
          }
        />
        {metrics && (
          <>
            <StatTile label="Typical error (MAE)" value={formatMoney(metrics.mae, currency)} hint={`Average miss per ${per} in testing.`} />
            <StatTile label="RMSE" value={formatMoney(metrics.rmse, currency)} hint="Like MAE, but large misses count for more." />
            <StatTile
              label={`Percentage error (${percent?.label})`}
              value={percent?.value}
              hint={percent?.hint ?? (percent?.label === 'MAPE' ? 'Average miss as a share of actual sales.' : 'Total miss as a share of total sales.')}
            />
          </>
        )}
      </div>

      <ChartCard
        title={subject ? `Sales forecast: ${subject}` : 'Sales forecast'}
        subtitle={`${model?.name ?? 'Forecast'} · next ${span}${forecast.interval_level === null ? ' · this model gives no prediction interval' : ''}`}
        skeletonHeight="h-80"
      >
        {(view) => <ForecastChart result={forecast} currency={currency} view={view} />}
      </ChartCard>

      <ModelInfo
        title="Forecasting model"
        envelope={envelope}
        dataUsed={
          <>
            {formatPeriods(forecast.series.observations, frequency)} of {PERIOD_ADJECTIVE[frequency]} sales
            {subject ? ` of ${subject}` : ''}, {formatDay(forecast.series.start)} – {formatDay(forecast.series.end)}.
          </>
        }
        evaluation={
          metrics && evaluation ? (
            <>
              MAE {formatMoney(metrics.mae, currency)} · RMSE {formatMoney(metrics.rmse, currency)}
              {percent && percent.value !== '—' ? ` · ${percent.label} ${percent.value}` : ''}.{' '}
              {evaluation.holdout_periods ? (
                <>
                  Measured on the final {formatPeriods(evaluation.holdout_periods, frequency)}, kept aside and not used to
                  choose the model (chosen on {formatPeriods(evaluation.test_periods, frequency)} before it, in{' '}
                  {evaluation.folds} rolling test {evaluation.folds === 1 ? 'window' : 'windows'}).
                </>
              ) : (
                <>
                  Measured on the last {formatPeriods(evaluation.test_periods, frequency)}, which the model did not see
                  while training ({evaluation.folds} rolling test {evaluation.folds === 1 ? 'window' : 'windows'}); the
                  same periods chose the model, so this may be optimistic.
                </>
              )}
              {metrics.interval_coverage !== null &&
                ` ${formatPercent(metrics.interval_coverage, 0)} of those actual values fell inside its prediction interval.`}
            </>
          ) : (
            'Not applicable: every period had the same sales, so there was nothing to test.'
          )
        }
      />

      {forecast.explanation && <ForecastExplanationCard explanation={forecast.explanation} currency={currency} frequency={frequency} />}

      {forecast.candidates.length > 0 && (
        <Card className="overflow-hidden">
          <CardHeader
            title="Models considered"
            description="Every model the history can support is tested on the same periods. The lowest RMSE there wins, unless a simpler model is within 5% of it; the errors shown are from the final period kept aside."
          />
          <DataTable<ForecastCandidate>
            caption="Forecasting models considered"
            rows={forecast.candidates}
            rowKey={(row) => row.key}
            columns={[
              { key: 'model', header: 'Model', render: (row) => <span className="font-medium">{row.label}</span> },
              { key: 'status', header: 'Result', render: (row) => <Badge tone={CANDIDATE_STATUS[row.status].tone}>{CANDIDATE_STATUS[row.status].label}</Badge> },
              { key: 'rmse', header: 'RMSE', align: 'right', render: (row) => (row.rmse === null ? '—' : formatMoney(row.rmse, currency)) },
              { key: 'mae', header: 'MAE', align: 'right', render: (row) => (row.mae === null ? '—' : formatMoney(row.mae, currency)) },
              {
                key: 'pct',
                header: percent?.label ?? 'MAPE',
                align: 'right',
                render: (row) => {
                  const value = percent?.label === 'WAPE' ? row.wape : row.mape
                  return value === null ? '—' : formatPercent(value)
                },
              },
              { key: 'note', header: 'Note', className: 'text-xs text-muted', render: (row) => row.reason ?? '' },
            ]}
          />
        </Card>
      )}

      <Notes notes={forecast.notes} />
    </>
  )
}
