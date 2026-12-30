/**
 * Charts for the ML Analytics page (Recharts 3; same design rules as the dashboard charts).
 *
 * - Forecast: one measure, so one hue. History is a solid line; the forecast is the same
 *   hue dashed (dashes mean "projected"), with the prediction interval as a wash.
 * - Anomalies: actual sales in the series hue against a receding "expected" line;
 *   flagged periods get a dot in the fixed status colours, sized by severity so the
 *   level is never carried by colour alone.
 *
 * Both have a legend (several things are drawn), a crosshair tooltip that lists every
 * value at that date, and a table view with the same numbers.
 */
import type { ReactNode } from 'react'
import type { DotItemDotProps, TooltipContentProps } from 'recharts'
import { Area, CartesianGrid, ComposedChart, Line, ReferenceLine, Tooltip, XAxis, YAxis } from 'recharts'
import type { AnomalyResult, ForecastResult, Frequency, Severity } from '../../types/api'
import { formatMoney, formatPercent, formatPeriod } from '../../utils/format'
import { forecastRows, SEVERITY_COLOR, SEVERITY_LABEL, type ForecastRow } from '../../utils/ml'
import { DataTable } from '../ui/Layout'
import { LegendKey, SeverityBadge } from './common'

const tick = { fill: 'var(--chart-label)', fontSize: 12 }
const SEVERITY_RADIUS: Record<Severity, number> = { low: 4, medium: 5, high: 6 }

function TooltipBox({ title, children }: { title: ReactNode; children: ReactNode }) {
  return (
    <div
      role="status"
      aria-live="polite"
      className="glass-dense min-w-44 rounded-lg border px-3 py-2 text-xs"
    >
      <p className="mb-1 text-muted">{title}</p>
      {children}
    </div>
  )
}

function TooltipRow({ label, value, lineKey }: { label: string; value: string; lineKey?: { color: string; dashed?: boolean } }) {
  return (
    <p className="flex items-center justify-between gap-4">
      <span className="flex items-center gap-1.5 text-muted">
        {lineKey && (
          <svg width="12" height="4" aria-hidden>
            <line x1="0" y1="2" x2="12" y2="2" stroke={lineKey.color} strokeWidth="2" strokeDasharray={lineKey.dashed ? '3 2' : undefined} />
          </svg>
        )}
        {label}
      </span>
      <span className="font-mono font-semibold text-ink tabular-nums">{value}</span>
    </p>
  )
}

// --- Forecast ---------------------------------------------------------------------------------

interface ForecastChartProps {
  result: ForecastResult
  currency: string | null
  view: 'chart' | 'table'
}

export function ForecastChart({ result, currency, view }: ForecastChartProps) {
  const frequency: Frequency = result.frequency
  const rows = forecastRows(result)
  const hasInterval = result.interval_level !== null
  const intervalLabel = hasInterval ? `${formatPercent(result.interval_level, 0)} prediction interval` : ''
  const firstForecast = result.forecast[0]?.period

  if (view === 'table') {
    return (
      <div className="max-h-96 overflow-y-auto">
        <DataTable<ForecastRow>
          caption="Actual and forecast sales by period"
          rows={rows}
          rowKey={(row) => row.period}
          columns={[
            { key: 'period', header: 'Period', render: (row) => formatPeriod(row.period, frequency) },
            { key: 'actual', header: 'Actual', align: 'right', render: (row) => (row.actual === null ? '—' : formatMoney(row.actual, currency)) },
            {
              key: 'forecast',
              header: 'Forecast',
              align: 'right',
              render: (row) => (row.actual === null && row.forecast !== null ? formatMoney(row.forecast, currency) : '—'),
            },
            ...(hasInterval
              ? [
                  { key: 'lower', header: 'Low', align: 'right' as const, render: (row: ForecastRow) => (row.lower === null ? '—' : formatMoney(row.lower, currency)) },
                  { key: 'upper', header: 'High', align: 'right' as const, render: (row: ForecastRow) => (row.upper === null ? '—' : formatMoney(row.upper, currency)) },
                ]
              : []),
          ]}
        />
      </div>
    )
  }

  const renderTooltip = ({ active, payload }: TooltipContentProps) => {
    const row = active ? (payload?.[0]?.payload as ForecastRow | undefined) : undefined
    if (!row) return null
    return (
      <TooltipBox title={formatPeriod(row.period, frequency)}>
        {row.actual !== null ? (
          <TooltipRow label="Actual" value={formatMoney(row.actual, currency)} lineKey={{ color: 'var(--chart-series)' }} />
        ) : (
          <>
            <TooltipRow label="Forecast" value={formatMoney(row.forecast, currency)} lineKey={{ color: 'var(--chart-series)', dashed: true }} />
            {row.lower !== null && row.upper !== null && (
              <TooltipRow label="Likely range" value={`${formatMoney(row.lower, currency, true)} – ${formatMoney(row.upper, currency, true)}`} />
            )}
          </>
        )}
      </TooltipBox>
    )
  }

  return (
    <div>
      <div className="mb-3 flex flex-wrap gap-x-4 gap-y-1">
        <LegendKey kind="line" color="var(--chart-series)" label="Actual" />
        <LegendKey kind="line" color="var(--chart-series)" label="Forecast" dashed />
        {hasInterval && <LegendKey kind="band" color="var(--chart-series-wash)" label={intervalLabel} />}
      </div>
      <ComposedChart
        responsive
        width="100%"
        height={300}
        data={rows}
        margin={{ top: 8, right: 8, bottom: 0, left: 0 }}
        title="Actual and forecast sales"
        desc={`${rows.length - result.forecast.length} past periods and ${result.forecast.length} forecast periods`}
      >
        <CartesianGrid stroke="var(--chart-grid)" vertical={false} />
        <XAxis
          dataKey="period"
          tickFormatter={(value) => formatPeriod(String(value), frequency, 'axis')}
          tick={tick}
          stroke="var(--chart-axis)"
          tickLine={false}
          minTickGap={28}
          interval="preserveStartEnd"
        />
        <YAxis tickFormatter={(value) => formatMoney(Number(value), currency, true)} tick={tick} axisLine={false} tickLine={false} width="auto" />
        <Tooltip cursor={{ stroke: 'var(--chart-cursor)', strokeWidth: 1 }} content={renderTooltip} />
        {firstForecast && <ReferenceLine x={firstForecast} stroke="var(--chart-axis)" strokeWidth={1} />}
        {hasInterval && (
          <Area type="linear" dataKey="band" name={intervalLabel} stroke="none" fill="var(--chart-series-wash)" fillOpacity={1} activeDot={false} isAnimationActive={false} />
        )}
        <Line type="linear" dataKey="actual" name="Actual" stroke="var(--chart-series)" strokeWidth={2} dot={false} isAnimationActive={false}
          activeDot={{ r: 4, fill: 'var(--chart-series)', stroke: 'var(--chart-surface)', strokeWidth: 2 }} />
        <Line type="linear" dataKey="forecast" name="Forecast" stroke="var(--chart-series)" strokeWidth={2} strokeDasharray="6 4" dot={false} isAnimationActive={false}
          activeDot={{ r: 4, fill: 'var(--chart-series)', stroke: 'var(--chart-surface)', strokeWidth: 2 }} />
      </ComposedChart>
    </div>
  )
}

// --- Anomalies --------------------------------------------------------------------------------

type AnomalyPoint = AnomalyResult['points'][number]

interface AnomalyChartProps {
  result: AnomalyResult
  currency: string | null
  view: 'chart' | 'table'
}

export function AnomalyChart({ result, currency, view }: AnomalyChartProps) {
  const { frequency, points } = result
  const severities = (['high', 'medium', 'low'] as const).filter((level) => result.summary[level] > 0)

  if (view === 'table') {
    return (
      <div className="max-h-96 overflow-y-auto">
        <DataTable<AnomalyPoint>
          caption="Actual and expected sales by period"
          rows={points}
          rowKey={(row) => row.period}
          columns={[
            { key: 'period', header: 'Period', render: (row) => formatPeriod(row.period, frequency) },
            { key: 'actual', header: 'Actual', align: 'right', render: (row) => formatMoney(row.actual, currency) },
            { key: 'expected', header: 'Expected', align: 'right', render: (row) => formatMoney(row.expected, currency) },
            { key: 'severity', header: 'Unusual?', render: (row) => (row.severity ? <SeverityBadge severity={row.severity} /> : <span className="text-muted">—</span>) },
          ]}
        />
      </div>
    )
  }

  const renderDot = ({ cx, cy, payload, index }: DotItemDotProps) => {
    const severity = (payload as AnomalyPoint).severity
    if (!severity || cx === undefined || cy === undefined) return <g key={index} />
    // A surface-coloured ring keeps the dot legible where it sits on the line.
    return <circle key={index} cx={cx} cy={cy} r={SEVERITY_RADIUS[severity]} fill={SEVERITY_COLOR[severity]} stroke="var(--chart-surface)" strokeWidth={2} />
  }

  const renderTooltip = ({ active, payload }: TooltipContentProps) => {
    const point = active ? (payload?.[0]?.payload as AnomalyPoint | undefined) : undefined
    if (!point) return null
    return (
      <TooltipBox title={formatPeriod(point.period, frequency)}>
        <TooltipRow label="Actual" value={formatMoney(point.actual, currency)} lineKey={{ color: 'var(--chart-series)' }} />
        <TooltipRow label="Expected" value={formatMoney(point.expected, currency)} lineKey={{ color: 'var(--chart-context)' }} />
        {point.severity && <TooltipRow label="Unusual" value={`${SEVERITY_LABEL[point.severity]} severity`} />}
      </TooltipBox>
    )
  }

  return (
    <div>
      <div className="mb-3 flex flex-wrap gap-x-4 gap-y-1">
        <LegendKey kind="line" color="var(--chart-series)" label="Actual" />
        <LegendKey kind="line" color="var(--chart-context)" label="Expected" />
        {severities.map((level) => (
          <LegendKey key={level} kind="dot" color={SEVERITY_COLOR[level]} label={`${SEVERITY_LABEL[level]} severity`} />
        ))}
      </div>
      <ComposedChart
        responsive
        width="100%"
        height={300}
        data={points}
        margin={{ top: 8, right: 8, bottom: 0, left: 0 }}
        title="Actual sales against expected sales"
        desc={`${points.length} periods, ${result.summary.anomalies} flagged as unusual`}
      >
        <CartesianGrid stroke="var(--chart-grid)" vertical={false} />
        <XAxis
          dataKey="period"
          tickFormatter={(value) => formatPeriod(String(value), frequency, 'axis')}
          tick={tick}
          stroke="var(--chart-axis)"
          tickLine={false}
          minTickGap={28}
          interval="preserveStartEnd"
        />
        <YAxis tickFormatter={(value) => formatMoney(Number(value), currency, true)} tick={tick} axisLine={false} tickLine={false} width="auto" />
        <Tooltip cursor={{ stroke: 'var(--chart-cursor)', strokeWidth: 1 }} content={renderTooltip} />
        <Line type="linear" dataKey="expected" name="Expected" stroke="var(--chart-context)" strokeWidth={1.5} dot={false} activeDot={false} isAnimationActive={false} />
        <Line type="linear" dataKey="actual" name="Actual" stroke="var(--chart-series)" strokeWidth={2} dot={renderDot} isAnimationActive={false}
          activeDot={{ r: 4, fill: 'var(--chart-series)', stroke: 'var(--chart-surface)', strokeWidth: 2 }} />
      </ComposedChart>
    </div>
  )
}
