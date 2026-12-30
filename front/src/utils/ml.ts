import type { ForecastMetrics, ForecastResult, Frequency, Severity } from '../types/api'
import { formatPercent } from './format'

export interface ForecastRow {
  period: string
  actual: number | null
  forecast: number | null
  lower: number | null
  upper: number | null
  /** [lower, upper] for the interval band; null where there is no interval. */
  band: [number, number] | null
}

// History shown next to a forecast: enough to see the pattern, not so much that the forecast shrinks to a sliver.
const HISTORY_PER_FORECAST_PERIOD = 8
const MIN_HISTORY_SHOWN = 42

/** One row per period for the forecast chart and its table: recent history, then the forecast. */
export function forecastRows(result: ForecastResult): ForecastRow[] {
  const shown = Math.max(MIN_HISTORY_SHOWN, result.horizon * HISTORY_PER_FORECAST_PERIOD)
  const rows: ForecastRow[] = result.history.slice(-shown).map((point) => ({
    period: point.period,
    actual: point.value,
    forecast: null,
    lower: null,
    upper: null,
    band: null,
  }))
  // Start the dashed line at the last actual value so the two lines meet.
  if (rows.length > 0) rows[rows.length - 1].forecast = rows[rows.length - 1].actual
  for (const point of result.forecast) {
    rows.push({
      period: point.period,
      actual: null,
      forecast: point.value,
      lower: point.lower,
      upper: point.upper,
      band: point.lower !== null && point.upper !== null ? [point.lower, point.upper] : null,
    })
  }
  return rows
}

/** Severity uses the fixed status colours (see index.css) and is always shown with a word. */
export const SEVERITY_COLOR: Record<Severity, string> = {
  low: 'var(--status-low)',
  medium: 'var(--status-medium)',
  high: 'var(--status-high)',
}

export const SEVERITY_LABEL: Record<Severity, string> = { low: 'Low', medium: 'Medium', high: 'High' }

export function formatDuration(milliseconds: number): string {
  if (milliseconds < 1000) return 'under a second'
  const seconds = milliseconds / 1000
  return seconds < 60 ? `${seconds.toFixed(1)} s` : `${Math.round(seconds / 60)} min`
}

export const PERIOD_ADJECTIVE: Record<Frequency, string> = { day: 'daily', week: 'weekly', month: 'monthly' }

/** Forecast lengths offered for each calendar frequency (the server shortens one the history can't support). */
export const HORIZON_OPTIONS: Record<Frequency, number[]> = { day: [7, 14, 30], week: [4, 8, 12], month: [3, 6, 12] }

/**
 * The percentage error to show. MAPE is undefined when a test period had zero sales,
 * so the server withholds it; WAPE (total error as a share of total sales) stands in.
 */
export function percentageError(metrics: ForecastMetrics): { label: string; value: string; hint?: string } {
  if (metrics.mape !== null) return { label: 'MAPE', value: formatPercent(metrics.mape) }
  if (metrics.wape !== null) {
    return { label: 'WAPE', value: formatPercent(metrics.wape), hint: metrics.mape_unavailable_reason ?? undefined }
  }
  return { label: 'MAPE', value: '—', hint: metrics.mape_unavailable_reason ?? undefined }
}

const CALENDAR_LABELS: Record<string, string> = {
  day_of_week: 'Day of the week',
  day_of_month: 'Day of the month',
  month: 'Month',
  is_weekend: 'Weekend or not',
  week_of_year: 'Week of the year',
}

/** Model inputs in plain words: "lag_3" on daily data is "Sales 3 days before". */
export function featureLabel(name: string, frequency: 'day' | 'week' | 'month'): string {
  const lag = /^lag_(\d+)$/.exec(name)
  if (lag) return `Sales ${lag[1]} ${frequency}${lag[1] === '1' ? '' : 's'} before`
  const mean = /^mean_last_(\d+)$/.exec(name)
  if (mean) return `Average of the last ${mean[1]} ${frequency}s`
  return CALENDAR_LABELS[name] ?? name
}
