import type { CellValue } from '../types/api'

export function cn(...classes: (string | false | null | undefined)[]): string {
  return classes.filter(Boolean).join(' ')
}

const numberFormat = new Intl.NumberFormat()

export function formatNumber(value: number | null | undefined): string {
  return value === null || value === undefined ? '—' : numberFormat.format(value)
}

export function formatDateTime(iso: string | null | undefined): string {
  if (!iso) return '—'
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return '—'
  return date.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
}

export function formatRelative(iso: string | null | undefined, now: Date = new Date()): string {
  if (!iso) return 'never'
  const date = new Date(iso)
  const seconds = Math.round((date.getTime() - now.getTime()) / 1000)
  const abs = Math.abs(seconds)
  const rtf = new Intl.RelativeTimeFormat(undefined, { numeric: 'auto' })
  if (abs < 60) return rtf.format(seconds, 'second')
  if (abs < 3600) return rtf.format(Math.round(seconds / 60), 'minute')
  if (abs < 86400) return rtf.format(Math.round(seconds / 3600), 'hour')
  if (abs < 86400 * 30) return rtf.format(Math.round(seconds / 86400), 'day')
  return date.toLocaleDateString(undefined, { dateStyle: 'medium' })
}

/**
 * Money with the dataset's currency when Bizlytics detected one (from symbols such as
 * "₹" or "$" in the sheet); otherwise a plain number — never a guessed currency.
 */
export function formatMoney(value: number | null | undefined, currency: string | null, compact = false): string {
  if (value === null || value === undefined) return '—'
  const options: Intl.NumberFormatOptions = compact
    ? { notation: 'compact', maximumFractionDigits: 1 }
    : { minimumFractionDigits: 2, maximumFractionDigits: 2 }
  if (currency) {
    try {
      return new Intl.NumberFormat(undefined, { style: 'currency', currency, ...options }).format(value)
    } catch {
      // Unknown currency code: fall through to a plain number.
    }
  }
  return new Intl.NumberFormat(undefined, options).format(value)
}

export function formatCompact(value: number | null | undefined): string {
  if (value === null || value === undefined) return '—'
  return new Intl.NumberFormat(undefined, { notation: 'compact', maximumFractionDigits: 1 }).format(value)
}

export function formatPercent(ratio: number | null | undefined, digits = 1): string {
  if (ratio === null || ratio === undefined) return '—'
  return new Intl.NumberFormat(undefined, { style: 'percent', maximumFractionDigits: digits }).format(ratio)
}

/** "+12.5%" / "−3%" for deltas. */
export function formatSignedPercent(ratio: number): string {
  const text = formatPercent(Math.abs(ratio))
  if (ratio > 0) return `+${text}`
  if (ratio < 0) return `−${text}`
  return text
}

/** Dates from the API are calendar days ("2026-01-05"); parse them without time-zone shifts. */
export function parseDay(iso: string): Date {
  const [year, month, day] = iso.split('-').map(Number)
  return new Date(year, month - 1, day)
}

export function formatDay(iso: string | null | undefined, style: 'short' | 'medium' = 'medium'): string {
  if (!iso) return '—'
  return parseDay(iso).toLocaleDateString(undefined, style === 'short' ? { day: 'numeric', month: 'short' } : { dateStyle: 'medium' })
}

export function formatPeriod(iso: string, granularity: 'day' | 'week' | 'month', style: 'axis' | 'full' = 'full'): string {
  const date = parseDay(iso)
  if (granularity === 'month') {
    return date.toLocaleDateString(undefined, style === 'axis' ? { month: 'short', year: '2-digit' } : { month: 'long', year: 'numeric' })
  }
  if (style === 'axis') return date.toLocaleDateString(undefined, { day: 'numeric', month: 'short' })
  const label = date.toLocaleDateString(undefined, { dateStyle: 'medium' })
  return granularity === 'week' ? `Week of ${label}` : label
}

const PERIOD_NOUNS = { day: ['day', 'days'], week: ['week', 'weeks'], month: ['month', 'months'] } as const

/** "1 day", "12 weeks". */
export function formatPeriods(count: number, frequency: 'day' | 'week' | 'month'): string {
  return `${formatNumber(count)} ${PERIOD_NOUNS[frequency][count === 1 ? 0 : 1]}`
}

/** A multiplier such as lift: "1.8×". */
export function formatTimes(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined) return '—'
  return `${new Intl.NumberFormat(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(value)}×`
}

/** A plain decimal with a fixed number of places (scores, test statistics). */
export function formatDecimal(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined) return '—'
  return new Intl.NumberFormat(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits }).format(value)
}

/** Display a raw sheet cell: keep strings as-is, show booleans as TRUE/FALSE like Sheets. */
export function formatCell(value: CellValue): string {
  if (value === null) return ''
  if (typeof value === 'boolean') return value ? 'TRUE' : 'FALSE'
  if (typeof value === 'number') return numberFormat.format(value)
  return value
}
