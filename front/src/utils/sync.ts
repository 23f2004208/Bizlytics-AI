import type { ConnectionStatus, SyncRun, SyncStatus, DataSourceProvider } from '../types/api'
import { formatNumber } from './format'

export type StatusTone = 'neutral' | 'success' | 'warning' | 'error' | 'info'

/**
 * One status for a data source, from its connection and its last sync. Disconnected
 * wins (nothing is being synchronised), then what is happening now, then problems.
 */
export function sourceStatus(
  connection: ConnectionStatus,
  sync: SyncStatus,
  syncing = false,
): { label: string; tone: StatusTone } {
  if (connection === 'DISCONNECTED') return { label: 'Disconnected', tone: 'neutral' }
  if (syncing || sync === 'SYNCING') return { label: 'Syncing…', tone: 'info' }
  if (sync === 'FAILED') return { label: 'Sync failed', tone: 'error' }
  if (connection === 'ERROR') return { label: 'Needs attention', tone: 'error' }
  if (connection === 'PENDING') return { label: 'Validated · not imported', tone: 'info' }
  return { label: 'Connected', tone: 'success' }
}

function rows(count: number, word: string): string {
  return `${formatNumber(count)} ${word} ${count === 1 ? 'row' : 'rows'}`
}

/** What a finished sync found, in words — from the counts the server compared, never estimated. */
export function describeChanges(run: SyncRun): string {
  if (run.changed === false) return 'No changes since the last sync.'
  const parts = [
    run.new_rows ? rows(run.new_rows, 'new') : null,
    run.updated_rows ? rows(run.updated_rows, 'updated') : null,
    run.removed_rows ? rows(run.removed_rows, 'removed') : null,
  ].filter(Boolean)
  if (parts.length === 0) return 'The sheet’s columns or settings changed, so its data was processed again.'
  return `${parts.join(', ')}.`
}

/** Rows of the sheet that cleaning set aside, if any. */
export function describeSetAside(run: SyncRun): string | null {
  const duplicates = run.duplicate_rows ?? 0
  const invalid = run.failed_rows ?? 0
  if (duplicates === 0 && invalid === 0) return null
  const parts = [
    duplicates ? `${formatNumber(duplicates)} duplicate ${duplicates === 1 ? 'row' : 'rows'}` : null,
    invalid ? `${formatNumber(invalid)} invalid ${invalid === 1 ? 'row' : 'rows'}` : null,
  ].filter(Boolean)
  return `${parts.join(' and ')} set aside.`
}

const ANALYSIS_LABEL: Record<string, string> = {
  forecast: 'sales forecast',
  product_forecasts: 'product forecasts',
  anomalies: 'anomaly detection',
  products: 'product analytics',
  market_basket: 'market basket',
  customer_segmentation: 'customer segmentation',
  insights: 'AI insights',
}

function names(keys: string[]): string {
  return keys.map((key) => ANALYSIS_LABEL[key] ?? key).join(', ')
}

/** Which stored analytics the sync kept and which it is recalculating in the background. */
export function describeAnalytics(run: SyncRun): string | null {
  if (!run.analytics) return null
  const { kept, recalculated } = run.analytics
  const parts = [
    recalculated.length ? `Being recalculated in the background: ${names(recalculated)}.` : null,
    kept.length ? `Unaffected and kept: ${names(kept)}.` : null,
  ].filter(Boolean)
  return parts.length ? parts.join(' ') : null
}

export function describeAutoSync(enabled: boolean, intervalMinutes: number): string {
  if (!enabled) return 'Automatic sync is off on this server; use Sync Now.'
  if (intervalMinutes % 1440 === 0) {
    const days = intervalMinutes / 1440
    return `Checked automatically every ${days === 1 ? 'day' : `${days} days`}.`
  }
  if (intervalMinutes % 60 === 0) {
    const hours = intervalMinutes / 60
    return `Checked automatically every ${hours === 1 ? 'hour' : `${hours} hours`}.`
  }
  return `Checked automatically every ${intervalMinutes === 1 ? 'minute' : `${intervalMinutes} minutes`}.`
}

/** How each kind of data source is described to the owner. */
export const PROVIDER_LABELS: Record<DataSourceProvider, string> = {
  SHEET_LINK: 'Google Sheets (shared link)',
  FILE_UPLOAD: 'Uploaded file',
}
