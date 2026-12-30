import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { fail, mockApi, renderApp, type Call } from '../test/mockApi'
import type { DataSource, QualityReport, SyncRun, SyncState, SyncStatus } from '../types/api'
import { DataSourcePage } from './DataSourcePage'

const dataset = {
  data_source_id: 7,
  spreadsheet_name: 'Sales 2026',
  sheet_name: 'Sales',
  import_id: 3,
  processing_status: 'COMPLETED' as const,
  processed_at: '2026-10-08T10:00:00Z',
}

function source(overrides: Partial<DataSource> = {}): DataSource {
  return {
    id: 7,
    provider: 'SHEET_LINK',
    spreadsheet_id: '1BakerySales2026',
    spreadsheet_name: 'Sales 2026',
    spreadsheet_url: 'https://docs.google.com/spreadsheets/d/1BakerySales2026/edit',
    sheet_id: 0,
    sheet_name: 'Sales',
    connection_status: 'CONNECTED',
    sync_status: 'SUCCESS',
    row_count: 2438,
    column_count: 8,
    last_sync_at: new Date(Date.now() - 5 * 60 * 1000).toISOString(),
    last_error: null,
    created_at: '2026-10-01T09:00:00Z',
    updated_at: '2026-10-08T10:00:00Z',
    latest_import: {
      id: 3, status: 'SUCCEEDED', row_count: 2438, column_count: 8, header_row_number: 1, skipped_empty_rows: 0, warnings: [],
      error_code: null, error_message: null, started_at: '2026-10-08T09:59:58Z', completed_at: '2026-10-08T10:00:00Z',
      processing_status: 'COMPLETED', processing_error: null, processed_at: '2026-10-08T10:00:00Z',
    },
    ...overrides,
  }  // prettier-ignore
}

const quality: QualityReport = {
  dataset, rows_received: 2438, rows_processed: 2438, rows_accepted: 2300, rows_rejected: 138, duplicate_rows: 38, invalid_records: 100,
  missing_values: 12, missing_value_pct: 0.4, health_score: 92, health_label: 'Healthy',
  components: { validity: 0.95, completeness: 0.99, uniqueness: 0.98 }, issues: [], field_stats: {}, created_at: '2026-10-08T10:00:00Z',
}  // prettier-ignore

const capabilities = { dataset, detected_fields: [], capabilities: [], flags: {}, stats: {}, modules: [] }

function run(overrides: Partial<SyncRun> = {}): SyncRun {
  return {
    id: 11, trigger: 'MANUAL', status: 'SUCCESS', changed: true, rows_total: 2441, new_rows: 3, updated_rows: 0, removed_rows: 0,
    duplicate_rows: 38, failed_rows: 100, analytics: { kept: [], recalculated: ['forecast', 'insights'] }, error_code: null,
    error_message: null, started_at: '2026-10-08T11:00:00Z', completed_at: '2026-10-08T11:00:02Z', duration_ms: 1800, ...overrides,
  }  // prettier-ignore
}

function state(status: SyncStatus, latest: SyncRun | null = null, overrides: Partial<SyncState> = {}): SyncState {
  return {
    data_source_id: 7,
    status,
    connection_status: 'CONNECTED',
    last_sync_at: new Date(Date.now() - 5 * 60 * 1000).toISOString(),
    last_attempt_at: null,
    consecutive_failures: 0,
    auto_sync: { enabled: true, interval_minutes: 60 },
    latest,
    history: latest ? [latest] : [],
    ...overrides,
  }
}

function backend(overrides: Record<string, unknown> = {}) {
  return mockApi({
    'GET /api/data-sources/7': source(),
    'GET /api/data-sources/7/quality': quality,
    'GET /api/ml/capabilities': capabilities,
    'GET /api/data-sources/7/sync': state('SUCCESS'),
    ...overrides,
  })
}

const page = () => renderApp(<DataSourcePage />, '/data/7', undefined, '/data/:dataSourceId')
const card = async () => (await screen.findByRole('heading', { name: 'Connected Source' })).closest('.rounded-2xl') as HTMLElement
const count = (calls: Call[], method: string, path: string) => calls.filter((call) => call.method === method && call.path === path).length

afterEach(() => vi.unstubAllGlobals())

describe('Data Source page: Connected Source', () => {
  it('shows what is connected, its status, size, last sync and data quality', async () => {
    backend()
    page()
    const connected = await card()
    const facts = Object.fromEntries(
      within(connected).getAllByRole('term').map((term) => [term.textContent, term.nextElementSibling?.textContent]),
    )
    await waitFor(() => expect(within(connected).getByText('92%')).toBeInTheDocument())
    expect(facts).toMatchObject({ Spreadsheet: 'Sales 2026', Sheet: 'Sales', Status: 'Connected', Rows: '2,438', Columns: '8', 'Last Sync': '5 minutes ago' })
    expect(within(connected).getByText('Checked automatically every hour.')).toBeInTheDocument()
    for (const name of ['Sync Now', 'Reconnect', 'Disconnect']) {
      expect(within(connected).getByRole('button', { name })).toBeEnabled()
    }
  })

  it('says so when automatic sync is off on the server', async () => {
    backend({ 'GET /api/data-sources/7/sync': state('CONNECTED', null, { auto_sync: { enabled: false, interval_minutes: 0 } }) })
    page()
    expect(await within(await card()).findByText('Automatic sync is off on this server; use Sync Now.')).toBeInTheDocument()
  })
})

describe('Sync Now', () => {
  it('shows the real status while the server syncs, then what the sync found', async () => {
    const done = run()
    const calls = backend({
      'POST /api/data-sources/7/sync': state('SYNCING', run({ status: 'SYNCING', changed: null, new_rows: null, completed_at: null, duration_ms: null })),
      'GET /api/data-sources/7/sync': [state('SUCCESS'), state('SYNCING', run({ status: 'SYNCING', changed: null })), state('SUCCESS', done)],
    })
    page()
    const connected = await card()
    await userEvent.click(within(connected).getByRole('button', { name: 'Sync Now' }))

    expect(await within(connected).findByText('Reading the sheet and comparing it with your stored data…')).toBeInTheDocument()
    expect(within(connected).getByRole('button', { name: 'Syncing…' })).toBeDisabled()
    expect(within(connected).getAllByText('Syncing…').length).toBeGreaterThan(1) // the status badge and fact say it too

    expect(await within(connected).findByText('Sync complete', {}, { timeout: 5000 })).toBeInTheDocument()
    expect(within(connected).getByText(/3 new rows\. 38 duplicate rows and 100 invalid rows set aside\./)).toBeInTheDocument()
    expect(within(connected).getByText('Being recalculated in the background: sales forecast, AI insights.')).toBeInTheDocument()
    expect(within(connected).getByText(/Manual sync · .* · took 1\.8 s/)).toBeInTheDocument()
    expect(count(calls, 'POST', '/api/data-sources/7/sync')).toBe(1)
    // The page reloaded the data source once the sync had finished.
    await waitFor(() => expect(count(calls, 'GET', '/api/data-sources/7')).toBeGreaterThan(1))
  })

  it('says when nothing changed', async () => {
    backend({ 'POST /api/data-sources/7/sync': state('SUCCESS', run({ changed: false, new_rows: 0, analytics: null })) })
    page()
    const connected = await card()
    await userEvent.click(within(connected).getByRole('button', { name: 'Sync Now' }))
    expect(await within(connected).findByText('Already up to date')).toBeInTheDocument()
    expect(within(connected).getByText(/No changes since the last sync\./)).toBeInTheDocument()
    expect(within(connected).queryByText(/recalculated/)).not.toBeInTheDocument()
  })

  it('explains a failure in plain words and offers to try again', async () => {
    const failed = run({
      status: 'FAILED', changed: null, new_rows: null, analytics: null, error_code: 'GOOGLE_PERMISSION_DENIED',
      error_message: 'Google Sheet permission was revoked. Your Google account can no longer open this spreadsheet.',
    })  // prettier-ignore
    const calls = backend({
      'POST /api/data-sources/7/sync': state('FAILED', failed, { connection_status: 'ERROR', consecutive_failures: 1 }),
    })
    page()
    const connected = await card()
    await userEvent.click(within(connected).getByRole('button', { name: 'Sync Now' }))

    const alert = await within(connected).findByRole('alert')
    expect(within(alert).getByText('Sync Failed')).toBeInTheDocument()
    expect(within(alert).getByText('We couldn’t update your sales data. The data you already have is unchanged.')).toBeInTheDocument()
    expect(alert).toHaveTextContent('Reason: Google Sheet permission was revoked. Your Google account can no longer open this spreadsheet.')
    expect(alert).not.toHaveTextContent(/Traceback|Error:|at 0x|\.py/)
    expect(within(connected).getAllByText('Sync failed').length).toBeGreaterThan(0)

    await userEvent.click(within(alert).getByRole('button', { name: 'Try again' }))
    await waitFor(() => expect(count(calls, 'POST', '/api/data-sources/7/sync')).toBe(2))
  })

  it('offers to try again when Google access was the problem, with no link to a Google page', async () => {
    const failed = run({
      status: 'FAILED', changed: null, analytics: null, error_code: 'GOOGLE_REAUTH_REQUIRED',
      error_message: 'Google access has expired or was revoked. Reconnect your Google account.',
    })  // prettier-ignore
    backend({ 'GET /api/data-sources/7/sync': state('FAILED', failed, { consecutive_failures: 2 }) })
    page()
    const alert = await within(await card()).findByRole('alert')
    expect(within(alert).getByRole('button', { name: 'Try again' })).toBeInTheDocument()
    expect(within(alert).queryByRole('link', { name: 'Reconnect Google' })).not.toBeInTheDocument()
  })

  it('reports that a sync is already running instead of starting another', async () => {
    backend({ 'POST /api/data-sources/7/sync': fail(409, 'SYNC_IN_PROGRESS', 'This data source is already being synchronised.') })
    page()
    const connected = await card()
    await userEvent.click(within(connected).getByRole('button', { name: 'Sync Now' }))
    expect(await within(connected).findByText('This data source is already being synchronised.')).toBeInTheDocument()
  })

  it('lists recent syncs', async () => {
    const history = [
      run({ id: 13, changed: false, new_rows: 0, trigger: 'SCHEDULED', analytics: null }),
      run({ id: 12, status: 'FAILED', changed: null, error_message: 'Google Sheets did not respond. The next sync will try again.' }),
      run({ id: 11 }),
    ]
    backend({ 'GET /api/data-sources/7/sync': state('SUCCESS', history[0], { history }) })
    page()
    const connected = await card()
    await userEvent.click(await within(connected).findByText('Sync history (3)'))
    const rows = within(within(connected).getByRole('table', { name: 'Recent syncs' })).getAllByRole('row')
    expect(rows).toHaveLength(4)
    expect(rows[1]).toHaveTextContent(/Schedule.*Success.*No changes since the last sync\./)
    expect(rows[2]).toHaveTextContent(/You.*Failed.*Google Sheets did not respond/)
    expect(rows[3]).toHaveTextContent(/3 new rows\./)
  })
})

describe('Reconnect and Disconnect', () => {
  it('disconnects only after confirmation, and keeps the data', async () => {
    const calls = backend({
      'POST /api/data-sources/7/disconnect': source({ connection_status: 'DISCONNECTED' }),
      'GET /api/data-sources/7': [source(), source({ connection_status: 'DISCONNECTED' })],
      'GET /api/data-sources/7/sync': [state('SUCCESS'), state('SUCCESS', null, { connection_status: 'DISCONNECTED' })],
    })
    page()
    const connected = await card()
    await userEvent.click(within(connected).getByRole('button', { name: 'Disconnect' }))
    expect(within(connected).getByText(/Nothing is deleted: your imported data, dashboard and\s+analytics stay/)).toBeInTheDocument()
    expect(count(calls, 'POST', '/api/data-sources/7/disconnect')).toBe(0)

    await userEvent.click(within(connected).getByRole('button', { name: 'Yes, disconnect' }))
    expect(await within(connected).findByText(/Disconnected\. This sheet is no longer synchronised/)).toBeInTheDocument()
    await waitFor(() => expect(within(connected).getByRole('button', { name: 'Sync Now' })).toBeDisabled())
    expect(within(connected).getAllByText('Disconnected').length).toBeGreaterThan(0)
    expect(within(connected).getByText(/Choose Reconnect to resume/)).toBeInTheDocument()
  })

  it('reconnects by checking the sheet can still be read', async () => {
    const calls = backend({ 'POST /api/data-sources/7/reconnect': source() })
    page()
    const connected = await card()
    await userEvent.click(within(connected).getByRole('button', { name: 'Reconnect' }))
    expect(await within(connected).findByText(/Connection checked: Bizlytics can read this sheet/)).toBeInTheDocument()
    expect(count(calls, 'POST', '/api/data-sources/7/reconnect')).toBe(1)
  })

  it('shows why reconnecting failed, with no link to a Google page', async () => {
    backend({
      'POST /api/data-sources/7/reconnect': fail(409, 'GOOGLE_REAUTH_REQUIRED', 'Your Google authorization has expired or was revoked. Please reconnect your Google account.'),
    })
    page()
    const connected = await card()
    await userEvent.click(within(connected).getByRole('button', { name: 'Reconnect' }))
    expect(await within(connected).findByText(/Your Google authorization has expired or was revoked/)).toBeInTheDocument()
    expect(within(connected).queryByRole('link', { name: 'Reconnect Google' })).not.toBeInTheDocument()
  })
})

describe('Data Source page: an uploaded file', () => {
  const upload = source({ provider: 'FILE_UPLOAD', spreadsheet_url: null, spreadsheet_name: 'Shop sales', sheet_name: 'sales.csv' })

  it('offers a new version instead of Sync Now, and no Google link', async () => {
    backend({ 'GET /api/data-sources/7': upload })
    page()
    const connected = await card()
    expect(within(connected).getByRole('button', { name: 'Upload new version' })).toBeDisabled()
    expect(within(connected).queryByRole('button', { name: 'Sync Now' })).not.toBeInTheDocument()
    expect(screen.queryByRole('link', { name: 'Open in Google Sheets' })).not.toBeInTheDocument()
    expect(screen.getByText(/Uploaded file/)).toBeInTheDocument()
  })

  it('sends the chosen file and reports that it was applied', async () => {
    const calls = backend({ 'GET /api/data-sources/7': upload, 'POST /api/data-sources/7/upload': { data_source: upload } })
    page()
    const connected = await card()
    const file = new File(['Date,Amount\n2026-01-05,10\n'], 'sales-v2.csv', { type: 'text/csv' })
    await userEvent.upload(within(connected).getByLabelText('New version of the file'), file)
    await userEvent.click(within(connected).getByRole('button', { name: 'Upload new version' }))
    expect(await within(connected).findByText(/sales-v2.csv” was compared with your stored data/)).toBeInTheDocument()
    const sent = calls.find((call) => call.method === 'POST' && call.path === '/api/data-sources/7/upload')
    const body = sent?.body as { filename: string; content_base64: string }
    expect(body.filename).toBe('sales-v2.csv')
    expect(atob(body.content_base64)).toContain('2026-01-05,10')
  })
})
