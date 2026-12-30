import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { adminSession, fail, mockApi, renderApp, type Call } from '../test/mockApi'
import type { AdminOverview, AdminUser, AdminUserDetail, Page, SyncHealthRow } from '../types/api'
import { AdminOverviewPage } from './AdminOverviewPage'
import { AdminSyncHealthPage } from './AdminSyncHealthPage'
import { AdminUsersPage } from './AdminUsersPage'

const overview: AdminOverview = {
  total_users: 12, active_users: 11, disabled_users: 1, data_sources: 9, connected_sheets: 7, sync_failures: 2,
  failed_syncs_24h: 5, syncing_now: 1, auto_sync: { enabled: true, interval_minutes: 60 },
}  // prettier-ignore

function user(overrides: Partial<AdminUser> & Pick<AdminUser, 'id' | 'full_name' | 'email'>): AdminUser {
  return {
    role: 'USER', is_active: true, created_at: '2026-09-01T09:00:00Z', business_name: `${overrides.full_name}’s shop`, data_sources: 1,
    last_sync_at: new Date(Date.now() - 2 * 60 * 60 * 1000).toISOString(), ...overrides,
  }  // prettier-ignore
}

const USERS: AdminUser[] = [
  user({ id: 2, full_name: 'Alice Baker', email: 'alice@example.com', business_name: 'Alice’s Bakery' }),
  user({ id: 3, full_name: 'Bob Clerk', email: 'bob@example.com', is_active: false, business_name: 'Bob’s Stationery', last_sync_at: null }),
  user({ id: 99, full_name: 'Ada Admin', email: 'admin@example.com', role: 'ADMIN', business_name: null, data_sources: 0, last_sync_at: null }),
  user({ id: 98, full_name: 'Second Admin', email: 'second@example.com', role: 'ADMIN', business_name: null, data_sources: 0, last_sync_at: null }),
]

const page = <T,>(items: T[], total = items.length, pageNumber = 1): Page<T> => ({ items, total, page: pageNumber, page_size: 25 })

const detail: AdminUserDetail = {
  ...USERS[0],
  business_type: 'Food & Beverage',
  sources: [
    { id: 7, spreadsheet_name: 'Bakery Sales', sheet_name: 'Sales', connection_status: 'ERROR', sync_status: 'FAILED', last_sync_at: null,
      error: 'Google Sheet permission was revoked. Your Google account can no longer open this spreadsheet.' },
  ],
}  // prettier-ignore

const HEALTH: SyncHealthRow[] = [
  { data_source_id: 8, user_id: 3, user_name: 'Bob Clerk', user_email: 'bob@example.com', business_name: 'Bob’s Stationery',
    spreadsheet_name: 'Stationery 2026', sheet_name: 'Orders', connection_status: 'ERROR', status: 'FAILED', last_sync_at: null,
    last_attempt_at: '2026-10-08T11:00:00Z', consecutive_failures: 3,
    error: 'Google Sheet permission was revoked. Your Google account can no longer open this spreadsheet.' },
  { data_source_id: 7, user_id: 2, user_name: 'Alice Baker', user_email: 'alice@example.com', business_name: 'Alice’s Bakery',
    spreadsheet_name: 'Bakery Sales', sheet_name: 'Sales', connection_status: 'CONNECTED', status: 'SUCCESS',
    last_sync_at: new Date(Date.now() - 5 * 60 * 1000).toISOString(), last_attempt_at: null, consecutive_failures: 0, error: null },
]  // prettier-ignore

const of = (calls: Call[], method: string, path: string) => calls.filter((call) => call.method === method && call.path === path)
const tile = (label: string) => screen.getByText(label).closest('.rounded-2xl') as HTMLElement

afterEach(() => vi.unstubAllGlobals())

describe('Admin overview', () => {
  it('shows total users, active users, connected sheets and sync failures', async () => {
    mockApi({ 'GET /api/admin/overview': overview })
    renderApp(<AdminOverviewPage />, '/admin', adminSession)
    expect(await screen.findByRole('heading', { level: 1, name: 'Overview' })).toBeInTheDocument()
    await screen.findByText('Total users')
    expect(tile('Total users')).toHaveTextContent('12')
    expect(tile('Active users')).toHaveTextContent(/11.*1 disabled/)
    expect(tile('Connected sheets')).toHaveTextContent(/7.*of 9 data sources/)
    expect(tile('Sync failures')).toHaveTextContent(/2.*5 failed attempts in the last 24 hours/)
    expect(screen.getByText(/Every connected sheet is checked automatically every hour\. 1 syncing right now\./)).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Sync Health' })).toHaveAttribute('href', '/admin/sync?status=FAILED')
    expect(screen.getByText(/Business sales data is not shown here/)).toBeInTheDocument()
  })

  it('reads well when nothing is wrong', async () => {
    mockApi({ 'GET /api/admin/overview': { ...overview, disabled_users: 0, active_users: 12, sync_failures: 0, failed_syncs_24h: 0, syncing_now: 0, auto_sync: { enabled: false, interval_minutes: 0 } } })
    renderApp(<AdminOverviewPage />, '/admin', adminSession)
    await screen.findByText('Total users')
    expect(tile('Sync failures')).toHaveTextContent(/0.*Every data source synchronised at its last attempt/)
    expect(screen.getByText(/Scheduled synchronisation is switched off on this server/)).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Sync Health' })).toHaveAttribute('href', '/admin/sync')
  })

  it('shows a load error with a retry', async () => {
    mockApi({ 'GET /api/admin/overview': [fail(503, 'DATABASE_ERROR', 'We couldn’t load your data right now.'), overview] })
    renderApp(<AdminOverviewPage />, '/admin', adminSession)
    expect(await screen.findByText('We couldn’t load your data right now.')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(await screen.findByText('Total users')).toBeInTheDocument()
  })
})

describe('Admin users', () => {
  function open(routes: Record<string, unknown> = {}, entry = '/admin/users') {
    const calls = mockApi({ 'GET /api/admin/users': page(USERS), ...routes })
    renderApp(<AdminUsersPage />, entry, adminSession)
    return calls
  }
  const row = (name: string) => screen.getByText(name).closest('tr') as HTMLElement

  it('lists name, email, business, status, joined date and last sync', async () => {
    open()
    const table = await screen.findByRole('table', { name: 'Users' })
    expect(within(table).getAllByRole('columnheader').map((cell) => cell.textContent)).toEqual([
      'Name', 'Email', 'Business', 'Status', 'Joined Date', 'Last Sync', 'Actions',
    ])  // prettier-ignore
    expect(row('Alice Baker')).toHaveTextContent(/alice@example\.com.*Alice’s Bakery.*Active.*2 hours ago/)
    expect(row('Bob Clerk')).toHaveTextContent(/Bob’s Stationery.*Disabled.*never/)
    expect(within(row('Bob Clerk')).getByRole('button', { name: 'Enable Bob Clerk' })).toBeInTheDocument()
  })

  it('views a user: the account and its data sources, not its sales', async () => {
    const calls = open({ 'GET /api/admin/users/2': detail })
    await userEvent.click(await screen.findByRole('button', { name: 'View Alice Baker' }))
    const panel = (await screen.findByText(/alice@example\.com · joined/)).closest('.rounded-2xl') as HTMLElement
    expect(panel).toHaveTextContent(/Business type\s*Food & Beverage/)
    expect(panel).not.toHaveTextContent(/Google\s*(Connected|Not connected)/)
    const sources = within(panel).getByRole('table', { name: 'Data sources of this user' })
    expect(sources).toHaveTextContent(/Bakery Sales · Sales.*Sync failed.*Google Sheet permission was revoked/)
    expect(of(calls, 'GET', '/api/admin/users/2')).toHaveLength(1)
    await userEvent.click(within(panel).getByRole('button', { name: 'Close' }))
    expect(screen.queryByText(/alice@example\.com · joined/)).not.toBeInTheDocument()
  })

  it('disables and re-enables an account', async () => {
    const calls = open({
      'PATCH /api/admin/users/2': { ...detail, is_active: false },
      'PATCH /api/admin/users/3': { ...detail, id: 3, is_active: true },
    })
    await userEvent.click(await screen.findByRole('button', { name: 'Disable Alice Baker' }))
    expect(await screen.findByText(/Alice Baker was disabled: they are signed out and their sheets are no longer synchronised\./)).toBeInTheDocument()
    expect(of(calls, 'PATCH', '/api/admin/users/2')[0].body).toEqual({ is_active: false })
    await waitFor(() => expect(of(calls, 'GET', '/api/admin/users').length).toBeGreaterThan(1)) // the list was reloaded

    await userEvent.click(screen.getByRole('button', { name: 'Enable Bob Clerk' }))
    expect(await screen.findByText('Bob Clerk can sign in again.')).toBeInTheDocument()
    expect(of(calls, 'PATCH', '/api/admin/users/3')[0].body).toEqual({ is_active: true })
  })

  it('deletes only after an explicit confirmation', async () => {
    const calls = open({ 'DELETE /api/admin/users/2': null })
    await userEvent.click(await screen.findByRole('button', { name: 'Delete Alice Baker' }))
    expect(of(calls, 'DELETE', '/api/admin/users/2')).toHaveLength(0)
    await userEvent.click(within(row('Alice Baker')).getByRole('button', { name: 'Cancel' }))
    expect(of(calls, 'DELETE', '/api/admin/users/2')).toHaveLength(0)

    await userEvent.click(screen.getByRole('button', { name: 'Delete Alice Baker' }))
    await userEvent.click(within(row('Alice Baker')).getByRole('button', { name: 'Delete account and all its data' }))
    expect(await screen.findByText(/Alice Baker’s account and all of its data were deleted\./)).toBeInTheDocument()
    expect(of(calls, 'DELETE', '/api/admin/users/2')).toHaveLength(1)
  })

  it('does not offer to disable or delete administrators or yourself', async () => {
    open()
    await screen.findByRole('table', { name: 'Users' })
    for (const name of ['Ada Admin', 'Second Admin']) {
      expect(within(row(name)).getByRole('button', { name: `Disable ${name}` })).toBeDisabled()
      expect(within(row(name)).getByRole('button', { name: `Delete ${name}` })).toBeDisabled()
      expect(within(row(name)).getByRole('button', { name: `View ${name}` })).toBeEnabled()
    }
    expect(within(row('Ada Admin')).getByRole('button', { name: 'Delete Ada Admin' })).toHaveAttribute('title', 'This is your own account.')
    expect(within(row('Second Admin')).getByRole('button', { name: 'Delete Second Admin' })).toHaveAttribute(
      'title', 'Administrator accounts are changed from the server command line.',
    )  // prettier-ignore
  })

  it('shows what the server refused', async () => {
    open({ 'PATCH /api/admin/users/2': fail(403, 'ADMIN_PROTECTED', 'Administrator accounts can only be changed from the server command line.') })
    await userEvent.click(await screen.findByRole('button', { name: 'Disable Alice Baker' }))
    expect(await screen.findByText('Administrator accounts can only be changed from the server command line.')).toBeInTheDocument()
  })

  it('searches on the server and pages through the results', async () => {
    const calls = open({
      'GET /api/admin/users': (call: Call) =>
        call.query.get('search') === 'alice' ? page([USERS[0]]) : page(USERS.slice(0, 2), 60, Number(call.query.get('page') ?? 1)),
    })
    expect(await screen.findByText('Showing 1–25 of 60 users')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Previous' })).toBeDisabled()
    await userEvent.click(screen.getByRole('button', { name: 'Next' }))
    expect(await screen.findByText('Showing 26–50 of 60 users')).toBeInTheDocument()
    expect(screen.getByText('Page 2 of 3')).toBeInTheDocument()
    expect(of(calls, 'GET', '/api/admin/users').at(-1)?.query.get('page')).toBe('2')

    await userEvent.type(screen.getByRole('searchbox', { name: 'Search users' }), 'alice')
    await userEvent.click(screen.getByRole('button', { name: 'Search' }))
    await waitFor(() => expect(screen.queryByText('Bob Clerk')).not.toBeInTheDocument())
    const last = of(calls, 'GET', '/api/admin/users').at(-1)
    expect([last?.query.get('search'), last?.query.get('page'), last?.query.get('page_size')]).toEqual(['alice', '1', '25'])
    expect(screen.queryByText(/Showing/)).not.toBeInTheDocument() // one page: no pager
  })

  it('says when a search finds nobody', async () => {
    open({ 'GET /api/admin/users': page([]) }, '/admin/users?search=zed')
    expect(await screen.findByText('No users match “zed”.')).toBeInTheDocument()
  })
})

describe('Admin sync health', () => {
  function open(routes: Record<string, unknown> = {}, entry = '/admin/sync') {
    const calls = mockApi({ 'GET /api/admin/sync-health': page(HEALTH), ...routes })
    renderApp(<AdminSyncHealthPage />, entry, adminSession)
    return calls
  }

  it('lists user, data source, last sync, status and error, problems first', async () => {
    open()
    const table = await screen.findByRole('table', { name: 'Sync health by data source' })
    expect(within(table).getAllByRole('columnheader').map((cell) => cell.textContent)).toEqual([
      'User', 'Data Source', 'Last Sync', 'Status', 'Error',
    ])  // prettier-ignore
    const rows = within(table).getAllByRole('row')
    expect(rows[1]).toHaveTextContent(/Bob Clerk.*bob@example\.com · Bob’s Stationery.*Stationery 2026 · Orders.*never.*Sync failed.*3 in a row.*Google Sheet permission was revoked/)
    expect(rows[2]).toHaveTextContent(/Alice Baker.*Bakery Sales · Sales.*5 minutes ago.*Connected.*—/)
  })

  it('filters by status on the server', async () => {
    const calls = open({ 'GET /api/admin/sync-health': (call: Call) => (call.query.get('status') === 'FAILED' ? page([HEALTH[0]]) : page(HEALTH)) })
    await screen.findByText('Alice Baker')
    await userEvent.selectOptions(screen.getByRole('combobox', { name: 'Show' }), 'FAILED')
    await waitFor(() => expect(screen.queryByText('Alice Baker')).not.toBeInTheDocument())
    expect(screen.getByText('Bob Clerk')).toBeInTheDocument()
    expect(of(calls, 'GET', '/api/admin/sync-health').at(-1)?.query.get('status')).toBe('FAILED')
  })

  it('opens already filtered from a link, and says when nothing is failing', async () => {
    const calls = open({ 'GET /api/admin/sync-health': page([]) }, '/admin/sync?status=FAILED')
    expect(await screen.findByText('No data source is failing to synchronise.')).toBeInTheDocument()
    expect(screen.getByRole('combobox', { name: 'Show' })).toHaveValue('FAILED')
    expect(of(calls, 'GET', '/api/admin/sync-health')[0].query.get('status')).toBe('FAILED')
  })

  it('ignores a status that does not exist', async () => {
    const calls = open({}, '/admin/sync?status=BROKEN')
    await screen.findByText('Alice Baker')
    expect(of(calls, 'GET', '/api/admin/sync-health')[0].query.get('status')).toBeNull()
  })
})
