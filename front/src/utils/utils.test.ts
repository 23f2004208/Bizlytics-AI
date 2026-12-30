import { describe, expect, it } from 'vitest'
import type { DataSource, OnboardingStatus, Session, SyncRun } from '../types/api'
import { formatCell, formatMoney, formatPeriod, formatSignedPercent, parseDay } from './format'
import { ADMIN_NAV, homePathFor, navigationFor, safeNextPath, USER_NAV } from './navigation'
import { deriveOnboardingSteps, nextOnboardingPath } from './onboarding'
import { describeAnalytics, describeAutoSync, describeChanges, describeSetAside, sourceStatus } from './sync'

const fresh: OnboardingStatus = {
  has_data_source: false,
  has_successful_import: false,
  latest_data_source_id: null,
}

function session(overrides: Partial<Session> = {}): Session {
  return {
    user: { id: 1, full_name: 'Olivia Owner', email: 'o@example.com', role: 'USER', is_active: true, created_at: '' },
    business: { id: 1, business_name: 'Bakery', business_type: null, created_at: '' },
    onboarding: fresh,
    ...overrides,
  }
}

describe('safeNextPath', () => {
  it('allows in-app paths only', () => {
    expect(safeNextPath('/onboarding/google')).toBe('/onboarding/google')
    expect(safeNextPath('https://evil.example')).toBeNull()
    expect(safeNextPath('//evil.example')).toBeNull()
    expect(safeNextPath('/\\evil.example')).toBeNull()
    expect(safeNextPath(null)).toBeNull()
  })
})

describe('homePathFor', () => {
  it('sends new users to onboarding and onboarded users to their dashboard', () => {
    expect(homePathFor(session())).toBe('/onboarding')
    expect(homePathFor(session({ onboarding: { ...fresh, has_successful_import: true } }))).toBe('/dashboard')
  })

  it('sends admins without a business to the admin area', () => {
    const admin = session({ business: null })
    admin.user.role = 'ADMIN'
    expect(homePathFor(admin)).toBe('/admin')
  })
})

describe('navigationFor', () => {
  const labels = (who: Session, path: string) => navigationFor(who, path).map((entry) => entry.label)

  it('gives a business user the five sections of the product', () => {
    expect(labels(session(), '/dashboard')).toEqual(['Dashboard', 'ML Analytics', 'AI Insights', 'Data Source', 'Profile'])
    expect(navigationFor(session(), '/dashboard').map((entry) => entry.to)).toEqual(['/dashboard', '/ml', '/insights', '/data', '/profile'])
  })

  it('gives an administrator the three admin sections', () => {
    const admin = session({ business: null })
    admin.user.role = 'ADMIN'
    expect(labels(admin, '/admin')).toEqual(['Overview', 'Users', 'Sync Health'])
  })

  it('lets an administrator who also runs a business move between the two', () => {
    const both = session()
    both.user.role = 'ADMIN'
    expect(labels(both, '/dashboard')).toEqual(['Dashboard', 'ML Analytics', 'AI Insights', 'Data Source', 'Profile', 'Admin'])
    expect(labels(both, '/admin/users')).toEqual(['Overview', 'Users', 'Sync Health', 'Back to app'])
  })

  it('has no inventory section for anyone', () => {
    const everyLabel = [...USER_NAV, ...ADMIN_NAV].map((entry) => `${entry.label} ${entry.to}`.toLowerCase()).join(' ')
    for (const word of ['inventory', 'stock', 'supplier', 'warehouse', 'purchase', 'restock']) {
      expect(everyLabel).not.toContain(word)
    }
  })
})

describe('sync wording', () => {
  const run = (overrides: Partial<SyncRun>): SyncRun => ({
    id: 1, trigger: 'MANUAL', status: 'SUCCESS', changed: true, rows_total: 100, new_rows: 0, updated_rows: 0, removed_rows: 0,
    duplicate_rows: 0, failed_rows: 0, analytics: null, error_code: null, error_message: null, started_at: '', completed_at: '',
    duration_ms: 1200, ...overrides,
  })  // prettier-ignore

  it('reports exactly what the comparison found', () => {
    expect(describeChanges(run({ changed: false }))).toBe('No changes since the last sync.')
    expect(describeChanges(run({ new_rows: 3 }))).toBe('3 new rows.')
    expect(describeChanges(run({ new_rows: 1, updated_rows: 2, removed_rows: 1 }))).toBe('1 new row, 2 updated rows, 1 removed row.')
    expect(describeChanges(run({}))).toMatch(/columns or settings changed/)
  })

  it('mentions rows set aside only when there are some', () => {
    expect(describeSetAside(run({}))).toBeNull()
    expect(describeSetAside(run({ duplicate_rows: 1, failed_rows: 2 }))).toBe('1 duplicate row and 2 invalid rows set aside.')
    expect(describeSetAside(run({ failed_rows: 1 }))).toBe('1 invalid row set aside.')
  })

  it('says which analytics are recalculated and which were kept', () => {
    expect(describeAnalytics(run({}))).toBeNull()
    expect(describeAnalytics(run({ analytics: { kept: [], recalculated: [] } }))).toBeNull()
    expect(describeAnalytics(run({ analytics: { kept: ['market_basket'], recalculated: ['forecast', 'insights'] } }))).toBe(
      'Being recalculated in the background: sales forecast, AI insights. Unaffected and kept: market basket.',
    )
  })

  it('shows one status per data source', () => {
    expect(sourceStatus('CONNECTED', 'SUCCESS')).toEqual({ label: 'Connected', tone: 'success' })
    expect(sourceStatus('CONNECTED', 'CONNECTED')).toEqual({ label: 'Connected', tone: 'success' })
    expect(sourceStatus('CONNECTED', 'SUCCESS', true).label).toBe('Syncing…')
    expect(sourceStatus('ERROR', 'FAILED').label).toBe('Sync failed')
    expect(sourceStatus('DISCONNECTED', 'FAILED').label).toBe('Disconnected')
    expect(sourceStatus('PENDING', 'CONNECTED').label).toBe('Validated · not imported')
  })

  it('describes the schedule in whole units', () => {
    expect(describeAutoSync(true, 60)).toBe('Checked automatically every hour.')
    expect(describeAutoSync(true, 15)).toBe('Checked automatically every 15 minutes.')
    expect(describeAutoSync(true, 1440)).toBe('Checked automatically every day.')
    expect(describeAutoSync(false, 60)).toMatch(/Automatic sync is off/)
  })
})

describe('deriveOnboardingSteps', () => {
  const states = (status: OnboardingStatus, source: DataSource | null = null) =>
    deriveOnboardingSteps(status, source).map((step) => `${step.key}:${step.state}`)

  it('starts at "Add your sales data" right after registration — no Google step', () => {
    expect(states(fresh)).toEqual(['account:complete', 'source:current', 'import:upcoming', 'preview:upcoming'])
  })

  it('moves to the import step once a source is saved', () => {
    const status = { ...fresh, has_data_source: true }
    expect(states(status)).toContain('source:complete')
    expect(states(status)).toContain('import:current')
  })

  it('flags a failed import', () => {
    const status = { ...fresh, has_data_source: true }
    const failed = { latest_import: { status: 'FAILED' } } as DataSource
    expect(states(status, failed)).toContain('import:attention')
  })

  it('is fully complete after a successful import', () => {
    const done = { ...fresh, has_data_source: true, has_successful_import: true }
    expect(deriveOnboardingSteps(done, null).every((step) => step.state === 'complete')).toBe(true)
  })
})

describe('nextOnboardingPath', () => {
  it('points at the next unfinished step', () => {
    expect(nextOnboardingPath(fresh)).toBe('/onboarding/source')
    expect(nextOnboardingPath({ ...fresh, has_data_source: true })).toBe('/onboarding/source')
    expect(
      nextOnboardingPath({
        ...fresh,
        has_data_source: true,
        has_successful_import: true,
        latest_data_source_id: 7,
      }),
    ).toBe('/data/7')
  })
})


describe('formatCell', () => {
  it('shows raw sheet values like Google Sheets does', () => {
    expect(formatCell(null)).toBe('')
    expect(formatCell(true)).toBe('TRUE')
    expect(formatCell('$78.00')).toBe('$78.00')
    expect(formatCell(1234.5)).toBe(new Intl.NumberFormat().format(1234.5))
  })
})

describe('analytics formatting', () => {
  it('uses the detected currency and never guesses one', () => {
    expect(formatMoney(1234.5, 'INR')).toContain('1,234.50')
    expect(formatMoney(1234.5, 'INR')).toMatch(/₹|INR/)
    expect(formatMoney(1234.5, null)).toBe(new Intl.NumberFormat(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(1234.5))
    expect(formatMoney(null, 'USD')).toBe('—')
  })

  it('signs percentage deltas', () => {
    expect(formatSignedPercent(0.5)).toBe(`+${new Intl.NumberFormat(undefined, { style: 'percent' }).format(0.5)}`)
    expect(formatSignedPercent(-0.25).startsWith('−')).toBe(true)
  })

  it('reads API calendar days without time-zone drift', () => {
    const day = parseDay('2026-01-05')
    expect([day.getFullYear(), day.getMonth(), day.getDate()]).toEqual([2026, 0, 5])
    expect(formatPeriod('2025-12-29', 'week')).toMatch(/^Week of /)
  })
})
