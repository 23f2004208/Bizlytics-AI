import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { createMemoryRouter, RouterProvider } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { AuthContext, type AuthContextValue } from '../hooks/useAuth'
import type { Capability, DashboardSummary, Metric, Session } from '../types/api'
import { downloadDashboardReport } from '../utils/dashboardReport'
import { DashboardPage } from './DashboardPage'

vi.mock('../utils/dashboardReport', () => ({ downloadDashboardReport: vi.fn(async () => {}) }))

const session: Session = {
  user: { id: 1, full_name: 'Olivia Owner', email: 'o@example.com', role: 'USER', is_active: true, created_at: '' },
  business: { id: 1, business_name: "Olivia's Bakery", business_type: null, created_at: '' },
  onboarding: {
    has_data_source: true,
    has_successful_import: true,
    latest_data_source_id: 7,
  },
}

const dataset = {
  data_source_id: 7,
  spreadsheet_name: 'Bakery Sales',
  sheet_name: 'Sales',
  import_id: 3,
  processing_status: 'COMPLETED' as const,
  processed_at: '2026-10-06T10:00:00Z',
}

const ok = (value: number, extra: Partial<Metric> = {}): Metric => ({ available: true, value, reason: null, ...extra })
const missing = (reason: string): Metric => ({ available: false, value: null, reason })

function summary(withCustomers: boolean): DashboardSummary {
  return {
    dataset,
    date_range: { start: '2026-01-01', end: '2026-02-14', days_with_sales: 45, span_days: 45 },
    currency: null,
    quality: { health_score: 100, health_label: 'Healthy', rows_received: 402, rows_accepted: 402, rows_rejected: 0 },
    metrics: {
      total_revenue: ok(9876.5),
      sales_records: ok(402),
      total_transactions: ok(210),
      average_transaction_value: ok(47.03),
      total_quantity: ok(1005),
      product_count: ok(10),
      category_count: ok(4),
      customer_count: withCustomers ? ok(30) : missing('Customer ID was not detected.'),
      location_count: missing('Location was not detected.'),
      total_discount: missing('Discount was not detected.'),
      revenue_growth: ok(0.125, { window_days: 7 }),
    },
  }
}

function capability(key: string, label: string, available: boolean, reason: string | null = null): Capability {
  return { key, label, description: `${label} description`, group: 'descriptive', requires: [], missing_fields: [], available, reason }
}

function capabilities(withCustomers: boolean) {
  const list = [
    capability('revenue_analysis', 'Revenue Analytics', true),
    capability('sales_trends', 'Sales Trends', true),
    capability('product_analysis', 'Product Analytics', true),
    capability('category_analysis', 'Category Analytics', true),
    capability('location_analysis', 'Location Analytics', false, 'Location was not detected.'),
    capability('customer_analytics', 'Customer Analytics', withCustomers, withCustomers ? null : 'Customer ID was not detected.'),
    capability('customer_segmentation', 'Customer Segmentation', withCustomers, withCustomers ? null : 'Customer ID was not detected.'),
  ]
  return {
    dataset,
    detected_fields: [
      { field: 'date', label: 'Date', detected: true, column: 'Date', method: 'auto', confidence: 1 },
      { field: 'customer_id', label: 'Customer ID', detected: withCustomers, column: withCustomers ? 'Customer_ID' : null, method: withCustomers ? 'auto' : 'none', confidence: withCustomers ? 1 : 0 },
    ],
    capabilities: list,
    flags: Object.fromEntries(list.map((c) => [c.key, c.available])),
    stats: {},
  }
}

const breakdown = (names: string[]) => ({
  dataset,
  currency: null,
  available: true,
  reason: null,
  total: names.length,
  items: names.map((name, i) => ({ name, revenue: 100 * (names.length - i), share: 0.1, quantity: 5, records: 3 })),
  others: null,
  unassigned_revenue: 0,
})

function mockApi(withCustomers: boolean) {
  const calls: string[] = []
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: string) => {
      const url = new URL(input, 'http://localhost')
      calls.push(url.pathname)
      const body = (() => {
        switch (url.pathname) {
          case '/api/data-sources':
            return []
          case '/api/dashboard/summary':
            return summary(withCustomers)
          case '/api/ml/capabilities':
            return capabilities(withCustomers)
          case '/api/dashboard/sales-trend':
            return {
              dataset,
              currency: null,
              granularity: 'day',
              has_transactions: true,
              has_quantity: true,
              points: [
                { period: '2026-01-01', revenue: 200, records: 9, transactions: 4, quantity: 20 },
                { period: '2026-01-02', revenue: 260, records: 11, transactions: 5, quantity: 24 },
              ],
            }
          case '/api/dashboard/products':
            return breakdown(['Croissant', 'Sourdough Loaf'])
          case '/api/dashboard/categories':
            return breakdown(['Bread', 'Pastry'])
          case '/api/dashboard/customers':
            return withCustomers ? breakdown(['C001', 'C002']) : { ...breakdown([]), available: false, reason: 'Customer ID was not detected.' }
          case '/api/dashboard/locations':
            return { ...breakdown([]), available: false, reason: 'Location was not detected.' }
          case '/api/dashboard/distribution':
            return { dataset, currency: null, available: true, reason: null, basis: 'transaction', count: 9, min: 5, max: 90, mean: 40, median: 35, bins: [{ start: 0, end: 50, count: 6 }, { start: 50, end: 100, count: 3 }] }
          default:
            return { error: { code: 'NOT_FOUND', message: 'Not found' } }
        }
      })()
      return new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } })
    }),
  )
  return calls
}

function renderDashboard() {
  const auth: AuthContextValue = {
    status: 'authenticated',
    session,
    login: vi.fn(),
    register: vi.fn(),
    logout: vi.fn(),
    refresh: vi.fn(),
    setSession: vi.fn(),
  }
  const router = createMemoryRouter([{ path: '/dashboard', element: <DashboardPage /> }], { initialEntries: ['/dashboard'] })
  render(
    <AuthContext.Provider value={auth}>
      <RouterProvider router={router} />
    </AuthContext.Provider>,
  )
}

afterEach(() => vi.unstubAllGlobals())

describe('DashboardPage adapts to the dataset', () => {
  it('bakery (no Customer ID): customer analytics is explained, never invented', async () => {
    mockApi(false)
    renderDashboard()

    expect(await screen.findByText('Total revenue')).toBeInTheDocument()
    expect(screen.getByText(/\+12\.5% vs previous 7 days/)).toBeInTheDocument()

    const customersTile = screen.getByText('Customers').closest('div') as HTMLElement
    expect(within(customersTile).getByText('Unavailable')).toBeInTheDocument()
    expect(within(customersTile).getByText('Customer ID was not detected.')).toBeInTheDocument()
    expect(screen.queryByText(/Number of customers/i)).not.toBeInTheDocument()

    const customerCard = screen.getByRole('heading', { name: 'Customer analytics' }).closest('.flex-col') as HTMLElement
    expect(await within(customerCard).findByText('Customer ID was not detected.')).toBeInTheDocument()

    // Location chart is not drawn at all; the capability panel explains why.
    expect(screen.queryByRole('heading', { name: 'Sales by location' })).not.toBeInTheDocument()
    const unavailable = screen.getByRole('heading', { name: /Unavailable \(/ }).closest('section') as HTMLElement
    expect(within(unavailable).getByText('Customer Segmentation')).toBeInTheDocument()
    expect(within(unavailable).getByText('Location Analytics')).toBeInTheDocument()
  })

  it('stationery (with Customer ID): customer metrics and chart appear', async () => {
    const calls = mockApi(true)
    renderDashboard()

    const customersTile = (await screen.findByText('Customers')).closest('div') as HTMLElement
    expect(within(customersTile).getByText('30')).toBeInTheDocument()
    expect(within(customersTile).queryByText('Unavailable')).not.toBeInTheDocument()
    expect(await screen.findByText(/Top customers by revenue/)).toBeInTheDocument()
    const available = screen.getByRole('heading', { name: /^Available \(/ }).closest('section') as HTMLElement
    expect(within(available).getByText('Customer Segmentation')).toBeInTheDocument()
    expect(calls).toContain('/api/dashboard/customers')
  })

  it('every chart offers a table view with the same numbers', async () => {
    mockApi(false)
    renderDashboard()
    const button = await screen.findByRole('button', { name: 'Show Top products as a table' })
    button.click()
    const table = await screen.findByRole('table', { name: 'Revenue by product' })
    expect(within(table).getByText('Croissant')).toBeInTheDocument()
    expect(within(table).getByText('Sourdough Loaf')).toBeInTheDocument()
  })

  it('downloads a PDF report with the sections shown on the page', async () => {
    mockApi(false)
    renderDashboard()
    const button = await screen.findByRole('button', { name: 'Download PDF report' })
    await waitFor(() => expect(button).toBeEnabled())
    fireEvent.click(button)
    await waitFor(() => expect(downloadDashboardReport).toHaveBeenCalledOnce())
    const report = vi.mocked(downloadDashboardReport).mock.calls[0][0]
    expect(report.businessName).toBe("Olivia's Bakery")
    expect(report.trend?.points).toHaveLength(2)
    expect(report.breakdowns.map((b) => b.title)).toEqual(['Top products', 'Category performance', 'Customer analytics'])
    expect(report.distribution?.count).toBe(9)
    await waitFor(() => expect(button).toBeEnabled())

    vi.mocked(downloadDashboardReport).mockRejectedValueOnce(new Error('no canvas'))
    fireEvent.click(button)
    expect(await screen.findByText(/could not be created/)).toBeInTheDocument()
  })

  it('shows an onboarding call to action when nothing has been analysed', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: string) => {
        const path = new URL(input, 'http://localhost').pathname
        if (path === '/api/data-sources') return new Response('[]', { status: 200 })
        return new Response(JSON.stringify({ error: { code: 'NO_DATASET', message: 'No analysed sales data yet.' } }), { status: 404 })
      }),
    )
    renderDashboard()
    expect(await screen.findByText('No sales data analysed yet')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Connect your sales data' })).toHaveAttribute('href', '/onboarding')
    expect(screen.queryByRole('button', { name: 'Download PDF report' })).not.toBeInTheDocument()
  })
})
