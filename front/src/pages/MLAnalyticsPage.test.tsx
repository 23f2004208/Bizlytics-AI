import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { createMemoryRouter, RouterProvider } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { AuthContext, type AuthContextValue } from '../hooks/useAuth'
import type {
  AnomalyResult,
  BasketResult,
  ForecastMetrics,
  ForecastResult,
  MlModule,
  MlModuleKey,
  MlResult,
  MlStatus,
  ProductsResult,
  SegmentationResult,
  Session,
} from '../types/api'
import { MLAnalyticsPage } from './MLAnalyticsPage'

const session: Session = {
  user: { id: 1, full_name: 'Olivia Owner', email: 'o@example.com', role: 'USER', is_active: true, created_at: '' },
  business: { id: 1, business_name: "Olivia's Bakery", business_type: null, created_at: '' },
  onboarding: { has_data_source: true, has_successful_import: true, latest_data_source_id: 7 },
}

const dataset = {
  data_source_id: 7,
  spreadsheet_name: 'Bakery Sales',
  sheet_name: 'Sales',
  import_id: 3,
  processing_status: 'COMPLETED' as const,
  processed_at: '2026-10-08T10:00:00Z',
}

const LABELS: Record<MlModuleKey, string> = {
  forecast: 'Sales Forecast',
  anomalies: 'Anomaly Detection',
  products: 'Product Analytics',
  market_basket: 'Market Basket',
  customer_segmentation: 'Customer Segmentation',
}

function module(key: MlModuleKey, reason: string | null = null): MlModule {
  const models =
    key === 'forecast'
      ? [
          { key: 'seasonal_naive', label: 'Seasonal naive', applicable: true, reason: null },
          { key: 'arima', label: 'ARIMA', applicable: false, reason: 'Needs at least 50 days of history to train on.' },
        ]
      : key === 'anomalies'
        ? [
            { key: 'isolation_forest', label: 'Isolation Forest', applicable: true, reason: null },
            { key: 'iqr', label: "IQR (Tukey's fences)", applicable: true, reason: null },
          ]
        : []
  return { key, label: LABELS[key], description: `${LABELS[key]} description.`, capability: key, available: reason === null, reason, models: reason ? [] : models }
}

function capabilities(unavailable: Partial<Record<MlModuleKey, string>> = {}) {
  const keys = Object.keys(LABELS) as MlModuleKey[]
  return { dataset, detected_fields: [], capabilities: [], flags: {}, stats: {}, modules: keys.map((key) => module(key, unavailable[key] ?? null)) }
}

function envelope<R, M = Record<string, number | string | null>>(
  analysis: MlModuleKey,
  status: MlStatus,
  extra: Partial<MlResult<R, M>> = {},
): MlResult<R, M> {
  return {
    dataset,
    analysis,
    scope: 'overall',
    status,
    available: status !== 'UNAVAILABLE',
    message: null,
    currency: 'INR',
    request: {},
    model: null,
    metrics: null,
    result: null,
    requested_at: '2026-10-08T10:01:00Z',
    started_at: '2026-10-08T10:01:00Z',
    completed_at: status === 'COMPLETED' ? '2026-10-08T10:01:04Z' : null,
    duration_ms: status === 'COMPLETED' ? 4200 : null,
    ...extra,
  }
}

const forecastResult: ForecastResult = {
  frequency: 'day',
  horizon: 7,
  interval_level: 0.95,
  history: Array.from({ length: 45 }, (_, i) => ({ period: `2026-01-${String((i % 28) + 1).padStart(2, '0')}`, value: 1000 + i })),
  forecast: Array.from({ length: 7 }, (_, i) => ({ period: `2026-02-${15 + i}`, value: 1100 + i, lower: 900, upper: 1300 })),
  total_forecast: 7721,
  previous_total: 7000,
  series: { observations: 45, start: '2026-01-01', end: '2026-02-14', filled_periods: 0, outliers: 0, seasonal_strength: 0.8, trimmed_before: null },
  evaluation: {
    scheme: 'rolling_origin',
    folds: 3,
    test_size: 7,
    test_periods: 21,
    training_periods: 24,
    selection_metric: 'rmse',
    benchmark: { key: 'seasonal_naive', label: 'Seasonal naive', mae: 1245, rmse: 1500, improvement: null },
  },
  candidates: [
    { key: 'seasonal_naive', label: 'Seasonal naive', type: 'benchmark', status: 'selected', reason: null, mae: 1245, rmse: 1500, mape: 0.12, wape: 0.11, mase: 0.9, interval_coverage: 0.9 },
    { key: 'arima', label: 'ARIMA', type: 'time_series', status: 'not_applicable', reason: 'Needs at least 50 days of history to train on; 24 are available.', mae: null, rmse: null, mape: null, wape: null, mase: null, interval_coverage: null },
  ],
  notes: ['1 day in the date range has no recorded sales and was counted as zero sales.'],
  subject: { kind: 'overall' },
}

const forecastMetrics: ForecastMetrics = { mae: 1245, rmse: 1500, mape: 0.12, mape_unavailable_reason: null, wape: 0.11, mase: 0.9, observations: 21, interval_coverage: 0.9 }

const completedForecast = envelope<ForecastResult, ForecastMetrics>('forecast', 'COMPLETED', {
  model: {
    key: 'seasonal_naive',
    name: 'Seasonal naive (repeats the last 7 days)',
    type: 'benchmark',
    reason: 'Seasonal naive had the lowest error (RMSE) of the 4 models tested on the last 21 days of history.',
    parameters: {},
  },
  metrics: forecastMetrics,
  result: forecastResult,
})

const anomalyResult: AnomalyResult = {
  frequency: 'day',
  method: { key: 'isolation_forest', label: 'Isolation Forest', description: 'An ensemble of 200 random trees.', score_label: 'Isolation score (0-1)' },
  methods: [],
  points: [
    { period: '2026-03-06', actual: 500, expected: 480, severity: null },
    { period: '2026-03-07', actual: 4200, expected: 900, severity: 'high' },
  ],
  anomalies: [
    {
      period: '2026-03-07',
      actual: 4200,
      expected: 900,
      difference: 3300,
      difference_pct: 3.6667,
      score: 0.87,
      severity: 'high',
      direction: 'spike',
      explanation: 'Sales were 367% higher than expected for a Saturday.',
      drivers: [],
    },
  ],
  summary: { periods: 90, anomalies: 1, spikes: 1, drops: 0, high: 1, medium: 0, low: 0 },
  notes: [],
  data_used: { frequency: 'day', observations: 90, start: '2026-01-05', end: '2026-04-04', measures: ['revenue', 'transactions'] },
}

const productsResult: ProductsResult = {
  total_products: 2,
  total_revenue: 3000,
  unassigned_revenue: 0,
  has_quantity: true,
  date_range: { start: '2026-01-05', end: '2026-04-04' },
  growth_window: { days: 30, current: { start: '2026-03-06', end: '2026-04-04' }, previous: { start: '2026-02-04', end: '2026-03-05' } },
  growth_unavailable_reason: null,
  trend_bucket: 'week',
  products: [
    {
      product_id: 11, name: 'Coffee', category: 'Drinks', rank: 1, revenue: 2000, share: 0.6667, cumulative_share: 0.6667, quantity: 600, average_price: 3.33,
      records: 300, active_days: 90, first_sale: '2026-01-05', last_sale: '2026-04-04',
      growth: { available: true, value: 0.125, current: 900, previous: 800, reason: null },
      trend: { direction: 'rising', tau: 0.6, p_value: 0.01, reason: null },
      series: [{ period: '2026-03-23', revenue: 150 }, { period: '2026-03-30', revenue: 170 }],
      forecast: { available: true, frequency: 'day', reason: null },
    },
    {
      product_id: 12, name: 'Jam', category: 'Pantry', rank: 2, revenue: 1000, share: 0.3333, cumulative_share: 1, quantity: 200, average_price: 5,
      records: 80, active_days: 12, first_sale: '2026-03-20', last_sale: '2026-04-04',
      growth: { available: false, value: null, current: 1000, previous: 0, reason: 'No sales in the earlier period to compare with (new or returning product).' },
      trend: { direction: 'steady', tau: 0.1, p_value: 0.6, reason: null },
      series: [],
      forecast: { available: false, frequency: null, reason: 'Needs sales in at least 21 days; this dataset has 12.' },
    },
  ],
  highlights: { top_seller: { name: 'Coffee', share: 0.6667 }, biggest_gain: { name: 'Coffee', change: 100, growth: 0.125 }, biggest_decline: null },
  notes: [],
}  // prettier-ignore

const basketResult: BasketResult = {
  rules: [
    {
      antecedents: ['Coffee'],
      consequents: ['Muffin'],
      support: 0.12,
      confidence: 0.68,
      lift: 1.8,
      count: 48,
      antecedent_support: 0.18,
      consequent_support: 0.38,
      p_value: 0.0001,
      explanation:
        '12% of transactions (48 of 400) contain Coffee together with Muffin. When a transaction includes Coffee, it also includes Muffin 68% of the time, 1.8 times as often as Muffin appears in transactions overall. This shows the products are bought together; it does not show that buying one causes buying the other.',
    },
  ],
  frequent_pairs: [{ items: ['Bread', 'Milk'], support: 0.05, count: 20, lift: 1.0, significant: false }],
  transactions: 400,
  multi_item_transactions: 250,
  average_basket_size: 1.9,
  caveat: 'This shows the products are bought together; it does not show that buying one causes buying the other.',
  notes: [],
  data_used: { transactions: 400, multi_item_transactions: 250, products: 7 },
}

function segmentation(clustered: boolean): SegmentationResult {
  const quartiles = { min: 0, q1: 2, median: 9, q3: 40, max: 89 }
  return {
    clustered,
    rfm: { customers: 48, repeat_customers: 40, repeat_share: 0.8333, reference_date: '2026-04-04', frequency_basis: 'transactions', recency_days: quartiles, frequency: quartiles, monetary: quartiles, total_revenue: 3000 },
    segments: clustered
      ? [
          {
            cluster: 0, label: 'High-value customers', description: 'The median customer in this group spends about 3.2x the median customer.',
            levels: { recency: 'high', frequency: 'high', monetary: 'high' }, customers: 14, customer_share: 0.2917, revenue: 1950, revenue_share: 0.65,
            median_recency_days: 1, median_frequency: 18, median_monetary: 162.5, average_order_value: 8,
          },
          {
            cluster: 1, label: 'Low-engagement customers', description: 'The median customer in this group has not bought for longer than most.',
            levels: { recency: 'low', frequency: 'typical', monetary: 'typical' }, customers: 34, customer_share: 0.7083, revenue: 1050, revenue_share: 0.35,
            median_recency_days: 28, median_frequency: 4, median_monetary: 35.25, average_order_value: 7,
          },
        ]
      : [],
    k_candidates: [{ k: 2, silhouette: clustered ? 0.48 : 0.18, inertia: 60, smallest_cluster: 14 }],
    silhouette: clustered
      ? { score: 0.48, quality: 'weak', interpretation: 'The structure is weak: the groups overlap noticeably and could partly be artificial.' }
      : { score: 0.18, quality: 'none', interpretation: 'No substantial structure was found.' },
    top_customers: [{ customer: 'R04', last_purchase: '2026-04-04', recency_days: 0, frequency: 36, monetary: 310, segment: clustered ? 'High-value customers' : null }],
    notes: [],
  }
}  // prettier-ignore

interface Backend {
  capabilities?: unknown
  /** GET responses per path; an array is consumed one response per request (the last one repeats). */
  get?: Record<string, unknown | unknown[]>
  post?: Record<string, unknown>
  status?: number
}

function mockApi(backend: Backend) {
  const calls: { method: string; path: string; query: URLSearchParams; body: unknown }[] = []
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: string, init?: RequestInit) => {
      const url = new URL(input, 'http://localhost')
      const method = init?.method ?? 'GET'
      calls.push({ method, path: url.pathname, query: url.searchParams, body: init?.body ? JSON.parse(String(init.body)) : null })
      const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })
      if (url.pathname === '/api/data-sources') return json([])
      if (url.pathname === '/api/ml/capabilities') {
        return backend.status ? json(backend.capabilities, backend.status) : json(backend.capabilities ?? capabilities())
      }
      const table = method === 'POST' ? backend.post : backend.get
      const entry = table?.[url.pathname]
      if (entry === undefined) return json({ error: { code: 'NOT_FOUND', message: 'Not found' } }, 404)
      if (Array.isArray(entry)) return json(entry.length > 1 ? entry.shift() : entry[0])
      return json(entry, method === 'POST' ? 202 : 200)
    }),
  )
  return calls
}

function renderPage(entry = '/ml') {
  const auth: AuthContextValue = { status: 'authenticated', session, login: vi.fn(), register: vi.fn(), logout: vi.fn(), refresh: vi.fn(), setSession: vi.fn() }
  const router = createMemoryRouter([{ path: '/ml', element: <MLAnalyticsPage /> }], { initialEntries: [entry] })
  render(
    <AuthContext.Provider value={auth}>
      <RouterProvider router={router} />
    </AuthContext.Provider>,
  )
  return router
}

afterEach(() => vi.unstubAllGlobals())

describe('MLAnalyticsPage shows only what the dataset supports', () => {
  it('offers a tab for each applicable module and explains the others', async () => {
    mockApi({
      capabilities: capabilities({ customer_segmentation: 'Customer ID was not detected.', market_basket: 'Transaction ID was not detected.' }),
      get: { '/api/ml/forecast': completedForecast },
    })
    renderPage()

    const tabs = await screen.findByRole('tablist', { name: 'ML analyses available for this dataset' })
    expect(within(tabs).getAllByRole('tab').map((tab) => tab.textContent)).toEqual(['Sales Forecast', 'Anomaly Detection', 'Product Analytics'])
    expect(within(tabs).queryByRole('tab', { name: 'Customer Segmentation' })).not.toBeInTheDocument()

    const unavailable = screen.getByRole('heading', { name: 'Not available for this dataset' }).closest('.rounded-2xl') as HTMLElement
    expect(within(unavailable).getByText('Customer Segmentation')).toBeInTheDocument()
    expect(within(unavailable).getByText('Customer ID was not detected.')).toBeInTheDocument()
    expect(within(unavailable).getByText('Transaction ID was not detected.')).toBeInTheDocument()
  })

  it('explains when nothing can be analysed, without drawing anything', async () => {
    const reasons = Object.fromEntries((Object.keys(LABELS) as MlModuleKey[]).map((key) => [key, 'Needs at least 21 dates with sales; this dataset has 5.']))
    const calls = mockApi({ capabilities: capabilities(reasons) })
    renderPage()
    expect(await screen.findByText('No ML analysis fits this dataset yet')).toBeInTheDocument()
    expect(screen.queryByRole('tablist')).not.toBeInTheDocument()
    expect(screen.getAllByText('Needs at least 21 dates with sales; this dataset has 5.')).toHaveLength(5)
    expect(calls.filter((call) => call.path.startsWith('/api/ml/') && call.path !== '/api/ml/capabilities')).toEqual([])
  })

  it('points to onboarding when no data has been analysed', async () => {
    mockApi({ status: 404, capabilities: { error: { code: 'NO_DATASET', message: 'No analysed sales data yet.' } } })
    renderPage()
    expect(await screen.findByText('No sales data analysed yet')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Connect your sales data' })).toHaveAttribute('href', '/onboarding')
  })
})

describe('Sales forecast', () => {
  it('shows the model, why it was chosen, the data, the metrics and the timestamp', async () => {
    const calls = mockApi({ get: { '/api/ml/forecast': completedForecast } })
    renderPage()

    expect(await screen.findByText('Forecast sales, next 7 days')).toBeInTheDocument()
    expect(screen.getByText(/\+10\.3% vs the last 7 days/)).toBeInTheDocument()

    const info = screen.getByRole('heading', { name: 'Forecasting model' }).closest('.rounded-2xl') as HTMLElement
    expect(within(info).getByText('Seasonal naive (repeats the last 7 days)')).toBeInTheDocument()
    expect(within(info).getByText(/had the lowest error \(RMSE\) of the 4 models tested/)).toBeInTheDocument()
    expect(within(info).getByText(/45 days of daily sales/)).toBeInTheDocument()
    expect(within(info).getByText(/MAE ₹1,245\.00/)).toBeInTheDocument()
    expect(within(info).getByText(/the last 21 days, which the model did not see/)).toBeInTheDocument()
    expect(within(info).getByText(/took 4\.2 s/)).toBeInTheDocument()

    // A stored forecast is shown as it is: nothing is trained on page load.
    expect(calls.filter((call) => call.method === 'POST')).toEqual([])
  })

  it('lists every model considered, including why some were not used', async () => {
    mockApi({ get: { '/api/ml/forecast': completedForecast } })
    renderPage()
    const table = await screen.findByRole('table', { name: 'Forecasting models considered' })
    const rows = within(table).getAllByRole('row')
    expect(within(rows[1]).getByText('Selected')).toBeInTheDocument()
    expect(within(rows[2]).getByText('Not applicable')).toBeInTheDocument()
    expect(within(rows[2]).getByText(/Needs at least 50 days of history/)).toBeInTheDocument()
  })

  it('has a table view of the forecast with its interval', async () => {
    mockApi({ get: { '/api/ml/forecast': completedForecast } })
    renderPage()
    await userEvent.click(await screen.findByRole('button', { name: 'Show Sales forecast as a table' }))
    const table = await screen.findByRole('table', { name: 'Actual and forecast sales by period' })
    expect(within(table).getAllByRole('columnheader').map((cell) => cell.textContent)).toEqual(['Period', 'Actual', 'Forecast', 'Low', 'High'])
    expect(within(table).getAllByText('₹900.00')).toHaveLength(7)
  })

  it('trains once on the first visit, shows progress, then the result', async () => {
    const calls = mockApi({
      get: { '/api/ml/forecast': [envelope('forecast', 'NOT_RUN'), envelope('forecast', 'RUNNING'), completedForecast] },
      post: { '/api/ml/forecast': envelope('forecast', 'PENDING') },
    })
    renderPage()
    expect(await screen.findByText('Testing forecasting models on your sales history…')).toBeInTheDocument()
    expect(screen.getByText(/runs in the background and is saved/)).toBeInTheDocument()
    expect(await screen.findByText('Forecast sales, next 7 days', {}, { timeout: 4500 })).toBeInTheDocument()
    const posts = calls.filter((call) => call.method === 'POST')
    expect(posts).toHaveLength(1)
    expect(posts[0].body).toEqual({ data_source_id: 7, horizon: null, model: 'auto', product_id: null, force: false })
  })

  it('says plainly when there is not enough history, and trains nothing', async () => {
    const calls = mockApi({
      get: {
        '/api/ml/forecast': envelope('forecast', 'UNAVAILABLE', {
          message: 'There is not enough historical data to produce a reliable forecast. Needs sales in at least 21 days; this dataset has 9.',
        }),
      },
    })
    renderPage()
    expect(await screen.findByText('Forecast unavailable')).toBeInTheDocument()
    expect(screen.getByText(/There is not enough historical data to produce a reliable forecast\./)).toBeInTheDocument()
    expect(screen.queryByText(/Forecast sales, next/)).not.toBeInTheDocument()
    expect(calls.filter((call) => call.method === 'POST')).toEqual([])
  })

  it('contains a failure and offers to run again', async () => {
    const calls = mockApi({
      get: { '/api/ml/forecast': envelope('forecast', 'FAILED', { message: 'The analysis could not be completed. Please try again.' }) },
      post: { '/api/ml/forecast': completedForecast },
    })
    renderPage()
    expect(await screen.findByText('Forecast could not be completed')).toBeInTheDocument()
    expect(screen.getByText('The analysis could not be completed. Please try again.')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Run again' }))
    expect(await screen.findByText('Forecast sales, next 7 days')).toBeInTheDocument()
    expect(calls.find((call) => call.method === 'POST')?.body).toMatchObject({ force: true })
  })

  it('retrains with the chosen options and disables models the data cannot support', async () => {
    const calls = mockApi({ get: { '/api/ml/forecast': completedForecast }, post: { '/api/ml/forecast': completedForecast } })
    renderPage()
    const model = await screen.findByLabelText('Model')
    expect(within(model).getByRole('option', { name: 'ARIMA — not applicable' })).toBeDisabled()
    await userEvent.selectOptions(screen.getByLabelText('Forecast length'), '14')
    await userEvent.selectOptions(model, 'seasonal_naive')
    await userEvent.click(screen.getByRole('button', { name: 'Update forecast' }))
    await screen.findByText('Forecast sales, next 7 days')
    expect(calls.find((call) => call.method === 'POST')?.body).toEqual({ data_source_id: 7, horizon: 14, model: 'seasonal_naive', product_id: null, force: true })
  })
})

describe('Anomaly detection', () => {
  it('lists each unusual period with actual, expected, score, severity and an explanation', async () => {
    const result = envelope<AnomalyResult>('anomalies', 'COMPLETED', {
      model: { key: 'isolation_forest', name: 'Isolation Forest', type: 'anomaly_detection', reason: 'There are 90 days of history.', parameters: {} },
      result: anomalyResult,
    })
    const calls = mockApi({ get: { '/api/ml/forecast': completedForecast, '/api/ml/anomalies': result } })
    renderPage('/ml?tab=anomalies')

    const table = await screen.findByRole('table', { name: 'Periods with unusual sales' })
    expect(within(table).getAllByRole('columnheader').map((cell) => cell.textContent)).toEqual([
      'Date', 'Actual', 'Expected', 'Difference', 'Isolation score (0-1)', 'Severity', 'What happened',
    ])  // prettier-ignore
    const row = within(table).getAllByRole('row')[1]
    expect(within(row).getByText('₹4,200.00')).toBeInTheDocument()
    expect(within(row).getByText('₹900.00')).toBeInTheDocument()
    expect(within(row).getByText('0.87')).toBeInTheDocument()
    expect(within(row).getByText('High')).toBeInTheDocument()
    expect(within(row).getByText('Sales were 367% higher than expected for a Saturday.')).toBeInTheDocument()
    expect(screen.getByText(/There is no accuracy score/)).toBeInTheDocument()

    await userEvent.selectOptions(screen.getByLabelText('Detection method'), 'iqr')
    await screen.findByRole('table', { name: 'Periods with unusual sales' })
    expect(calls.filter((call) => call.path === '/api/ml/anomalies').map((call) => call.query.get('method'))).toEqual(['auto', 'iqr'])
  })

  it('says so when nothing unusual was found', async () => {
    const clean = { ...anomalyResult, anomalies: [], summary: { ...anomalyResult.summary, anomalies: 0, spikes: 0, high: 0 } }
    mockApi({
      get: {
        '/api/ml/anomalies': envelope<AnomalyResult>('anomalies', 'COMPLETED', {
          model: { key: 'iqr', name: 'IQR', type: 'anomaly_detection', reason: 'Few values.', parameters: {} },
          result: clean,
        }),
      },
    })
    renderPage('/ml?tab=anomalies')
    expect(await screen.findByText(/Nothing unusual was found/)).toBeInTheDocument()
  })
})

describe('Product analytics', () => {
  const result = envelope<ProductsResult>('products', 'COMPLETED', {
    model: { key: 'descriptive', name: 'Sales aggregation with a Mann-Kendall trend test', type: 'descriptive', reason: 'Exact totals.', parameters: {} },
    result: productsResult,
  })

  it('ranks products with contribution, growth and trend', async () => {
    mockApi({ get: { '/api/ml/products': result } })
    renderPage('/ml?tab=products')
    const table = await screen.findByRole('table', { name: 'Product revenue, contribution, growth and trend' })
    const [, coffee, jam] = within(table).getAllByRole('row')
    expect(within(coffee).getByText('Coffee')).toBeInTheDocument()
    expect(within(coffee).getByText('66.7%')).toBeInTheDocument()
    expect(within(coffee).getByText('+12.5%')).toBeInTheDocument()
    expect(within(coffee).getByText('Rising')).toBeInTheDocument()
    // A product with no earlier sales gets no invented growth rate.
    expect(within(jam).getByText('New')).toBeInTheDocument()
    expect(within(jam).getByText('Not enough history')).toBeInTheDocument()
    expect(within(jam).queryByRole('button')).not.toBeInTheDocument()
  })

  it('opens a product-level forecast', async () => {
    const calls = mockApi({ get: { '/api/ml/products': result, '/api/ml/forecast': completedForecast } })
    const router = renderPage('/ml?tab=products')
    await userEvent.click(await screen.findByRole('button', { name: 'Forecast Coffee' }))
    await screen.findByText('Forecast sales, next 7 days')
    expect(router.state.location.search).toBe('?tab=forecast&product=11')
    expect(calls.find((call) => call.path === '/api/ml/forecast')?.query.get('product_id')).toBe('11')
    expect(screen.getByRole('button', { name: 'Total sales' })).toBeInTheDocument()
  })
})

describe('Market basket', () => {
  it('shows each rule with support, confidence, lift and a plain explanation that is not causal', async () => {
    mockApi({
      get: {
        '/api/ml/market-basket': envelope<BasketResult>('market_basket', 'COMPLETED', {
          model: { key: 'apriori', name: 'Apriori', type: 'association_rules', reason: 'Small data.', parameters: { min_support: 0.0125, min_confidence: 0.25, min_lift: 1.1, min_count: 5 } },
          result: basketResult,
        }),
      },
    })
    renderPage('/ml?tab=market_basket')

    const heading = await screen.findByRole('heading', { name: 'Products bought together' })
    const rule = (heading.closest('section') as HTMLElement).querySelector('li') as HTMLElement
    expect(rule).toHaveTextContent('Coffee')
    expect(rule).toHaveTextContent('Muffin')
    expect(within(rule).getByText('Support').nextElementSibling).toHaveTextContent('12%')
    expect(within(rule).getByText('Confidence').nextElementSibling).toHaveTextContent('68%')
    expect(within(rule).getByText('Lift').nextElementSibling).toHaveTextContent('1.8')
    expect(within(rule).getByText(/it does not show that buying one causes buying the other/)).toBeInTheDocument()

    const pairs = screen.getByRole('table', { name: 'Most common product pairs' })
    expect(within(pairs).getByText('Not shown to be')).toBeInTheDocument()
  })

  it('reports honestly when there are no rules', async () => {
    mockApi({
      get: {
        '/api/ml/market-basket': envelope<BasketResult>('market_basket', 'COMPLETED', {
          model: { key: 'apriori', name: 'Apriori', type: 'association_rules', reason: 'Small data.', parameters: {} },
          result: { ...basketResult, rules: [] },
        }),
      },
    })
    renderPage('/ml?tab=market_basket')
    expect(await screen.findByText(/No pair of products is bought together reliably more often than chance/)).toBeInTheDocument()
    expect(screen.getByText(/nothing was invented/)).toBeInTheDocument()
  })
})

describe('Customer segmentation', () => {
  const model = { key: 'kmeans', name: 'K-Means on RFM features (k = 2)', type: 'clustering', reason: '2 groups gave the highest average silhouette (0.48).', parameters: {} }

  it('shows named groups with their figures and the silhouette score', async () => {
    mockApi({ get: { '/api/ml/customer-segmentation': envelope<SegmentationResult>('customer_segmentation', 'COMPLETED', { model, result: segmentation(true) }) } })
    renderPage('/ml?tab=customer_segmentation')

    expect(await screen.findByRole('heading', { name: 'High-value customers' })).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'Low-engagement customers' })).toBeInTheDocument()
    const tile = screen.getByText('Silhouette score').closest('div') as HTMLElement
    expect(within(tile).getByText('0.48')).toBeInTheDocument()
    // Weak separation is said out loud rather than hidden behind confident labels.
    expect(screen.getByText('These groups overlap')).toBeInTheDocument()
    expect(screen.getByRole('table', { name: 'Recency, frequency and monetary value across customers' })).toBeInTheDocument()
    expect(within(screen.getByRole('table', { name: 'Top customers by total spend' })).getByText('R04')).toBeInTheDocument()
  })

  it('shows RFM only when customers do not form groups', async () => {
    const reason = 'K-Means was tried with 2 to 6 groups, but the best average silhouette was only 0.18.'
    mockApi({
      get: {
        '/api/ml/customer-segmentation': envelope<SegmentationResult>('customer_segmentation', 'COMPLETED', {
          model: { ...model, key: 'rfm', name: 'RFM analysis (no clustering)', reason },
          result: segmentation(false),
        }),
      },
    })
    renderPage('/ml?tab=customer_segmentation')
    expect(await screen.findByText('No customer segments are shown')).toBeInTheDocument()
    expect(screen.getAllByText(reason).length).toBeGreaterThan(0)
    expect(screen.queryByRole('heading', { name: 'High-value customers' })).not.toBeInTheDocument()
    expect(screen.getByRole('table', { name: 'Recency, frequency and monetary value across customers' })).toBeInTheDocument()
  })
})
