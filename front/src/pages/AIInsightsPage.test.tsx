import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { fail, mockApi, renderApp, type Call } from '../test/mockApi'
import type { AIInsights, AskAnswer, Insight, MlStatus } from '../types/api'
import { AIInsightsPage } from './AIInsightsPage'

const dataset = {
  data_source_id: 7,
  spreadsheet_name: 'Bakery Sales',
  sheet_name: 'Sales',
  import_id: 3,
  processing_status: 'COMPLETED' as const,
  processed_at: '2026-10-08T10:00:00Z',
}

function insight(overrides: Partial<Insight> & Pick<Insight, 'id' | 'type' | 'kind' | 'title'>): Insight {
  return {
    summary: `${overrides.title}.`,
    evidence: [{ id: `${overrides.id}.fact`, statement: `Fact behind ${overrides.id}.` }],
    source: 'Dashboard analytics',
    qualification: null,
    written_by: 'rules',
    generated_at: '2026-10-08T10:05:00Z',
    ...overrides,
  }
}

const INSIGHTS: Insight[] = [
  insight({
    id: 'recommend.bundle',
    type: 'RECOMMENDATION',
    kind: 'recommendation',
    title: 'Consider testing a bundle of Bread and Butter',
    summary: 'Bread and Butter are frequently purchased together. Consider testing a bundle promotion.',
    evidence: [{ id: 'basket.rule.1', statement: '31.6% of transactions (130 of 411) contain Bread together with Butter.' }],
    source: 'Market basket analysis (Apriori)',
    qualification: 'This is something to test, not a predicted result.',
  }),
  insight({
    id: 'sales.change',
    type: 'SALES_GROWTH',
    kind: 'observation',
    title: 'Sales increased by 14.2% over the last 30 days',
    source: 'Dashboard analytics · Sales trend analysis',
  }),
  insight({
    id: 'forecast.total',
    type: 'FORECAST',
    kind: 'prediction',
    title: 'Forecast: 666.91 over the next 7 days',
    source: 'Sales forecast (Historical mean)',
    qualification: 'A forecast is an estimate, not a guarantee: actual sales can fall outside the range shown.',
  }),
  insight({ id: 'anomaly.1', type: 'ANOMALY', kind: 'observation', title: 'Unusually high sales on 17 August 2026', source: 'Anomaly detection (Isolation Forest)' }),
]

function envelope(status: MlStatus, overrides: Partial<AIInsights> = {}): AIInsights {
  const completed = status === 'COMPLETED'
  return {
    dataset,
    status,
    available: status !== 'UNAVAILABLE',
    message: null,
    language_model: { configured: false, provider: null, model: null },
    generated_with: null,
    insights: completed ? INSIGHTS : [],
    unavailable: completed
      ? [{ type: 'CUSTOMER_SEGMENT', title: 'Customer-level behaviour cannot be assessed', reason: 'Customer segmentation is unavailable for this dataset. Customer ID was not detected.' }]
      : [],
    notes: completed ? ['No language model is configured on this server, so these insights were written by Bizlytics’ built-in rule-based summariser from the same evidence.'] : [],
    written_by: { model: 0, rules: completed ? INSIGHTS.length : 0 },
    requested_at: '2026-10-08T10:04:55Z',
    started_at: '2026-10-08T10:04:55Z',
    generated_at: completed ? '2026-10-08T10:05:00Z' : null,
    duration_ms: completed ? 5200 : null,
    ...overrides,
  }
}

const ANSWER: AskAnswer = {
  dataset,
  question: 'What does the forecast indicate?',
  answer: 'The forecast for the next 7 days totals 666.91.',
  evidence: [{ id: 'forecast.total', statement: 'The forecast for the next 7 days totals 666.91.', source: 'Sales forecast (Historical mean)' }],
  answered_by: 'rules',
  insufficient: false,
  notes: [],
  language_model: { configured: false, provider: null, model: null },
  generated_at: '2026-10-08T10:06:00Z',
}

const base = { 'GET /api/data-sources': [] }
const page = (entry = '/insights') => renderApp(<AIInsightsPage />, entry)
const posts = (calls: Call[], path: string) => calls.filter((call) => call.method === 'POST' && call.path === path)

afterEach(() => vi.unstubAllGlobals())

describe('AI Insights answers "what should the business consider doing?"', () => {
  it('keeps recommendations, predictions and observations apart, recommendations first', async () => {
    mockApi({ ...base, 'GET /api/ai/insights': envelope('COMPLETED') })
    page()

    expect(await screen.findByRole('heading', { level: 1, name: 'What should the business consider doing?' })).toBeInTheDocument()
    const sections = await screen.findAllByRole('heading', { level: 2 })
    expect(sections.map((heading) => heading.textContent)).toEqual([
      'Worth considering',
      'What is forecast',
      'What the evidence shows',
      'What can’t be assessed for this dataset',
    ])
    const considering = screen.getByRole('heading', { name: 'Worth considering' }).closest('section') as HTMLElement
    expect(within(considering).getAllByRole('article').map((card) => card.getAttribute('aria-label'))).toEqual([
      'Consider testing a bundle of Bread and Butter',
    ])
    const observed = screen.getByRole('heading', { name: 'What the evidence shows' }).closest('section') as HTMLElement
    expect(within(observed).getAllByRole('article')).toHaveLength(2)
  })

  it('shows each insight with its type, summary, evidence and source', async () => {
    mockApi({ ...base, 'GET /api/ai/insights': envelope('COMPLETED') })
    page()
    const card = await screen.findByRole('article', { name: 'Consider testing a bundle of Bread and Butter' })
    expect(within(card).getByText('Recommendation')).toBeInTheDocument()
    expect(within(card).getByText('Bread and Butter are frequently purchased together. Consider testing a bundle promotion.')).toBeInTheDocument()
    expect(within(card).queryByText(/Keep in mind|not a predicted result/)).not.toBeInTheDocument()
    expect(within(card).getByText(/Source: Market basket analysis \(Apriori\)/)).toBeInTheDocument()
    expect(within(card).getByText(/worded by the built-in summariser/)).toBeInTheDocument()

    // The evidence is one click away, never hidden for good.
    const evidence = within(card).getByText('Evidence (1)')
    expect(evidence.closest('details')).not.toHaveAttribute('open')
    await userEvent.click(evidence)
    expect(evidence.closest('details')).toHaveAttribute('open')
    expect(within(card).getByText('31.6% of transactions (130 of 411) contain Bread together with Butter.')).toBeInTheDocument()
  })

  it('says what cannot be assessed and why, instead of inventing it', async () => {
    mockApi({ ...base, 'GET /api/ai/insights': envelope('COMPLETED') })
    page()
    const missing = (await screen.findByRole('heading', { name: 'What can’t be assessed for this dataset' })).closest('.rounded-2xl') as HTMLElement
    expect(within(missing).getByText('Customer-level behaviour cannot be assessed')).toBeInTheDocument()
    expect(within(missing).getByText('Customer segmentation is unavailable for this dataset. Customer ID was not detected.')).toBeInTheDocument()
    expect(screen.queryByText(/loyal customers/i)).not.toBeInTheDocument()
  })

  it('shows no text about the language model, rate limits or timing above the insights', async () => {
    const mixed = envelope('COMPLETED', {
      generated_with: 'mistral',
      language_model: { configured: true, provider: 'ollama', model: 'mistral' },
      written_by: { model: 3, rules: 1 },
      insights: INSIGHTS.map((item, index) => ({ ...item, written_by: index === 0 ? 'rules' : 'model' })),
      notes: ['The language model is rate-limited right now.'],
    })
    mockApi({ ...base, 'GET /api/ai/insights': mixed })
    page()
    const forecast = await screen.findByRole('article', { name: 'Forecast: 666.91 over the next 7 days' })
    expect(screen.queryByText(/insights were worded by|rate-limited|Prepared /)).not.toBeInTheDocument()
    // Each card still says who worded it.
    expect(within(forecast).getByText(/worded by the language model, checked against the evidence/)).toBeInTheDocument()
  })
})

describe('preparing insights', () => {
  it('shows stored insights without asking the server to prepare anything', async () => {
    const calls = mockApi({ ...base, 'GET /api/ai/insights': envelope('COMPLETED') })
    page()
    await screen.findByRole('heading', { name: 'Worth considering' })
    expect(calls.filter((call) => call.method === 'POST')).toEqual([])
  })

  it('prepares them once on the first visit, shows real progress, then the result', async () => {
    const calls = mockApi({
      ...base,
      'GET /api/ai/insights': [envelope('NOT_RUN'), envelope('RUNNING'), envelope('COMPLETED')],
      'POST /api/ai/insights': envelope('PENDING'),
    })
    page()
    expect(await screen.findByText('Preparing your insights…')).toBeInTheDocument()
    expect(screen.getByText(/happens in\s+the background and is saved/)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'Refresh insights' })).not.toBeInTheDocument()
    expect(await screen.findByRole('heading', { name: 'Worth considering' }, { timeout: 4500 })).toBeInTheDocument()
    expect(posts(calls, '/api/ai/insights')).toHaveLength(1)
    expect(posts(calls, '/api/ai/insights')[0]).toMatchObject({ body: { data_source_id: null, force: false } })
  })

  it('refreshes on request', async () => {
    const calls = mockApi({ ...base, 'GET /api/ai/insights': envelope('COMPLETED'), 'POST /api/ai/insights': envelope('COMPLETED') })
    page('/insights?source=7')
    await userEvent.click(await screen.findByRole('button', { name: 'Refresh insights' }))
    await waitFor(() => expect(posts(calls, '/api/ai/insights')).toHaveLength(1))
    expect(posts(calls, '/api/ai/insights')[0]).toMatchObject({ body: { data_source_id: 7, force: true } })
  })

  it('points to onboarding when there is no data', async () => {
    mockApi({ ...base, 'GET /api/ai/insights': fail(404, 'NO_DATASET', 'No analysed sales data yet.') })
    page()
    expect(await screen.findByText('No sales data analysed yet')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Connect your sales data' })).toHaveAttribute('href', '/onboarding')
  })

  it('asks for column mapping when the dataset has no sales records', async () => {
    const calls = mockApi({
      ...base,
      'GET /api/ai/insights': envelope('UNAVAILABLE', { message: 'Map a date and a sales amount column first; this dataset has no sales records yet.' }),
    })
    page()
    expect(await screen.findByText('Map your columns first')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Map columns' })).toHaveAttribute('href', '/data/7?tab=overview&mapping=1')
    expect(screen.queryByText('Preparing your insights…')).not.toBeInTheDocument()
    expect(calls.filter((call) => call.method === 'POST')).toEqual([])
  })

  it('reports a failure with a way to try again', async () => {
    const calls = mockApi({
      ...base,
      'GET /api/ai/insights': envelope('FAILED', { message: 'The insights could not be prepared. Please try again.' }),
      'POST /api/ai/insights': envelope('COMPLETED'),
    })
    page()
    expect(await screen.findByText('The insights could not be prepared')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(await screen.findByRole('heading', { name: 'Worth considering' })).toBeInTheDocument()
    expect(posts(calls, '/api/ai/insights')[0]).toMatchObject({ body: { force: true } })
  })
})

describe('Ask Bizlytics', () => {
  async function openAsk() {
    await userEvent.click(await screen.findByRole('tab', { name: 'Ask Bizlytics' }))
    return screen.findByRole('heading', { name: 'Ask Bizlytics' })
  }

  it('offers the example questions and answers one with its evidence', async () => {
    const calls = mockApi({ ...base, 'GET /api/ai/insights': envelope('COMPLETED'), 'POST /api/ai/ask': ANSWER })
    page()
    await openAsk()
    for (const question of ['Why did sales decrease?', 'What products are growing?', 'What does the forecast indicate?',
      'Which products are commonly purchased together?', 'What should I investigate?']) {
      expect(screen.getByRole('button', { name: question })).toBeInTheDocument()
    }  // prettier-ignore

    await userEvent.click(screen.getByRole('button', { name: 'What does the forecast indicate?' }))
    const thread = await screen.findByRole('list', { name: 'Questions and answers' })
    expect(within(thread).getByText('What does the forecast indicate?')).toBeInTheDocument()
    // The sentence appears as the answer and again in the (collapsed) evidence it was quoted from.
    expect(await within(thread).findAllByText('The forecast for the next 7 days totals 666.91.')).toHaveLength(2)
    expect(within(thread).getByText(/Quoted from your computed analytics, without a language model/)).toBeInTheDocument()
    const evidence = within(thread).getByText('Evidence used (1)')
    expect(evidence.closest('details')).not.toHaveAttribute('open')
    await userEvent.click(evidence)
    expect(evidence.closest('details')).toHaveAttribute('open')
    expect(within(thread).getByText('Sales forecast (Historical mean)')).toBeInTheDocument()
    expect(posts(calls, '/api/ai/ask')[0].body).toEqual({ data_source_id: 7, question: 'What does the forecast indicate?' })
  })

  it('sends a typed question and marks an answer the analytics cannot give', async () => {
    const calls = mockApi({
      ...base,
      'GET /api/ai/insights': envelope('COMPLETED'),
      'POST /api/ai/ask': {
        ...ANSWER,
        answer: 'Customer segmentation is unavailable for this dataset. Customer ID was not detected.',
        evidence: [{ id: 'customers.unavailable', statement: 'Customer segmentation is unavailable for this dataset. Customer ID was not detected.', source: 'Customer Segmentation' }],
        insufficient: true,
      },
    })
    page('/insights?tab=ask')
    const input = await screen.findByRole('textbox', { name: 'Your question' })
    const ask = screen.getByRole('button', { name: 'Ask' })
    expect(ask).toBeDisabled()
    await userEvent.type(input, 'Who are my loyal customers?')
    await userEvent.click(ask)
    expect(await screen.findByText('The computed analytics can’t answer this')).toBeInTheDocument()
    expect(screen.getAllByText('Customer segmentation is unavailable for this dataset. Customer ID was not detected.')[0]).toBeInTheDocument()
    expect(input).toHaveValue('')
    expect(posts(calls, '/api/ai/ask')[0].body).toEqual({ data_source_id: 7, question: 'Who are my loyal customers?' })
  })

  it('says when the model wrote the answer, and passes on its notes', async () => {
    mockApi({
      ...base,
      'GET /api/ai/insights': envelope('COMPLETED'),
      'POST /api/ai/ask': { ...ANSWER, answered_by: 'model', language_model: { configured: true, provider: 'ollama', model: 'mistral' } },
    })
    page('/insights?tab=ask')
    await userEvent.click(await screen.findByRole('button', { name: 'What does the forecast indicate?' }))
    expect(await screen.findByText(/Worded by the language model mistral and checked against the evidence/)).toBeInTheDocument()
  })

  it('shows a rate-limit or server error in the thread and stays usable', async () => {
    mockApi({
      ...base,
      'GET /api/ai/insights': envelope('COMPLETED'),
      'POST /api/ai/ask': [fail(429, 'RATE_LIMITED', 'Too many requests. Please wait a moment and try again.'), ANSWER],
    })
    page('/insights?tab=ask')
    await userEvent.click(await screen.findByRole('button', { name: 'What should I investigate?' }))
    expect(await screen.findByText('Too many requests. Please wait a moment and try again.')).toBeInTheDocument()
    await userEvent.type(screen.getByRole('textbox', { name: 'Your question' }), 'What does the forecast indicate?')
    await userEvent.click(screen.getByRole('button', { name: 'Ask' }))
    expect((await screen.findAllByText('The forecast for the next 7 days totals 666.91.'))[0]).toBeInTheDocument()
    expect(screen.getByText('Too many requests. Please wait a moment and try again.')).toBeInTheDocument() // the thread keeps it
  })

  it('waits for the insights before taking questions', async () => {
    const calls = mockApi({ ...base, 'GET /api/ai/insights': envelope('RUNNING') })
    page('/insights?tab=ask')
    expect(await screen.findByText(/Questions can be answered once this dataset’s insights have been prepared/)).toBeInTheDocument()
    expect(screen.getByRole('textbox', { name: 'Your question' })).toBeDisabled()
    expect(screen.getByRole('button', { name: 'Why did sales decrease?' })).toBeDisabled()
    expect(posts(calls, '/api/ai/ask')).toEqual([])
  })
})
