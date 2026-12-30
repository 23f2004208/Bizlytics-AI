import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import type { Anomaly, ForecastExplanation, InsightExplanation, SegmentRules } from '../../types/api'
import { featureLabel } from '../../utils/ml'
import { AnomalyContributors, ForecastExplanationCard, InsightWhy, SegmentRulesCard } from './Explain'

const forecast: ForecastExplanation = {
  attribution: {
    available: true,
    method: 'TreeSHAP (Shapley values)',
    description: 'Shapley values from the random forest itself.',
    base_label: 'Average period in training',
    periods: [
      {
        period: '2026-04-05',
        value: 491.35,
        parts: [
          { factor: 'Average period in training', value: 499.11 },
          { factor: 'Same weekday in recent weeks', value: 3.75 },
          { factor: 'Calendar (weekday, date, month)', value: -11.51 },
        ],
      },
    ],
    overall: [
      { factor: 'Calendar (weekday, date, month)', mean_abs_effect: 11.51, share: 0.75 },
      { factor: 'Same weekday in recent weeks', mean_abs_effect: 3.75, share: 0.25 },
    ],
    additivity: { max_error: 0, holds: true },
    note: null,
  },
  global_importance: [{ feature: 'lag_7', group: 'Same weekday in recent weeks', mean_abs_shap: 8.8, share: 0.25 }],
  what_if: [
    { scenario: 'recent_uplift', description: 'If the latest 7 days had been 10% higher', forecast_total: 3500, change: 84, change_pct: 0.024 },
  ],
  what_if_summary: 'If the latest 7 days had been 10% higher, the forecast total would be 2.4% higher.',
  what_if_method: 'The selected model was re-fitted on each changed history.',
}

describe('Forecast explanation', () => {
  it('shows the factors, a per-period breakdown that adds up, the SHAP view and the what-if results', () => {
    render(<ForecastExplanationCard explanation={forecast} currency="INR" frequency="day" />)
    expect(screen.getByText('Parts add up exactly')).toBeInTheDocument()
    expect(screen.getByRole('region', { name: 'What drives the forecast' })).toHaveTextContent('75%')
    const breakdown = screen.getByRole('table', { name: 'How each forecast period is built up' })
    expect(within(breakdown).getByRole('columnheader', { name: '= Forecast' })).toBeInTheDocument()
    expect(within(breakdown).getByText(/491\.35/)).toBeInTheDocument()
    expect(screen.getByText('Sales 7 days before')).toBeInTheDocument()
    expect(screen.getByText('If the latest 7 days had been 10% higher')).toBeInTheDocument()
    expect(screen.getByText('+2.4%')).toBeInTheDocument()
    expect(featureLabel('lag_3', 'day')).toBe('Sales 3 days before')
    expect(featureLabel('mean_last_4', 'week')).toBe('Average of the last 4 weeks')
  })

  it('says why there is no breakdown instead of inventing one', () => {
    const arima = { ...forecast, attribution: { available: false, reason: 'ARIMA has no exact split.', periods: [], overall: [] } }
    render(<ForecastExplanationCard explanation={arima} currency={null} frequency="day" />)
    expect(screen.getByText('ARIMA has no exact split.')).toBeInTheDocument()
    expect(screen.queryByText('Parts add up exactly')).not.toBeInTheDocument()
    expect(screen.getByText('If the latest 7 days had been 10% higher')).toBeInTheDocument()
  })
})

describe('Anomaly contributors', () => {
  it('lists the products behind the gap', async () => {
    const anomaly = {
      contributors: {
        contributors: [{ product: 'Coffee', category: 'Drinks', actual: 69, expected: 7.5, difference: 61.5, share_of_gap: 0.32 }],
        explained_share: 0.7,
      },
    } as Anomaly
    render(<AnomalyContributors anomaly={anomaly} currency={null} />)
    await userEvent.click(screen.getByText('Which products caused it?'))
    expect(screen.getByText(/Coffee/)).toBeInTheDocument()
    expect(screen.getByText(/32% of the gap/)).toBeInTheDocument()
  })
})

describe('Segment rules', () => {
  it('reads the segments as rules with their fidelity', () => {
    const rules: SegmentRules = {
      available: true, method: 'global surrogate decision tree', description: 'A decision tree of depth 3.',
      fidelity: 0.96, cv_fidelity: 0.88, trust: 'high', trust_text: 'The rules reproduce the segments closely.',
      rules: [{ segment: 'High-value customers', cluster: 1, conditions: ['Frequency ≥ 11 purchases'], customers: 10, purity: 1 }],
      importance: { Frequency: 0.86, Recency: 0.14 },
    }  // prettier-ignore
    render(<SegmentRulesCard rules={rules} />)
    expect(screen.getByText('Rules match 96% of customers')).toBeInTheDocument()
    expect(screen.getByText(/they match 88%/)).toBeInTheDocument()
    expect(screen.getByText('Frequency ≥ 11 purchases')).toBeInTheDocument()
    expect(screen.getByText('High-value customers')).toBeInTheDocument()
  })
})

describe('Why am I seeing this?', () => {
  it('shows the rule, each sentence with what supports it, and who worded it', async () => {
    const explanation: InsightExplanation = {
      rule: 'Products are ranked by revenue.',
      kind: 'An observation about past sales.',
      sources: ['Product analytics'],
      trace: [
        { sentence: 'Bread earned 26.1% of revenue.', figures: [{ text: '26.1%', fact_id: 'product.top' }], names: [{ text: 'Bread', fact_id: 'product.top' }], status: 'verified' },
        { sentence: 'Consider reviewing its price.', figures: [], names: [], status: 'general' },
      ],
      wording: "The language model's wording was rejected because it names a product the evidence doesn't mention.",
      model_wording_rejected: ["names a product the evidence doesn't mention"],
    }
    render(<InsightWhy explanation={explanation} evidence={[{ id: 'product.top', statement: 'Bread earned 26.1% of revenue.' }]} />)
    await userEvent.click(screen.getByText('Why am I seeing this?'))
    expect(screen.getByText('Products are ranked by revenue.')).toBeInTheDocument()
    expect(screen.getByText('Checked against the evidence')).toBeInTheDocument()
    expect(screen.getByText('26.1% ✓')).toHaveAttribute('title', 'Bread earned 26.1% of revenue.')
    expect(screen.getByText(/wording was rejected/)).toBeInTheDocument()
  })
})
