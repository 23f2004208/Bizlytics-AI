import type { Insight, InsightKind, InsightType } from '../types/api'

export const INSIGHT_TYPE_LABEL: Record<InsightType, string> = {
  SALES_GROWTH: 'Sales growth',
  SALES_DECLINE: 'Sales decline',
  ANOMALY: 'Anomaly',
  FORECAST: 'Forecast',
  PRODUCT_PERFORMANCE: 'Product performance',
  PRODUCT_ASSOCIATION: 'Product association',
  CUSTOMER_SEGMENT: 'Customer segment',
  RECOMMENDATION: 'Recommendation',
}

/**
 * The three kinds are never mixed on the page: what to consider doing comes first
 * (it is the question this page answers), then what a model forecasts, then what
 * was observed.
 */
export const INSIGHT_SECTIONS: { kind: InsightKind; title: string; description: string }[] = [
  {
    kind: 'recommendation',
    title: 'Worth considering',
    description: 'Suggestions to test or look into. Each rests on the evidence shown; none is a promise of a result.',
  },
  {
    kind: 'prediction',
    title: 'What is forecast',
    description: 'Estimates from a model tested on your own history, shown with its measured error.',
  },
  {
    kind: 'observation',
    title: 'What the evidence shows',
    description: 'What happened in your sales, as computed by the dashboard and the ML analyses.',
  },
]

export function insightsOfKind(insights: Insight[], kind: InsightKind): Insight[] {
  return insights.filter((insight) => insight.kind === kind)
}

/** Questions the page offers as starting points (those of the product brief). */
export const SUGGESTED_QUESTIONS = [
  'Why did sales decrease?',
  'What products are growing?',
  'What does the forecast indicate?',
  'Which products are commonly purchased together?',
  'What should I investigate?',
]

export const MAX_QUESTION_LENGTH = 500
