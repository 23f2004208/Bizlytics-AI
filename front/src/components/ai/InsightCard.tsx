import {
  ChartLine,
  Lightbulb,
  Lock,
  Package,
  ShoppingBasket,
  TrendingDown,
  TrendingUp,
  TriangleAlert,
  Users,
  type LucideIcon,
} from 'lucide-react'
import type { AIInsights, Evidence, Insight, InsightType } from '../../types/api'
import { cn } from '../../utils/format'
import { INSIGHT_TYPE_LABEL } from '../../utils/insights'
import { InsightWhy } from '../ml/Explain'
import { Card, CardBody, CardHeader } from '../ui/Card'

const TYPE_ICON: Record<InsightType, LucideIcon> = {
  SALES_GROWTH: TrendingUp,
  SALES_DECLINE: TrendingDown,
  ANOMALY: TriangleAlert,
  FORECAST: ChartLine,
  PRODUCT_PERFORMANCE: Package,
  PRODUCT_ASSOCIATION: ShoppingBasket,
  CUSTOMER_SEGMENT: Users,
  RECOMMENDATION: Lightbulb,
}

/** The facts a statement rests on. Collapsed by default: there to be checked, not in the way. */
export function EvidenceList({ evidence, label }: { evidence: Evidence[]; label: string }) {
  if (evidence.length === 0) return null
  return (
    <details className="group text-sm">
      <summary className="cursor-pointer font-medium text-muted select-none hover:text-ink">
        {label} ({evidence.length})
      </summary>
      <ul className="mt-2 space-y-2 border-l-2 border-muted/15 pl-3 text-muted">
        {evidence.map((item) => (
          <li key={item.id}>
            {item.statement}
            {item.source && <span className="block text-xs text-muted">{item.source}</span>}
          </li>
        ))}
      </ul>
    </details>
  )
}

export function InsightCard({ insight }: { insight: Insight }) {
  const Icon = TYPE_ICON[insight.type]
  return (
    <Card className="flex flex-col" role="article" aria-label={insight.title}>
      <CardBody className="flex flex-1 flex-col gap-3">
        <div className="flex items-start gap-3">
          <div
            className={cn(
              'flex size-9 shrink-0 items-center justify-center rounded-xl',
              insight.kind === 'recommendation'
                ? 'bg-accent/30 text-ink'
                : 'bg-surface/60 text-muted',
            )}
          >
            <Icon className="size-4" aria-hidden />
          </div>
          <div className="min-w-0">
            <p className="text-xs font-medium tracking-label text-muted uppercase">
              {INSIGHT_TYPE_LABEL[insight.type]}
            </p>
            <h3 className="mt-0.5 font-semibold tracking-heading">{insight.title}</h3>
          </div>
        </div>
        <p className="text-sm text-ink">{insight.summary}</p>
        <div className="mt-auto space-y-2 border-t border-muted/15 pt-3">
          {insight.explanation && <InsightWhy explanation={insight.explanation} evidence={insight.evidence} />}
          <EvidenceList evidence={insight.evidence} label="Evidence" />
          <p className="text-xs text-muted">
            Source: {insight.source}
            {' · '}
            {insight.written_by === 'model' ? 'worded by the language model, checked against the evidence' : 'worded by the built-in summariser'}
          </p>
        </div>
      </CardBody>
    </Card>
  )
}

/** What cannot be assessed for this dataset — said plainly, instead of an invented insight. */
export function UnavailableInsights({ items }: { items: AIInsights['unavailable'] }) {
  if (items.length === 0) return null
  return (
    <Card>
      <CardHeader
        title="What can’t be assessed for this dataset"
        description="These would need columns or history this sheet doesn’t have. Nothing is estimated in their place."
      />
      <CardBody>
        <ul className="space-y-3">
          {items.map((item) => (
            <li key={`${item.type}:${item.title}`} className="flex items-start gap-2.5 text-sm">
              <Lock className="mt-0.5 size-4 shrink-0 text-muted" aria-hidden />
              <span>
                <span className="font-medium">{item.title}</span>
                <span className="block text-muted">{item.reason}</span>
              </span>
            </li>
          ))}
        </ul>
      </CardBody>
    </Card>
  )
}
