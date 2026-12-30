/**
 * Explainable AI views: why a model said what it said.
 *
 * Bars are plain HTML (a label, a value and a bar), so every number is readable as
 * text by screen readers and nothing is carried by colour alone.
 */
import { FlaskConical, Scale, ShieldCheck, SplitSquareHorizontal, Workflow } from 'lucide-react'
import type { ReactNode } from 'react'
import type { Anomaly, ForecastExplanation, Frequency, InsightExplanation, SegmentRules } from '../../types/api'
import { cn, formatMoney, formatPercent, formatPeriod } from '../../utils/format'
import { featureLabel } from '../../utils/ml'
import { Card, CardBody, CardHeader } from '../ui/Card'
import { Badge } from '../ui/Feedback'
import { DataTable } from '../ui/Layout'

/** Always one decimal ("−5.9%"), matching the sentence above the list. */
function signedPercent(ratio: number): string {
  const text = `${(Math.abs(ratio) * 100).toFixed(1)}%`
  return ratio > 0 ? `+${text}` : ratio < 0 ? `−${text}` : text
}

function signedMoney(value: number, currency: string | null): string {
  if (value === 0) return formatMoney(0, currency)
  return `${value > 0 ? '+' : '−'}${formatMoney(Math.abs(value), currency)}`
}

/** A labelled share bar: label, value as text, and a bar of that width. */
export function ShareBar({ label, share, value }: { label: ReactNode; share: number | null; value?: ReactNode }) {
  const width = Math.max(0, Math.min(1, share ?? 0)) * 100
  return (
    <li className="space-y-1">
      <div className="flex items-baseline justify-between gap-3 text-sm">
        <span className="text-ink">{label}</span>
        <span className="shrink-0 font-mono tabular-nums text-muted">
          {value}
          {share !== null && <span className="ml-2 font-medium text-ink">{formatPercent(share, 0)}</span>}
        </span>
      </div>
      <div className="h-2 rounded-full bg-surface/60" aria-hidden>
        <div className="h-2 rounded-full bg-accent" style={{ width: `${width}%` }} />
      </div>
    </li>
  )
}

function SectionTitle({ icon, children }: { icon: ReactNode; children: ReactNode }) {
  return (
    <h4 className="mb-3 flex items-center gap-2 text-sm font-semibold text-ink">
      {icon}
      {children}
    </h4>
  )
}

// --- Forecast ------------------------------------------------------------------------------------

export function ForecastExplanationCard({
  explanation,
  currency,
  frequency,
}: {
  explanation: ForecastExplanation
  currency: string | null
  frequency: Frequency
}) {
  const { attribution, what_if: scenarios, global_importance: importance } = explanation
  const factors = attribution.available && attribution.periods.length > 0 ? attribution.periods[0].parts.map((part) => part.factor) : []

  return (
    <Card className="overflow-hidden">
      <CardHeader
        icon={<Workflow className="size-5" />}
        title="Why this forecast? (explainable AI)"
        description={attribution.available ? attribution.description : attribution.reason}
        action={
          attribution.available && attribution.additivity?.holds ? (
            <Badge tone="success">
              <ShieldCheck className="mr-1 inline size-3.5" aria-hidden />
              Parts add up exactly
            </Badge>
          ) : undefined
        }
      />
      <CardBody className="space-y-8">
        {attribution.available && attribution.overall.length > 0 && (
          <section aria-label="What drives the forecast">
            <SectionTitle icon={<Scale className="size-4 text-accent" aria-hidden />}>What moves the forecast</SectionTitle>
            <p className="mb-3 text-sm text-muted">
              Starting from {attribution.base_label?.toLowerCase()}, each factor's average push (up or down) per{' '}
              {frequency}, and its share of all the pushing.
            </p>
            <ul className="space-y-3">
              {attribution.overall.map((item) => (
                <ShareBar key={item.factor} label={item.factor} share={item.share} value={`±${formatMoney(item.mean_abs_effect, currency)}`} />
              ))}
            </ul>
          </section>
        )}

        {attribution.available && attribution.periods.length > 0 && (
          <section aria-label="Forecast breakdown by period">
            <SectionTitle icon={<SplitSquareHorizontal className="size-4 text-accent" aria-hidden />}>
              Each {frequency}, piece by piece
            </SectionTitle>
            <div className="overflow-hidden rounded-xl border border-muted/15">
              <DataTable<ForecastExplanation['attribution']['periods'][number]>
                caption="How each forecast period is built up"
                rows={attribution.periods}
                rowKey={(row) => row.period}
                columns={[
                  { key: 'period', header: 'Period', className: 'whitespace-nowrap', render: (row) => formatPeriod(row.period, frequency) },
                  ...factors.map((factor, index) => ({
                    key: factor,
                    header: factor,
                    align: 'right' as const,
                    render: (row: ForecastExplanation['attribution']['periods'][number]) => {
                      const part = row.parts.find((item) => item.factor === factor)
                      if (!part) return '—'
                      return index === 0 ? formatMoney(part.value, currency) : signedMoney(part.value, currency)
                    },
                  })),
                  { key: 'value', header: '= Forecast', align: 'right', render: (row) => <span className="font-semibold">{formatMoney(row.value, currency)}</span> },
                ]}
              />
            </div>
            {attribution.note && <p className="mt-2 text-xs text-muted">{attribution.note}</p>}
          </section>
        )}

        {importance.length > 0 && (
          <section aria-label="What the model relies on overall">
            <SectionTitle icon={<Scale className="size-4 text-accent" aria-hidden />}>
              What the model relies on overall (mean |SHAP| on the training data)
            </SectionTitle>
            <ul className="space-y-3">
              {importance.slice(0, 6).map((item) => (
                <ShareBar
                  key={item.feature}
                  label={
                    <>
                      {featureLabel(item.feature, frequency)} <span className="text-xs text-muted">· {item.group}</span>
                    </>
                  }
                  share={item.share}
                />
              ))}
            </ul>
          </section>
        )}

        {scenarios.length > 0 && (
          <section aria-label="What-if analysis">
            <SectionTitle icon={<FlaskConical className="size-4 text-accent" aria-hidden />}>What if…?</SectionTitle>
            {explanation.what_if_summary && <p className="mb-3 text-sm text-ink">{explanation.what_if_summary}</p>}
            <ul className="divide-y divide-muted/15 rounded-xl border border-muted/15">
              {scenarios.map((scenario) => (
                <li key={scenario.scenario} className="flex flex-wrap items-baseline justify-between gap-3 px-4 py-3 text-sm">
                  <span className="text-ink">{scenario.description}</span>
                  <span className="font-mono tabular-nums">
                    <span
                      className={cn(
                        'font-semibold',
                        (scenario.change_pct ?? 0) > 0 ? 'text-success' : (scenario.change_pct ?? 0) < 0 ? 'text-danger' : '',
                      )}
                    >
                      {scenario.change_pct === null ? signedMoney(scenario.change, currency) : signedPercent(scenario.change_pct)}
                    </span>
                    <span className="ml-2 text-muted">→ {formatMoney(scenario.forecast_total, currency)} in total</span>
                  </span>
                </li>
              ))}
            </ul>
            {explanation.what_if_method && <p className="mt-2 text-xs text-muted">{explanation.what_if_method}</p>}
          </section>
        )}
      </CardBody>
    </Card>
  )
}

// --- Anomalies ------------------------------------------------------------------------------------

export function AnomalyContributors({ anomaly, currency }: { anomaly: Anomaly; currency: string | null }) {
  const found = anomaly.contributors?.contributors ?? []
  if (found.length === 0) return null
  return (
    <details className="mt-1.5 text-xs">
      <summary className="cursor-pointer font-medium text-ink underline decoration-accent decoration-2 underline-offset-2 hover:decoration-accent-hover select-none">Which products caused it?</summary>
      <ul className="mt-1.5 space-y-1">
        {found.map((item) => (
          <li key={item.product} className="flex justify-between gap-3">
            <span>
              {item.product}
              {item.category && <span className="text-muted"> · {item.category}</span>}
            </span>
            <span className="font-mono tabular-nums">
              {signedMoney(item.difference, currency)} ({formatPercent(item.share_of_gap, 0)} of the gap)
            </span>
          </li>
        ))}
      </ul>
    </details>
  )
}

// --- Segments ---------------------------------------------------------------------------------------

const TRUST_TONE = { high: 'success', moderate: 'warning', low: 'error' } as const

export function SegmentRulesCard({ rules }: { rules: SegmentRules }) {
  return (
    <Card className="overflow-hidden">
      <CardHeader
        icon={<Workflow className="size-5" />}
        title="How the segments are defined (explainable AI)"
        description={rules.description}
        action={<Badge tone={TRUST_TONE[rules.trust]}>Rules match {formatPercent(rules.fidelity, 0)} of customers</Badge>}
      />
      <CardBody className="space-y-4">
        <p className="text-sm text-muted">
          {rules.trust_text}
          {rules.cv_fidelity !== null && <> On customers the rules were not built from, they match {formatPercent(rules.cv_fidelity, 0)}.</>}
        </p>
        <ul className="space-y-2">
          {rules.rules.map((rule, index) => (
            <li key={index} className="rounded-xl border border-muted/15 px-4 py-3 text-sm">
              <span className="text-muted">If </span>
              {rule.conditions.map((condition, position) => (
                <span key={condition}>
                  {position > 0 && <span className="text-muted"> and </span>}
                  <span className="font-medium">{condition}</span>
                </span>
              ))}
              <span className="text-muted"> → </span>
              <span className="font-semibold text-ink">{rule.segment}</span>
              <span className="block text-xs text-muted">
                {rule.customers} customers · {formatPercent(rule.purity, 0)} of them are in this segment
              </span>
            </li>
          ))}
        </ul>
        <div>
          <p className="mb-2 text-xs font-medium tracking-label text-muted uppercase">What the rules use most</p>
          <ul className="space-y-2">
            {Object.entries(rules.importance)
              .sort((a, b) => b[1] - a[1])
              .map(([name, share]) => (
                <ShareBar key={name} label={name} share={share} />
              ))}
          </ul>
        </div>
      </CardBody>
    </Card>
  )
}

// --- Insights ---------------------------------------------------------------------------------------

const TRACE_LABEL = { verified: 'Checked against the evidence', general: 'General wording — no figures to check', unmatched: 'Not matched to one fact' } as const
const TRACE_TONE = { verified: 'success', general: 'neutral', unmatched: 'warning' } as const

export function InsightWhy({ explanation, evidence }: { explanation: InsightExplanation; evidence: { id: string; statement: string }[] }) {
  const statement = (id: string | null) => evidence.find((item) => item.id === id)?.statement
  return (
    <details className="group text-sm">
      <summary className="cursor-pointer font-medium text-ink underline decoration-accent decoration-2 underline-offset-2 hover:decoration-accent-hover select-none">
        Why am I seeing this?
      </summary>
      <div className="mt-2 space-y-3 border-l-2 border-accent/40 pl-3 text-muted">
        <p>{explanation.rule}</p>
        {explanation.kind && <p className="text-xs">{explanation.kind}</p>}
        <ol className="space-y-2">
          {explanation.trace.map((item, index) => (
            <li key={index}>
              <p className="text-ink">“{item.sentence}”</p>
              <div className="mt-1 flex flex-wrap items-center gap-1.5">
                <Badge tone={TRACE_TONE[item.status]}>{TRACE_LABEL[item.status]}</Badge>
                {[...item.figures, ...item.names].map((found, position) => (
                  <span
                    key={`${found.text}-${position}`}
                    title={statement(found.fact_id) ?? 'No single fact matches this'}
                    className={cn(
                      'rounded-md px-1.5 py-0.5 text-xs',
                      found.fact_id ? 'bg-success/15 text-ink' : 'bg-warning/15 text-ink',
                    )}
                  >
                    {found.text}
                    {found.fact_id ? ' ✓' : ' ?'}
                  </span>
                ))}
              </div>
            </li>
          ))}
        </ol>
        <p className="text-xs">{explanation.wording}</p>
      </div>
    </details>
  )
}
