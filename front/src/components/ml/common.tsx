import {
  ArrowDownRight,
  ArrowUpRight,
  CircleAlert,
  Clock,
  Cpu,
  Database,
  Lightbulb,
  LoaderCircle,
  Minus,
  RefreshCw,
  Target,
  TriangleAlert,
  type LucideIcon,
} from 'lucide-react'
import type { ReactNode } from 'react'
import type { ApiError } from '../../services/apiClient'
import type { MlResult, Severity, TrendDirection } from '../../types/api'
import { cn, formatDateTime, formatSignedPercent } from '../../utils/format'
import { formatDuration, SEVERITY_COLOR, SEVERITY_LABEL } from '../../utils/ml'
import { UnavailableNotice } from '../analytics/ChartCard'
import { Button } from '../ui/Button'
import { Card, CardBody, CardHeader } from '../ui/Card'
import { Alert } from '../ui/Feedback'
import { Skeleton } from '../ui/Layout'

// --- The states every ML module can be in --------------------------------------------------

interface JobStateProps<Result, Metrics> {
  /** Used in headings: "Forecast unavailable", "Preparing the forecast…". */
  subject: string
  data: MlResult<Result, Metrics> | null
  error: ApiError | null
  loading: boolean
  running: boolean
  /** Shown while the model trains. */
  runningText?: string
  onRetry?: () => void
  children: (result: Result, envelope: MlResult<Result, Metrics>) => ReactNode
}

/**
 * Renders the right thing for a result's state: loading, training in the background,
 * unavailable (with the reason), failed (with a retry), or the result itself.
 */
export function JobState<Result, Metrics>({
  subject,
  data,
  error,
  loading,
  running,
  runningText,
  onRetry,
  children,
}: JobStateProps<Result, Metrics>) {
  const retry = onRetry && (
    <Button size="sm" variant="secondary" onClick={onRetry} icon={<RefreshCw className="size-4" />}>
      Run again
    </Button>
  )
  if (loading) return <Skeleton className="h-64 w-full" />
  if (error && !data) return <Alert tone="error" action={retry}>{error.message}</Alert>
  if (!data) return null

  if (data.status === 'UNAVAILABLE') {
    return (
      <Card>
        <CardBody>
          <UnavailableNotice label={`${subject} unavailable`} reason={data.message ?? 'This dataset cannot support this analysis.'} />
        </CardBody>
      </Card>
    )
  }
  if (data.status === 'FAILED') {
    return (
      <Alert tone="error" title={`${subject} could not be completed`} action={retry}>
        {data.message}
      </Alert>
    )
  }
  if (running || data.status !== 'COMPLETED' || data.result === null) {
    return (
      <Card>
        <CardBody className="flex items-center gap-3 text-sm" role="status" aria-live="polite">
          <LoaderCircle className="size-5 shrink-0 animate-spin text-accent" aria-hidden />
          <div>
            <p className="font-medium">{runningText ?? `Preparing ${subject.toLowerCase()}…`}</p>
            <p className="mt-0.5 text-muted">
              This runs in the background and is saved when it finishes — you can leave this page.
            </p>
          </div>
        </CardBody>
      </Card>
    )
  }
  return (
    <>
      {error && <Alert tone="error" action={retry}>{error.message}</Alert>}
      {children(data.result, data)}
    </>
  )
}

// --- Model information ------------------------------------------------------------------------

interface Fact {
  icon: LucideIcon
  label: string
  value: ReactNode
}

interface ModelInfoProps {
  title?: string
  envelope: MlResult<unknown, unknown>
  /** What the model was trained / computed on, in a sentence. */
  dataUsed: ReactNode
  /** The basic evaluation metric(s), or an honest statement that there is none. */
  evaluation: ReactNode
  action?: ReactNode
}

/** "Which model, why, on what data, how good, and when" for one result. */
export function ModelInfo({ title = 'Model information', envelope, dataUsed, evaluation, action }: ModelInfoProps) {
  const model = envelope.model
  if (!model) return null
  const facts: Fact[] = [
    { icon: Cpu, label: 'Model', value: <span className="font-medium">{model.name}</span> },
    { icon: Lightbulb, label: 'Why this model', value: model.reason },
    { icon: Database, label: 'Data used', value: dataUsed },
    { icon: Target, label: 'Evaluation', value: evaluation },
    {
      icon: Clock,
      label: 'Result from',
      value: (
        <>
          {formatDateTime(envelope.completed_at)}
          {envelope.duration_ms !== null && (
            <span className="text-muted"> · took {formatDuration(envelope.duration_ms)}</span>
          )}
        </>
      ),
    },
  ]
  return (
    <Card>
      <CardHeader title={title} description="Stored with this result; nothing is retrained when you reload the page." action={action} />
      <dl className="divide-y divide-muted/15">
        {facts.map(({ icon: Icon, label, value }) => (
          <div key={label} className="grid gap-1 px-6 py-3.5 text-sm sm:grid-cols-[11rem_minmax(0,1fr)] sm:gap-4">
            <dt className="flex items-center gap-2 text-muted">
              <Icon className="size-4 shrink-0" aria-hidden />
              {label}
            </dt>
            <dd>{value}</dd>
          </div>
        ))}
      </dl>
    </Card>
  )
}

/** Caveats and decisions the analysis made about the data. */
export function Notes({ notes }: { notes: string[] }) {
  if (notes.length === 0) return null
  return (
    <Card className="border-dashed shadow-none">
      <CardBody>
        <h3 className="text-sm font-semibold">Good to know</h3>
        <ul className="mt-2 list-disc space-y-1.5 pl-5 text-sm text-muted">
          {notes.map((note) => (
            <li key={note}>{note}</li>
          ))}
        </ul>
      </CardBody>
    </Card>
  )
}

// --- Small display pieces ---------------------------------------------------------------------

/** A share of a whole: the fill and its track are steps of the same hue. */
export function Meter({ value, label }: { value: number | null; label: string }) {
  const share = Math.max(0, Math.min(1, value ?? 0))
  return (
    <div
      className="h-1.5 w-full overflow-hidden rounded-full bg-accent/25"
      role="meter"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(share * 100)}
    >
      <div className="h-full rounded-full bg-(--chart-series)" style={{ width: `${share * 100}%` }} />
    </div>
  )
}

// Severity never relies on colour alone: always an icon and a word.
const SEVERITY_ICON: Record<Severity, LucideIcon> = { low: CircleAlert, medium: TriangleAlert, high: TriangleAlert }

export function SeverityBadge({ severity }: { severity: Severity }) {
  const Icon = SEVERITY_ICON[severity]
  return (
    <span className="inline-flex items-center gap-1.5 text-sm font-medium whitespace-nowrap">
      <Icon className="size-4" style={{ color: SEVERITY_COLOR[severity] }} aria-hidden />
      {SEVERITY_LABEL[severity]}
    </span>
  )
}

const TRENDS: Record<TrendDirection, { label: string; icon: LucideIcon; tone: string }> = {
  rising: { label: 'Rising', icon: ArrowUpRight, tone: 'text-success' },
  falling: { label: 'Falling', icon: ArrowDownRight, tone: 'text-danger' },
  steady: { label: 'No clear trend', icon: Minus, tone: 'text-muted' },
  unknown: { label: 'Not enough history', icon: Minus, tone: 'text-muted' },
}

export function TrendLabel({ direction }: { direction: TrendDirection }) {
  const { label, icon: Icon, tone } = TRENDS[direction]
  return (
    <span className="inline-flex items-center gap-1 text-sm whitespace-nowrap">
      <Icon className={cn('size-4', tone)} aria-hidden />
      {label}
    </span>
  )
}

/** A signed change; the arrow and sign carry direction, the colour only reinforces it. */
export function Change({ value }: { value: number }) {
  const Icon = value > 0 ? ArrowUpRight : value < 0 ? ArrowDownRight : Minus
  const tone = value > 0 ? 'text-success' : value < 0 ? 'text-danger' : 'text-muted'
  return (
    <span className="inline-flex items-center gap-0.5 font-mono font-medium whitespace-nowrap tabular-nums">
      <Icon className={cn('size-4', tone)} aria-hidden />
      {formatSignedPercent(value)}
    </span>
  )
}

/**
 * A word-sized trend line. One series, so no legend: the column header names it.
 * The line recedes (label ink); only the latest point takes the series colour.
 */
export function Sparkline({ values, label }: { values: number[]; label: string }) {
  const width = 96
  const height = 28
  const pad = 4
  if (values.length < 2) return <span className="text-muted">—</span>
  const low = Math.min(...values)
  const high = Math.max(...values)
  const x = (index: number) => pad + (index / (values.length - 1)) * (width - 2 * pad)
  const y = (value: number) => (high === low ? height / 2 : height - pad - ((value - low) / (high - low)) * (height - 2 * pad))
  const points = values.map((value, index) => `${x(index).toFixed(1)},${y(value).toFixed(1)}`).join(' ')
  const last = values.length - 1
  return (
    <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img" aria-label={label} className="shrink-0">
      <polyline points={points} fill="none" stroke="var(--chart-context)" strokeWidth={1.5} strokeLinejoin="round" strokeLinecap="round" />
      <circle cx={x(last)} cy={y(values[last])} r={3} fill="var(--chart-series)" stroke="var(--chart-surface)" strokeWidth={1.5} />
    </svg>
  )
}

/** One swatch of a chart legend: a line key for lines, a dot for markers, a box for fills. */
export function LegendKey({ kind, color, label, dashed }: { kind: 'line' | 'dot' | 'band'; color: string; label: string; dashed?: boolean }) {
  return (
    <span className="inline-flex items-center gap-1.5 text-xs text-muted">
      {kind === 'line' && (
        <svg width="20" height="6" aria-hidden>
          <line x1="1" y1="3" x2="19" y2="3" stroke={color} strokeWidth="2" strokeLinecap="round" strokeDasharray={dashed ? '5 4' : undefined} />
        </svg>
      )}
      {kind === 'dot' && <span aria-hidden className="size-2.5 rounded-full" style={{ background: color }} />}
      {kind === 'band' && <span aria-hidden className="h-2.5 w-4 rounded-sm" style={{ background: color }} />}
      {label}
    </span>
  )
}
