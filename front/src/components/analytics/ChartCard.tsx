import { ChartColumn, Lock, Table2 } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { cn } from '../../utils/format'
import { Card } from '../ui/Card'
import { Alert } from '../ui/Feedback'
import { Skeleton } from '../ui/Layout'

type View = 'chart' | 'table'

interface ChartCardProps {
  title: string
  subtitle?: ReactNode
  /** First load: nothing to show yet. */
  loading?: boolean
  /** Refetching: keep the previous render, dimmed (no skeleton flash). */
  refreshing?: boolean
  error?: string | null
  /** When the dataset can't support this view, say why instead of drawing anything. */
  unavailableReason?: string | null
  actions?: ReactNode
  skeletonHeight?: string
  className?: string
  /** Render prop: the chart or its table-view twin. */
  children: (view: View) => ReactNode
}

export function ChartCard({
  title,
  subtitle,
  loading,
  refreshing,
  error,
  unavailableReason,
  actions,
  skeletonHeight = 'h-64',
  className,
  children,
}: ChartCardProps) {
  const [view, setView] = useState<View>('chart')
  const ready = !loading && !error && !unavailableReason

  return (
    <Card className={cn('flex flex-col', className)}>
      <div className="flex flex-wrap items-start justify-between gap-3 px-5 pt-5">
        <div className="min-w-0">
          <h3 className="font-semibold tracking-heading">{title}</h3>
          {subtitle && <p className="mt-0.5 text-sm text-muted">{subtitle}</p>}
        </div>
        <div className="flex items-center gap-2">
          {ready && actions}
          {ready && (
            <button
              type="button"
              onClick={() => setView(view === 'chart' ? 'table' : 'chart')}
              className="flex h-8 items-center gap-1.5 rounded-lg border border-muted/25 px-2.5 text-xs font-medium text-muted hover:bg-canvas/70"
              aria-pressed={view === 'table'}
              aria-label={view === 'chart' ? `Show ${title} as a table` : `Show ${title} as a chart`}
            >
              {view === 'chart' ? <Table2 className="size-3.5" /> : <ChartColumn className="size-3.5" />}
              {view === 'chart' ? 'Table' : 'Chart'}
            </button>
          )}
        </div>
      </div>
      <div className="flex-1 px-5 pt-4 pb-5">
        {loading && <Skeleton className={cn('w-full', skeletonHeight)} />}
        {!loading && error && <Alert tone="error">{error}</Alert>}
        {!loading && !error && unavailableReason && <UnavailableNotice reason={unavailableReason} />}
        {ready && (
          <div className={cn('transition-opacity', refreshing && 'opacity-50')} aria-busy={refreshing || undefined}>
            {children(view)}
          </div>
        )}
      </div>
    </Card>
  )
}

export function UnavailableNotice({ reason, label = 'Unavailable' }: { reason: string; label?: string }) {
  return (
    <div className="flex items-start gap-3 rounded-xl border border-dashed border-muted/25 px-4 py-5 text-sm">
      <Lock className="mt-0.5 size-4 shrink-0 text-muted" aria-hidden />
      <div>
        <p className="font-medium">{label}</p>
        <p className="mt-0.5 text-muted">{reason}</p>
      </div>
    </div>
  )
}
