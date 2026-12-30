import { Lock, TrendingDown, TrendingUp } from 'lucide-react'
import type { ReactNode } from 'react'
import { cn } from '../../utils/format'
import { Card } from '../ui/Card'

interface Delta {
  text: string
  direction: 'up' | 'down' | 'flat'
  /** Whether "up" is good for this measure (colour = direction × goodness). */
  upIsGood?: boolean
}

interface StatTileProps {
  label: string
  value?: string
  hint?: ReactNode
  delta?: Delta
  /** Shown instead of a value when the dataset can't support this metric. */
  unavailableReason?: string | null
  hero?: boolean
}

export function StatTile({ label, value, hint, delta, unavailableReason, hero }: StatTileProps) {
  const good = delta && delta.direction !== 'flat' && (delta.direction === 'up') === (delta.upIsGood ?? true)
  return (
    <Card className={cn('p-5', unavailableReason && 'border-dashed bg-canvas/40 shadow-none')}>
      <p className="text-sm font-medium tracking-label text-muted uppercase">{label}</p>
      {unavailableReason ? (
        <div className="mt-2">
          <p className="flex items-center gap-1.5 text-base font-semibold text-muted">
            <Lock className="size-4" aria-hidden /> Unavailable
          </p>
          <p className="mt-1 text-xs text-muted">{unavailableReason}</p>
        </div>
      ) : (
        <>
          <p className={cn('mt-1 font-mono font-semibold tracking-kpi', hero ? 'text-5xl' : 'text-2xl')}>{value}</p>
          {delta && (
            <p
              className={cn(
                'mt-2 flex items-center gap-1 text-sm font-medium',
                delta.direction === 'flat'
                  ? 'text-muted'
                  : good
                    ? 'text-success'
                    : 'text-danger',
              )}
            >
              {delta.direction === 'up' && <TrendingUp className="size-4" aria-hidden />}
              {delta.direction === 'down' && <TrendingDown className="size-4" aria-hidden />}
              {delta.text}
            </p>
          )}
          {hint && <p className="mt-1 text-xs text-muted">{hint}</p>}
        </>
      )}
    </Card>
  )
}
