import { CircleAlert, CircleCheck, Info, LoaderCircle, TriangleAlert, X } from 'lucide-react'
import type { ReactNode } from 'react'
import type { ConnectionStatus, ImportStatus } from '../../types/api'
import { cn } from '../../utils/format'

type Tone = 'info' | 'success' | 'warning' | 'error'

const alertTones: Record<Tone, { box: string; icon: ReactNode }> = {
  info: {
    box: 'border-info/40 bg-info/10 text-ink',
    icon: <Info className="size-5 text-info" aria-hidden />,
  },
  success: {
    box: 'border-success/40 bg-success/10 text-ink',
    icon: <CircleCheck className="size-5 text-success" aria-hidden />,
  },
  warning: {
    box: 'border-warning/40 bg-warning/10 text-ink',
    icon: <TriangleAlert className="size-5 text-warning" aria-hidden />,
  },
  error: {
    box: 'border-danger/40 bg-danger/10 text-ink',
    icon: <CircleAlert className="size-5 text-danger" aria-hidden />,
  },
}

interface AlertProps {
  tone?: Tone
  title?: ReactNode
  children?: ReactNode
  action?: ReactNode
  onDismiss?: () => void
  className?: string
}

export function Alert({ tone = 'info', title, children, action, onDismiss, className }: AlertProps) {
  const { box, icon } = alertTones[tone]
  return (
    <div
      role={tone === 'error' ? 'alert' : 'status'}
      className={cn('flex gap-3 rounded-xl border px-4 py-3 text-sm', box, className)}
    >
      <div className="mt-px shrink-0">{icon}</div>
      <div className="min-w-0 flex-1">
        {title && <p className="font-medium">{title}</p>}
        {children && <div className={cn(title ? 'mt-0.5' : undefined, 'opacity-90')}>{children}</div>}
        {action && <div className="mt-3">{action}</div>}
      </div>
      {onDismiss && (
        <button type="button" onClick={onDismiss} className="shrink-0 opacity-60 hover:opacity-100" aria-label="Dismiss">
          <X className="size-4" />
        </button>
      )}
    </div>
  )
}

type BadgeTone = 'neutral' | 'success' | 'warning' | 'error' | 'info'

const badgeTones: Record<BadgeTone, string> = {
  neutral: 'bg-surface/60 text-ink',
  success: 'bg-success/20 text-ink',
  warning: 'bg-warning/20 text-ink',
  error: 'bg-danger/20 text-ink',
  info: 'bg-info/20 text-ink',
}

export function Badge({ tone = 'neutral', children, className }: { tone?: BadgeTone; children: ReactNode; className?: string }) {
  return (
    <span
      className={cn(
        'inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-xs font-medium whitespace-nowrap',
        badgeTones[tone],
        className,
      )}
    >
      {children}
    </span>
  )
}

const connectionStatus: Record<ConnectionStatus, { tone: BadgeTone; label: string }> = {
  PENDING: { tone: 'info', label: 'Validated · not imported' },
  CONNECTED: { tone: 'success', label: 'Connected' },
  ERROR: { tone: 'error', label: 'Needs attention' },
  DISCONNECTED: { tone: 'neutral', label: 'Disconnected' },
}

export function ConnectionStatusBadge({ status }: { status: ConnectionStatus }) {
  const { tone, label } = connectionStatus[status]
  return <Badge tone={tone}>{label}</Badge>
}

const importStatus: Record<ImportStatus, { tone: BadgeTone; label: string }> = {
  RUNNING: { tone: 'info', label: 'Importing' },
  SUCCEEDED: { tone: 'success', label: 'Imported' },
  FAILED: { tone: 'error', label: 'Import failed' },
}

export function ImportStatusBadge({ status }: { status: ImportStatus }) {
  const { tone, label } = importStatus[status]
  return <Badge tone={tone}>{label}</Badge>
}

export function Spinner({ label, className }: { label?: string; className?: string }) {
  return (
    <div className={cn('flex items-center gap-2 text-sm text-muted', className)} role="status">
      <LoaderCircle className="size-4 animate-spin" aria-hidden />
      <span>{label ?? 'Loading…'}</span>
    </div>
  )
}

export function PageLoader({ label }: { label?: string }) {
  return (
    <div className="flex min-h-[40vh] items-center justify-center">
      <Spinner label={label} />
    </div>
  )
}

interface EmptyStateProps {
  icon: ReactNode
  title: string
  description?: ReactNode
  action?: ReactNode
}

export function EmptyState({ icon, title, description, action }: EmptyStateProps) {
  return (
    <div className="flex flex-col items-center px-6 py-12 text-center">
      <div className="flex size-12 items-center justify-center rounded-2xl bg-surface/60 text-muted">
        {icon}
      </div>
      <h3 className="mt-4 text-base font-semibold">{title}</h3>
      {description && <p className="mt-1 max-w-sm text-sm text-muted">{description}</p>}
      {action && <div className="mt-5">{action}</div>}
    </div>
  )
}
