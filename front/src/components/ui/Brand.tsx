import { Monitor, Moon, Sun } from 'lucide-react'
import type { ReactNode } from 'react'
import { Link } from 'react-router'
import { useTheme, type ThemePreference } from '../../hooks/useTheme'
import { cn } from '../../utils/format'

export function Logo({ to = '/', compact = false }: { to?: string; compact?: boolean }) {
  return (
    <Link to={to} className="flex items-center gap-2.5 font-semibold tracking-heading" aria-label="Bizlytics AI home">
      {/* The lotus has dark outlines; the dark theme swaps in a copy with light outlines. */}
      <img src="/brand/lotus.png" alt="" width={50} height={32} className="h-8 w-auto shrink-0 dark:hidden" />
      <img src="/brand/lotus-dark.png" alt="" width={50} height={32} className="hidden h-8 w-auto shrink-0 dark:block" />
      {!compact && (
        <span className="text-[15px]">
          Bizlytics <span className="text-accent">AI</span>
        </span>
      )}
    </Link>
  )
}

const themeOptions: { value: ThemePreference; label: string; icon: ReactNode }[] = [
  { value: 'light', label: 'Light theme', icon: <Sun className="size-4" /> },
  { value: 'dark', label: 'Dark theme', icon: <Moon className="size-4" /> },
  { value: 'system', label: 'Match system theme', icon: <Monitor className="size-4" /> },
]

export function ThemeToggle() {
  const { preference, setPreference } = useTheme()
  return (
    <div
      role="radiogroup"
      aria-label="Color theme"
      className="flex items-center rounded-lg border border-muted/25 bg-canvas/50 p-0.5"
    >
      {themeOptions.map((option) => (
        <button
          key={option.value}
          type="button"
          role="radio"
          aria-checked={preference === option.value}
          aria-label={option.label}
          title={option.label}
          onClick={() => setPreference(option.value)}
          className={cn(
            'flex size-7 items-center justify-center rounded-md transition-colors',
            preference === option.value
              ? 'bg-accent/30 text-ink'
              : 'text-muted hover:text-ink',
          )}
        >
          {option.icon}
        </button>
      ))}
    </div>
  )
}

interface PageHeaderProps {
  eyebrow?: string
  title: string
  description?: ReactNode
  actions?: ReactNode
}

export function PageHeader({ eyebrow, title, description, actions }: PageHeaderProps) {
  return (
    <div className="mb-8 flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
      <div>
        {eyebrow && (
          <p className="mb-2 text-xs font-medium tracking-label text-muted uppercase">
            {eyebrow}
          </p>
        )}
        <h1 className="text-2xl font-semibold tracking-heading sm:text-3xl">{title}</h1>
        {description && <p className="mt-2 max-w-2xl text-muted">{description}</p>}
      </div>
      {actions && <div className="flex shrink-0 flex-wrap gap-2">{actions}</div>}
    </div>
  )
}
