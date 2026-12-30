import { Check, TriangleAlert } from 'lucide-react'
import type { OnboardingStep } from '../../utils/onboarding'
import { cn } from '../../utils/format'

export function OnboardingStepper({ steps }: { steps: OnboardingStep[] }) {
  return (
    <ol className="space-y-1" aria-label="Onboarding progress">
      {steps.map((step, index) => {
        const last = index === steps.length - 1
        return (
          <li key={step.key} className="relative flex gap-4 pb-6 last:pb-0" aria-current={step.state === 'current' ? 'step' : undefined}>
            {!last && (
              <span
                className={cn(
                  'absolute top-9 left-[17px] h-[calc(100%-2.25rem)] w-px',
                  step.state === 'complete' ? 'bg-accent/60' : 'bg-surface',
                )}
                aria-hidden
              />
            )}
            <span
              className={cn(
                'relative z-10 flex size-9 shrink-0 items-center justify-center rounded-full border text-sm font-semibold',
                step.state === 'complete' && 'border-accent-strong bg-accent-strong text-on-accent',
                step.state === 'current' &&
                  'border-accent bg-canvas/50 text-ink ring-4 ring-accent/25',
                step.state === 'attention' && 'border-warning bg-warning/15 text-ink',
                step.state === 'upcoming' && 'border-muted/25 bg-canvas/50 text-muted',
              )}
            >
              {step.state === 'complete' ? (
                <Check className="size-4" aria-hidden />
              ) : step.state === 'attention' ? (
                <TriangleAlert className="size-4" aria-hidden />
              ) : (
                index + 1
              )}
            </span>
            <div className="pt-1.5">
              <p
                className={cn(
                  'text-sm font-medium',
                  step.state === 'upcoming' && 'text-muted',
                )}
              >
                {step.title}
                <span className="sr-only">
                  {' '}
                  — {step.state === 'complete' ? 'done' : step.state === 'attention' ? 'needs attention' : step.state}
                </span>
              </p>
              <p className="text-xs text-muted">{step.description}</p>
            </div>
          </li>
        )
      })}
    </ol>
  )
}
