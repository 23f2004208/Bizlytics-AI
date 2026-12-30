import { cn } from '../../utils/format'

/*
 * The logo lotus, breathing: it slowly swells and settles while the warm glow behind it rises
 * and fades in step. The motion lives in index.css (.lotus-*); with reduced motion it simply
 * stays still. The dark theme shows the version with light outlines, like the header logo.
 */
export function BreathingLotus({ className }: { className?: string }) {
  return (
    <div className={cn('lotus relative', className)} aria-hidden>
      <div className="lotus-glow" />
      <div className="lotus-breath relative">
        {/* Lazy, so the browser only downloads the one the current theme shows. */}
        <img src="/brand/lotus-hero-light.webp?v=3" alt="" width={912} height={549} loading="lazy" className="block h-auto w-full dark:hidden" />
        <img src="/brand/lotus-hero-dark.webp?v=3" alt="" width={912} height={549} loading="lazy" className="hidden h-auto w-full dark:block" />
      </div>
    </div>
  )
}
