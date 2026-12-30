import { ArrowRight, BrainCircuit, ChartLine, FileSpreadsheet, Lock, Plug, Sparkles, Table2 } from 'lucide-react'
import type { ReactNode } from 'react'
import { ComingNext } from '../components/layout/layouts'
import { BreathingLotus } from '../components/ui/BreathingLotus'
import { ButtonLink } from '../components/ui/Button'
import { Card } from '../components/ui/Card'
import { useAuth } from '../hooks/useAuth'
import { homePathFor } from '../utils/navigation'

function Feature({ icon, title, children, badge }: { icon: ReactNode; title: string; children: ReactNode; badge?: string }) {
  return (
    <Card className="p-6">
      <div className="flex items-center justify-between">
        <div className="flex size-10 items-center justify-center rounded-xl bg-ink text-accent-strong dark:bg-ink/10">
          {icon}
        </div>
        {badge && <ComingNext>{badge}</ComingNext>}
      </div>
      <h3 className="mt-5 font-semibold tracking-heading">{title}</h3>
      <p className="mt-2 text-sm leading-relaxed text-muted">{children}</p>
    </Card>
  )
}

export function LandingPage() {
  const { status, session } = useAuth()
  const signedIn = status === 'authenticated' && session

  return (
    <>
      <section className="mx-auto max-w-6xl px-4 pt-16 pb-20 sm:px-6 sm:pt-24 lg:flex lg:items-center lg:justify-between lg:gap-10">
        <div className="max-w-3xl">
          <p className="glass inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-medium text-muted shadow-none">
            <span className="size-1.5 rounded-full bg-accent" />
            Sales intelligence for small and medium businesses
          </p>
          <h1 className="mt-6 text-4xl font-semibold tracking-heading text-balance sm:text-6xl">
            Turn the sales sheet you already keep into clear business answers.
          </h1>
          <p className="mt-6 max-w-2xl text-lg text-muted">
            Bizlytics AI reads your sales sheet — an Excel or CSV file, or a Google Sheet link — understands its structure,
            whatever your business sells, and builds analytics on top of it. No new tools to learn, no data re-entry.
          </p>
          <div className="mt-10 flex flex-wrap gap-3">
            {signedIn ? (
              <ButtonLink to={homePathFor(session)} size="lg" icon={<ArrowRight className="size-4" />}>
                Open your workspace
              </ButtonLink>
            ) : (
              <>
                <ButtonLink to="/register" size="lg">
                  Create your account
                  <ArrowRight className="size-4" />
                </ButtonLink>
                <ButtonLink to="/login" variant="secondary" size="lg">
                  Sign in
                </ButtonLink>
              </>
            )}
          </div>
        </div>
        <BreathingLotus className="mx-auto mt-14 block w-64 sm:w-72 lg:mx-0 lg:mt-0 lg:w-[22rem] lg:shrink-0" />
      </section>

      <section className="glass border-y py-16">
        <div className="mx-auto max-w-6xl px-4 sm:px-6">
          <h2 className="text-sm font-medium tracking-label text-muted uppercase">
            How it works
          </h2>
          <ol className="mt-8 grid gap-6 md:grid-cols-3">
            {[
              { icon: <Plug className="size-5" />, title: 'Add your sales data', text: 'Upload a CSV or Excel file, or paste a Google Sheet link. No Google sign-in needed.' },
              { icon: <FileSpreadsheet className="size-5" />, title: 'Let Bizlytics read it', text: 'Columns are recognised, dates and amounts cleaned, problem rows set aside with reasons.' },
              { icon: <Table2 className="size-5" />, title: 'Review your data', text: 'See detected columns, types and rows before anything else happens.' },
            ].map((step, index) => (
              <li key={step.title} className="flex gap-4">
                <span className="flex size-10 shrink-0 items-center justify-center rounded-full border border-muted/25 text-sm font-semibold">
                  {index + 1}
                </span>
                <div>
                  <p className="flex items-center gap-2 font-semibold">
                    {step.icon}
                    {step.title}
                  </p>
                  <p className="mt-1 text-sm text-muted">{step.text}</p>
                </div>
              </li>
            ))}
          </ol>
        </div>
      </section>

      <section className="mx-auto max-w-6xl px-4 py-20 sm:px-6">
        <div className="grid gap-6 md:grid-cols-2 xl:grid-cols-4">
          <Feature icon={<FileSpreadsheet className="size-5" />} title="Works with the sheet you have">
            Excel, CSV or Google Sheets. A shared Google Sheet is re-read on a schedule as you add sales; Bizlytics
            never edits it.
          </Feature>
          <Feature icon={<ChartLine className="size-5" />} title="An adaptive sales dashboard">
            Revenue, trends, products and categories — built only from the columns your sheet actually has.
          </Feature>
          <Feature icon={<BrainCircuit className="size-5" />} title="Machine-learning analytics">
            Forecasts, anomaly detection, product trends, market baskets and customer segments — each one only where
            your data can support it, with the reason shown when it can’t.
          </Feature>
          <Feature icon={<Sparkles className="size-5" />} title="AI insights you can check">
            What to consider doing, in plain language. Every insight is written from your computed analytics and shows
            the evidence it rests on — and says so when the data can’t answer.
          </Feature>
        </div>
        <div className="glass mt-10 flex items-start gap-3 rounded-2xl border p-6 text-sm text-muted">
          <Lock className="mt-0.5 size-5 shrink-0 text-accent" />
          <p>
            <span className="font-medium text-ink">Built with privacy in mind.</span> Bizlytics never asks you
            to sign in with Google: it reads only the file you upload or the sheet you share by link, and keeps every
            business’s data isolated.
          </p>
        </div>
      </section>
    </>
  )
}
