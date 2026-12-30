import { LoaderCircle, Plug, RefreshCw, SlidersHorizontal } from 'lucide-react'
import { useSearchParams } from 'react-router'
import { AskPanel } from '../components/ai/AskPanel'
import { InsightCard, UnavailableInsights } from '../components/ai/InsightCard'
import { PageHeader } from '../components/ui/Brand'
import { Button, ButtonLink } from '../components/ui/Button'
import { Card, CardBody } from '../components/ui/Card'
import { Alert, EmptyState } from '../components/ui/Feedback'
import { Skeleton, Tabs } from '../components/ui/Layout'
import { useSession } from '../hooks/useAuth'
import { useJob } from '../hooks/useMlJob'
import { useResource } from '../hooks/useResource'
import { aiService, dataSourceService } from '../services/bizlyticsApi'
import type { AIInsights } from '../types/api'
import { INSIGHT_SECTIONS, insightsOfKind } from '../utils/insights'

type Tab = 'insights' | 'ask'

function Insights({ data }: { data: AIInsights }) {
  return (
    <div className="space-y-8">
      {data.insights.length === 0 && (
        <Alert tone="info" title="No insights for this dataset yet">
          The analyses this sheet supports have not produced anything to report. The reasons are listed below.
        </Alert>
      )}

      {INSIGHT_SECTIONS.map((section) => {
        const insights = insightsOfKind(data.insights, section.kind)
        if (insights.length === 0) return null
        return (
          <section key={section.kind} aria-labelledby={`insights-${section.kind}`}>
            <h2 id={`insights-${section.kind}`} className="text-lg font-semibold tracking-heading">
              {section.title}
            </h2>
            <p className="mt-1 text-sm text-muted">{section.description}</p>
            {/* With two columns, a card left alone in the last row takes the whole row. */}
            <div className="mt-4 grid gap-4 lg:grid-cols-2 lg:[&>*:last-child:nth-child(odd)]:col-span-2">
              {insights.map((insight) => (
                <InsightCard key={insight.id} insight={insight} />
              ))}
            </div>
          </section>
        )
      })}

      <UnavailableInsights items={data.unavailable} />
    </div>
  )
}

export function AIInsightsPage() {
  const session = useSession()
  const [params, setParams] = useSearchParams()
  const requested = Number(params.get('source')) || null
  const tab: Tab = params.get('tab') === 'ask' ? 'ask' : 'insights'

  const sources = useResource((signal) => dataSourceService.list(signal), 'sources')
  // Stored insights are read; if there are none for this dataset yet, they are prepared once.
  const job = useJob<AIInsights>(
    `insights:${requested}`,
    (signal) => aiService.insights(requested, signal),
    () => aiService.prepare(requested),
  )
  const data = job.data
  const dataset = data?.dataset ?? null
  const ready = data?.status === 'COMPLETED' && !job.running

  const analysedSources = (sources.data ?? []).filter((source) =>
    ['COMPLETED', 'NEEDS_MAPPING'].includes(source.latest_import?.processing_status ?? ''),
  )

  function update(changes: Record<string, string | null>) {
    const next = new URLSearchParams(params)
    for (const [name, value] of Object.entries(changes)) {
      if (value === null) next.delete(name)
      else next.set(name, value)
    }
    setParams(next)
  }

  const refresh = () => job.run(() => aiService.prepare(requested, { force: true }))

  const header = (
    <PageHeader
      eyebrow={`${session.business?.business_name ?? 'Bizlytics'} · AI Insights`}
      title="What should the business consider doing?"
      description={
        dataset
          ? `${dataset.spreadsheet_name} · ${dataset.sheet_name} — written from the analytics already computed for this sheet. Every insight shows the evidence it rests on.`
          : 'Evidence-based insights and suggestions from your sales analytics.'
      }
      actions={
        ready ? (
          <Button variant="secondary" onClick={refresh} icon={<RefreshCw className="size-4" />}>
            Refresh insights
          </Button>
        ) : undefined
      }
    />
  )

  if (job.error?.code === 'NO_DATASET') {
    return (
      <div>
        {header}
        <Card>
          <EmptyState
            icon={<Plug className="size-6" />}
            title="No sales data analysed yet"
            description="Connect a Google Sheet and import it — insights are written from whatever your data can support."
            action={<ButtonLink to="/onboarding">Connect your sales data</ButtonLink>}
          />
        </Card>
      </div>
    )
  }

  return (
    <div className="space-y-6">
      {header}

      {analysedSources.length > 1 && (
        <div className="flex flex-wrap items-center gap-3">
          <label htmlFor="insights-source" className="text-sm font-medium">
            Data source
          </label>
          <select
            id="insights-source"
            value={dataset?.data_source_id ?? requested ?? ''}
            onChange={(event) => setParams(event.target.value ? { source: event.target.value } : {})}
            className="glass rounded-lg border border-muted/25 px-3 py-2 text-sm"
          >
            {analysedSources.map((source) => (
              <option key={source.id} value={source.id}>
                {source.spreadsheet_name} · {source.sheet_name}
              </option>
            ))}
          </select>
        </div>
      )}

      {job.loading && (
        <div className="space-y-4" aria-busy="true" aria-label="Loading AI insights">
          <Skeleton className="h-10 w-full" />
          <Skeleton className="h-64 w-full" />
        </div>
      )}
      {job.error && (
        <Alert tone="error" action={<Button size="sm" variant="secondary" onClick={() => job.run(() => aiService.prepare(requested))}>Try again</Button>}>
          {job.error.message}
        </Alert>
      )}

      {data && dataset && (
        <>
          <Tabs<Tab>
            label="AI insights sections"
            active={tab}
            onChange={(next) => update({ tab: next === 'ask' ? 'ask' : null })}
            tabs={[
              { id: 'insights', label: 'Insights' },
              { id: 'ask', label: 'Ask Bizlytics' },
            ]}
          />

          <div role="tabpanel" aria-label={tab === 'ask' ? 'Ask Bizlytics' : 'Insights'}>
            {tab === 'insights' && (
              <>
                {data.status === 'UNAVAILABLE' && (
                  <Alert
                    tone="warning"
                    title="Map your columns first"
                    action={
                      <ButtonLink to={`/data/${dataset.data_source_id}?tab=overview&mapping=1`} size="sm" icon={<SlidersHorizontal className="size-4" />}>
                        Map columns
                      </ButtonLink>
                    }
                  >
                    {data.message}
                  </Alert>
                )}
                {data.status === 'FAILED' && !job.running && (
                  <Alert tone="error" title="The insights could not be prepared" action={<Button size="sm" variant="secondary" onClick={refresh}>Try again</Button>}>
                    {data.message}
                  </Alert>
                )}
                {(job.running || data.status === 'PENDING' || data.status === 'RUNNING' || data.status === 'NOT_RUN') &&
                  data.status !== 'UNAVAILABLE' && (
                    <Card>
                      <CardBody className="flex items-center gap-3 text-sm" role="status" aria-live="polite">
                        <LoaderCircle className="size-5 shrink-0 animate-spin text-accent" aria-hidden />
                        <div>
                          <p className="font-medium">Preparing your insights…</p>
                          <p className="mt-0.5 text-muted">
                            Any analysis this sheet supports that has not been run yet is computed first. This happens in
                            the background and is saved — you can leave this page.
                          </p>
                        </div>
                      </CardBody>
                    </Card>
                  )}
                {ready && <Insights data={data} />}
              </>
            )}
            {tab === 'ask' && <AskPanel key={dataset.data_source_id} sourceId={dataset.data_source_id} ready={ready} />}
          </div>
        </>
      )}
    </div>
  )
}
