import { ArrowRight, CircleCheck, FileSpreadsheet, Plug, Table2 } from 'lucide-react'
import { useEffect, type ReactNode } from 'react'
import { ConnectionSummary } from '../components/onboarding/DatasetPreview'
import { OnboardingStepper } from '../components/onboarding/OnboardingStepper'
import { PageHeader } from '../components/ui/Brand'
import { ButtonLink } from '../components/ui/Button'
import { Card, CardBody, CardHeader } from '../components/ui/Card'
import { Alert, Spinner } from '../components/ui/Feedback'
import { useAuth, useSession } from '../hooks/useAuth'
import { useResource } from '../hooks/useResource'
import { dataSourceService } from '../services/bizlyticsApi'
import { deriveOnboardingSteps, nextOnboardingPath } from '../utils/onboarding'

export function OnboardingPage() {
  const session = useSession()
  const { refresh } = useAuth()
  const status = session.onboarding
  const latestId = status.latest_data_source_id

  // Always show fresh progress (e.g. after an import finished).
  useEffect(() => {
    void refresh()
  }, [refresh])

  const latest = useResource((signal) => dataSourceService.get(latestId as number, signal), latestId)
  const steps = deriveOnboardingSteps(status, latest.data)
  const nextPath = nextOnboardingPath(status)
  const lastImport = latest.data?.latest_import

  let next: { icon: ReactNode; title: string; text: string; cta: string }
  if (!status.has_successful_import) {
    next = {
      icon: status.has_data_source ? <FileSpreadsheet className="size-5" /> : <Plug className="size-5" />,
      title: status.has_data_source ? 'Finish importing your data' : 'Add your sales data',
      text: 'Upload a CSV or Excel file, or paste the link of a Google Sheet shared with “Anyone with the link”. No Google sign-in needed.',
      cta: 'Add sales data',
    }
  } else {
    next = {
      icon: <Table2 className="size-5" />,
      title: 'Your sales data is connected',
      text: 'Review the detected structure any time, or re-import after updating your sheet.',
      cta: 'View data preview',
    }
  }

  return (
    <div>
      <PageHeader
        eyebrow="Onboarding"
        title="Connect Your Sales Data"
        description="Bring in the sales sheet you already keep — as a file or a shared Google Sheet link. Every step below reflects what Bizlytics has actually done so far."
      />

      <div className="grid gap-6 lg:grid-cols-[320px_minmax(0,1fr)]">
        <Card>
          <CardBody>
            <OnboardingStepper steps={steps} />
          </CardBody>
        </Card>

        <div className="space-y-6">
          <Card>
            <CardHeader icon={next.icon} title={next.title} description={next.text} />
            <CardBody className="flex flex-wrap items-center gap-3">
              <ButtonLink to={nextPath} icon={status.has_successful_import ? undefined : <ArrowRight className="size-4" />}>
                {next.cta}
              </ButtonLink>
              {status.has_successful_import && (
                <ButtonLink to="/dashboard" variant="secondary">
                  Go to dashboard
                </ButtonLink>
              )}
            </CardBody>
          </Card>

          {lastImport?.status === 'FAILED' && (
            <Alert tone="error" title="The last import didn't finish">
              {lastImport.error_message}
            </Alert>
          )}

          {latestId !== null && (
            <Card>
              <CardHeader
                icon={<CircleCheck className="size-5" />}
                title="Current data source"
                description="Where Bizlytics reads your sales from."
              />
              <CardBody>
                {latest.loading && <Spinner label="Loading data source…" />}
                {latest.error && <Alert tone="error">{latest.error.message}</Alert>}
                {latest.data && <ConnectionSummary source={latest.data} />}
              </CardBody>
            </Card>
          )}
        </div>
      </div>
    </div>
  )
}
