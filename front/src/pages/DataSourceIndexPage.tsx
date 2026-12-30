import { Navigate } from 'react-router'
import { Alert, PageLoader } from '../components/ui/Feedback'
import { useResource } from '../hooks/useResource'
import { dataSourceService } from '../services/bizlyticsApi'
import { WorkspacePage } from './WorkspacePage'

/**
 * Where "Data Source" in the navigation leads: straight to the data source when
 * the business has one, to onboarding when it has none, and to the list when it
 * has several.
 */
export function DataSourceIndexPage() {
  const sources = useResource((signal) => dataSourceService.list(signal), 'sources')
  if (sources.loading && !sources.data) return <PageLoader label="Loading your data source…" />
  if (sources.error || !sources.data) return <Alert tone="error">{sources.error?.message ?? 'Your data sources could not be loaded.'}</Alert>
  if (sources.data.length === 0) return <Navigate to="/onboarding" replace />
  if (sources.data.length === 1) return <Navigate to={`/data/${sources.data[0].id}`} replace />
  return <WorkspacePage />
}
