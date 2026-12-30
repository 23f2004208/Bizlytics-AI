import type { DataSource, OnboardingStatus } from '../types/api'

export type StepState = 'complete' | 'current' | 'upcoming' | 'attention'

export interface OnboardingStep {
  key: 'account' | 'source' | 'import' | 'preview'
  title: string
  description: string
  state: StepState
}

const STEP_DEFS: Omit<OnboardingStep, 'state'>[] = [
  { key: 'account', title: 'Create account', description: 'Your Bizlytics workspace' },
  { key: 'source', title: 'Add your sales data', description: 'Upload a file or paste a Google Sheet link' },
  { key: 'import', title: 'Import', description: 'Read, clean and check the rows' },
  { key: 'preview', title: 'Data preview', description: 'Review the detected structure' },
]

/**
 * Derive each step's state purely from what the backend reports — no simulated
 * progress. `latestSource` is the most recent data source (if any).
 */
export function deriveOnboardingSteps(
  status: OnboardingStatus,
  latestSource: DataSource | null,
): OnboardingStep[] {
  const sourceSaved = status.has_data_source
  const imported = status.has_successful_import
  const lastImportFailed = latestSource?.latest_import?.status === 'FAILED'

  const done: Record<OnboardingStep['key'], boolean> = {
    account: true,
    source: sourceSaved,
    import: imported,
    preview: imported,
  }

  let currentAssigned = false
  return STEP_DEFS.map((step) => {
    let state: StepState
    if (done[step.key]) {
      state = 'complete'
    } else if (!currentAssigned) {
      state = step.key === 'import' && lastImportFailed ? 'attention' : 'current'
      currentAssigned = true
    } else {
      state = 'upcoming'
    }
    return { ...step, state }
  })
}

/** Where "continue" goes. No Google account is needed: a file or a shared sheet link works. */
export function nextOnboardingPath(status: OnboardingStatus): string {
  if (!status.has_successful_import) return '/onboarding/source'
  return status.latest_data_source_id ? `/data/${status.latest_data_source_id}` : '/workspace'
}
