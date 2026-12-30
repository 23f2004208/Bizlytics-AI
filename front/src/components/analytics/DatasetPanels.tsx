import { CircleCheck, CircleDashed, CircleX, Info, Lock, TriangleAlert } from 'lucide-react'
import { useState, type FormEvent } from 'react'
import { ApiError, errorMessage } from '../../services/apiClient'
import { datasetService } from '../../services/bizlyticsApi'
import type { Capability, DetectedField, MappingState, QualityReport } from '../../types/api'
import { cn, formatNumber, formatPercent } from '../../utils/format'
import { Button } from '../ui/Button'
import { Card, CardBody, CardHeader } from '../ui/Card'
import { Alert, Badge } from '../ui/Feedback'

// --- Dataset capabilities ------------------------------------------------------------

export function CapabilitiesPanel({ capabilities }: { capabilities: Capability[] }) {
  const available = capabilities.filter((c) => c.available)
  const unavailable = capabilities.filter((c) => !c.available)
  return (
    <Card>
      <CardHeader
        title="Dataset Capabilities"
        description="What this sheet can support, worked out from the columns Bizlytics detected and how much history it has."
      />
      <CardBody className="grid gap-6 md:grid-cols-2">
        <section aria-labelledby="capabilities-available">
          <h3 id="capabilities-available" className="text-xs font-medium tracking-label text-muted uppercase">
            Available ({available.length})
          </h3>
          <ul className="mt-3 space-y-2.5">
            {available.map((capability) => (
              <li key={capability.key} className="flex items-start gap-2.5 text-sm">
                <CircleCheck className="mt-0.5 size-4 shrink-0 text-accent" aria-hidden />
                <span>
                  <span className="font-medium">{capability.label}</span>
                  <span className="block text-xs text-muted">{capability.description}</span>
                </span>
              </li>
            ))}
            {available.length === 0 && <li className="text-sm text-muted">Nothing yet — see the reasons alongside.</li>}
          </ul>
        </section>
        <section aria-labelledby="capabilities-unavailable">
          <h3 id="capabilities-unavailable" className="text-xs font-medium tracking-label text-muted uppercase">
            Unavailable ({unavailable.length})
          </h3>
          <ul className="mt-3 space-y-2.5">
            {unavailable.map((capability) => (
              <li key={capability.key} className="flex items-start gap-2.5 text-sm">
                <Lock className="mt-0.5 size-4 shrink-0 text-muted" aria-hidden />
                <span>
                  <span className="font-medium text-ink">{capability.label}</span>
                  <span className="block text-xs text-muted">{capability.reason}</span>
                </span>
              </li>
            ))}
            {unavailable.length === 0 && <li className="text-sm text-muted">Everything is available.</li>}
          </ul>
        </section>
      </CardBody>
    </Card>
  )
}

// --- Detected attributes -------------------------------------------------------------

const METHOD_LABEL: Record<string, string> = { auto: 'Auto', manual: 'Manual', derived: 'Calculated' }

export function DetectedAttributes({ fields, onEdit }: { fields: DetectedField[]; onEdit?: () => void }) {
  return (
    <Card>
      <CardHeader
        title="Detected Attributes"
        description="Which sheet column feeds each sales field."
        action={
          onEdit && (
            <Button variant="secondary" size="sm" onClick={onEdit}>
              Adjust mapping
            </Button>
          )
        }
      />
      <ul className="grid divide-y divide-muted/15 sm:grid-cols-2 sm:divide-y-0">
        {fields.map((field) => (
          <li key={field.field} className="flex items-center gap-3 px-6 py-3 sm:border-b sm:border-muted/15">
            {field.detected ? (
              <CircleCheck className="size-4 shrink-0 text-accent" aria-hidden />
            ) : (
              <CircleDashed className="size-4 shrink-0 text-muted" aria-hidden />
            )}
            <span className="min-w-0 flex-1">
              <span className={cn('text-sm font-medium', !field.detected && 'text-muted')}>
                {field.label}
                <span className="sr-only">{field.detected ? ' — detected' : ' — not detected'}</span>
              </span>
              <span className="block truncate text-xs text-muted">
                {field.method === 'derived'
                  ? 'Quantity × Unit Price'
                  : field.detected
                    ? `Column “${field.column}”`
                    : 'Not found in this sheet'}
              </span>
            </span>
            {field.detected && <Badge tone={field.method === 'manual' ? 'info' : 'neutral'}>{METHOD_LABEL[field.method]}</Badge>}
          </li>
        ))}
      </ul>
    </Card>
  )
}

// --- Data quality ------------------------------------------------------------------------

// Status tones from the palette's ordinal scale; always paired with an icon and a label.
const STATUS = {
  Healthy: { color: 'var(--success)', icon: CircleCheck },
  Fair: { color: 'var(--warning)', icon: TriangleAlert },
  Poor: { color: 'var(--danger)', icon: CircleX },
} as const

export function QualitySummary({ report, compact = false }: { report: QualityReport; compact?: boolean }) {
  const status = STATUS[report.health_label]
  const StatusIcon = status.icon
  const facts: [string, string][] = [
    ['Rows received', formatNumber(report.rows_received)],
    ['Valid records', formatNumber(report.rows_accepted)],
    ['Duplicates', formatNumber(report.duplicate_rows)],
    ['Invalid records', formatNumber(report.invalid_records)],
    ['Missing values', `${report.missing_value_pct}%`],
  ]
  const issues = report.issues.filter((issue) => issue.severity !== 'info' || !compact)

  return (
    <Card>
      <CardHeader title="Data Quality" description="How much of the sheet could be used, and what was set aside." />
      <CardBody className="space-y-5">
        <div className="flex flex-wrap items-end gap-x-6 gap-y-3">
          <p className="font-mono text-4xl font-semibold tracking-kpi">
            {report.health_score}%<span className="ml-2 font-sans text-base font-medium tracking-normal text-muted">healthy</span>
          </p>
          <p className="flex items-center gap-1.5 pb-1 text-sm font-medium">
            <StatusIcon className="size-4" style={{ color: status.color }} aria-hidden />
            {report.health_label}
          </p>
        </div>
        <div
          className="h-2 overflow-hidden rounded-full bg-surface/60"
          role="meter"
          aria-label="Data health score"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={report.health_score}
        >
          <div className="h-full rounded-full" style={{ width: `${report.health_score}%`, background: 'var(--chart-series)' }} />
        </div>
        <dl className="grid grid-cols-2 gap-x-6 gap-y-3 sm:grid-cols-5">
          {facts.map(([label, value]) => (
            <div key={label}>
              <dt className="text-xs text-muted">{label}</dt>
              <dd className="mt-0.5 text-lg font-semibold">{value}</dd>
            </div>
          ))}
        </dl>
        {!compact && (
          <p className="text-xs text-muted">
            Score = 60% validity ({formatPercent(report.components.validity)}) + 25% completeness (
            {formatPercent(report.components.completeness)}) + 15% uniqueness ({formatPercent(report.components.uniqueness)}).
          </p>
        )}
        {issues.length > 0 && (
          <ul className="space-y-2 border-t border-muted/15 pt-4">
            {issues.map((issue) => (
              <li key={`${issue.code}-${issue.field}`} className="flex items-start gap-2.5 text-sm">
                {issue.severity === 'error' ? (
                  <CircleX className="mt-0.5 size-4 shrink-0 text-danger" aria-label="Error" />
                ) : issue.severity === 'warning' ? (
                  <TriangleAlert className="mt-0.5 size-4 shrink-0 text-warning" aria-label="Warning" />
                ) : (
                  <Info className="mt-0.5 size-4 shrink-0 text-muted" aria-label="Note" />
                )}
                <span>
                  {issue.message}
                  <span className="text-muted">
                    {' '}
                    ({formatNumber(issue.count)}
                    {issue.examples.length > 0 && `; e.g. row ${issue.examples.slice(0, 3).join(', ')}`})
                  </span>
                </span>
              </li>
            ))}
          </ul>
        )}
      </CardBody>
    </Card>
  )
}

// --- Mapping editor ----------------------------------------------------------------------

const AUTO = '__auto__'
const NONE = '__none__'

interface MappingEditorProps {
  dataSourceId: number
  mapping: MappingState
  onSaved: (mapping: MappingState) => void
  onCancel: () => void
}

export function MappingEditor({ dataSourceId, mapping, onSaved, onCancel }: MappingEditorProps) {
  const [choices, setChoices] = useState<Record<string, string>>(() =>
    Object.fromEntries(
      mapping.fields.map((field) => {
        if (!(field.field in mapping.overrides)) return [field.field, AUTO]
        const override = mapping.overrides[field.field]
        return [field.field, override === null ? NONE : override]
      }),
    ),
  )
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const overrides: Record<string, string | null> = {}
    for (const [field, choice] of Object.entries(choices)) {
      if (choice === NONE) overrides[field] = null
      else if (choice !== AUTO) overrides[field] = choice
    }
    setSaving(true)
    setError(null)
    try {
      onSaved(await datasetService.updateMapping(dataSourceId, overrides))
    } catch (err) {
      setError(err instanceof ApiError ? err.message : errorMessage(err))
      setSaving(false)
    }
  }

  return (
    <Card>
      <CardHeader
        title="Adjust column mapping"
        description="Choose the column for any field Bizlytics got wrong. Saving re-analyses the imported data — no new import needed."
      />
      <CardBody>
        <form onSubmit={save} className="space-y-5">
          {error && <Alert tone="error">{error}</Alert>}
          <div className="grid gap-4 sm:grid-cols-2">
            {mapping.fields.map((field) => (
              <label key={field.field} className="block text-sm">
                <span className="mb-1.5 flex items-center justify-between font-medium">
                  {field.label}
                  {(field.field === 'date' || field.field === 'sales_amount') && (
                    <span className="text-xs font-normal text-muted">Required</span>
                  )}
                </span>
                <select
                  value={choices[field.field]}
                  onChange={(event) => setChoices({ ...choices, [field.field]: event.target.value })}
                  className="glass block w-full rounded-lg border border-muted/25 px-3 py-2 text-sm"
                >
                  <option value={AUTO}>
                    Detect automatically{field.method === 'auto' || field.method === 'derived' ? ` (now: ${field.column ?? 'calculated'})` : ''}
                  </option>
                  {mapping.columns.map((column) => (
                    <option key={column} value={column}>
                      {column}
                    </option>
                  ))}
                  <option value={NONE}>Don’t use</option>
                </select>
              </label>
            ))}
          </div>
          <div className="flex gap-3">
            <Button type="submit" loading={saving}>
              {saving ? 'Re-analysing…' : 'Save & re-analyse'}
            </Button>
            <Button variant="ghost" onClick={onCancel} disabled={saving}>
              Cancel
            </Button>
          </div>
        </form>
      </CardBody>
    </Card>
  )
}
