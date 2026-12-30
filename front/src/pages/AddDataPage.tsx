import { ArrowRight, FileUp, Link2, ShieldCheck } from 'lucide-react'
import { useState, type FormEvent } from 'react'
import { useNavigate } from 'react-router'
import { PageHeader } from '../components/ui/Brand'
import { Button } from '../components/ui/Button'
import { Card, CardBody, CardHeader } from '../components/ui/Card'
import { Alert } from '../components/ui/Feedback'
import { SelectField, TextField } from '../components/ui/Field'
import { useAuth } from '../hooks/useAuth'
import { errorMessage } from '../services/apiClient'
import { dataSourceService } from '../services/bizlyticsApi'
import type { DateOrder } from '../types/api'

const DATE_ORDERS: { value: DateOrder; label: string }[] = [
  { value: 'day_first', label: 'Day first — 25/01/2026 (India, UK)' },
  { value: 'month_first', label: 'Month first — 01/25/2026 (US)' },
  { value: 'auto', label: 'Not sure — work it out from the data' },
]

const ACCEPTED_FILES = '.csv,.xlsx,.xlsm,.txt,.tsv'
const MAX_FILE_MB = 10

/**
 * "Add your sales data": the two ways that need no Google account (a file, or a sheet
 * shared by link).
 */
export function AddDataPage() {
  const navigate = useNavigate()
  const { refresh } = useAuth()
  const [dateOrder, setDateOrder] = useState<DateOrder>('day_first')
  const [file, setFile] = useState<File | null>(null)
  const [link, setLink] = useState('')
  const [name, setName] = useState('')
  const [busy, setBusy] = useState<'upload' | 'link' | null>(null)
  const [error, setError] = useState<{ where: 'upload' | 'link'; text: string } | null>(null)

  async function finish(id: number) {
    await refresh()
    navigate(`/data/${id}?imported=1`)
  }

  async function upload(event: FormEvent) {
    event.preventDefault()
    if (!file) {
      setError({ where: 'upload', text: 'Choose a CSV or Excel file first.' })
      return
    }
    if (file.size > MAX_FILE_MB * 1024 * 1024) {
      setError({ where: 'upload', text: `The file is larger than ${MAX_FILE_MB} MB.` })
      return
    }
    setBusy('upload')
    setError(null)
    try {
      const preview = await dataSourceService.upload(file, { name, dateOrder })
      await finish(preview.data_source.id)
    } catch (caught) {
      setError({ where: 'upload', text: errorMessage(caught) })
    } finally {
      setBusy(null)
    }
  }

  async function connectLink(event: FormEvent) {
    event.preventDefault()
    if (!link.includes('docs.google.com/spreadsheets/')) {
      setError({ where: 'link', text: 'Paste the link of a Google Sheet (it starts with https://docs.google.com/spreadsheets/).' })
      return
    }
    setBusy('link')
    setError(null)
    try {
      const preview = await dataSourceService.connectLink(link, { name, dateOrder })
      await finish(preview.data_source.id)
    } catch (caught) {
      setError({ where: 'link', text: errorMessage(caught) })
    } finally {
      setBusy(null)
    }
  }

  return (
    <div className="space-y-6">
      <PageHeader
        eyebrow="Onboarding"
        title="Add your sales data"
        description="Bizlytics needs one table of sales: a row per sale with at least a date and an amount. Product, category, quantity, customer and transaction columns unlock more analysis."
      />

      <div className="grid gap-6 lg:grid-cols-2">
        <TextField
          label="Name for this data"
          optional
          placeholder="e.g. Shop sales 2026"
          value={name}
          maxLength={255}
          onChange={(event) => setName(event.target.value)}
        />
        <SelectField
          label="How are dates written in your sheet?"
          hint="Only matters for dates like 03/04/2026; Bizlytics checks the data either way."
          value={dateOrder}
          options={DATE_ORDERS}
          onChange={(event) => setDateOrder(event.target.value as DateOrder)}
        />
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader
            icon={<FileUp className="size-5" />}
            title="Upload a file"
            description="A CSV or Excel (.xlsx) file, up to 10 MB. To update it later, upload a new version."
          />
          <CardBody>
            <form className="space-y-4" onSubmit={upload}>
              <label className="block">
                <span className="mb-1.5 block text-sm font-medium">Sales file</span>
                <input
                  type="file"
                  accept={ACCEPTED_FILES}
                  aria-label="Sales file"
                  onChange={(event) => setFile(event.target.files?.[0] ?? null)}
                  className="block w-full text-sm file:mr-3 file:rounded-lg file:border-0 file:bg-accent-strong file:px-3 file:py-2 file:text-sm file:font-medium file:text-on-accent hover:file:bg-accent-strong-hover"
                />
              </label>
              {error?.where === 'upload' && <Alert tone="error">{error.text}</Alert>}
              <Button type="submit" loading={busy === 'upload'} disabled={busy !== null} icon={<ArrowRight className="size-4" />}>
                {busy === 'upload' ? 'Importing…' : 'Upload and analyse'}
              </Button>
            </form>
          </CardBody>
        </Card>

        <Card>
          <CardHeader
            icon={<Link2 className="size-5" />}
            title="Paste a Google Sheet link"
            description="No Google sign-in. Bizlytics re-reads the sheet on a schedule, so new rows show up by themselves."
          />
          <CardBody>
            <ol className="mb-4 list-decimal space-y-1 pl-5 text-sm text-muted">
              <li>Open your sheet and click <strong>Share</strong>.</li>
              <li>Under General access choose <strong>Anyone with the link</strong> → <strong>Viewer</strong>.</li>
              <li>Click <strong>Copy link</strong> and paste it below.</li>
            </ol>
            <form className="space-y-4" onSubmit={connectLink}>
              <TextField
                label="Google Sheet link"
                type="url"
                placeholder="https://docs.google.com/spreadsheets/d/…/edit#gid=0"
                value={link}
                onChange={(event) => setLink(event.target.value)}
                hint="Open the tab with your sales rows before copying, so the link points at it."
              />
              {error?.where === 'link' && <Alert tone="error">{error.text}</Alert>}
              <Button type="submit" loading={busy === 'link'} disabled={busy !== null} icon={<ArrowRight className="size-4" />}>
                {busy === 'link' ? 'Reading the sheet…' : 'Connect and analyse'}
              </Button>
            </form>
            <p className="mt-4 flex gap-2 text-xs text-muted">
              <ShieldCheck className="size-4 shrink-0" aria-hidden />
              Anyone who has the link can view the sheet. If that is not acceptable, upload a file instead.
            </p>
          </CardBody>
        </Card>
      </div>
    </div>
  )
}
