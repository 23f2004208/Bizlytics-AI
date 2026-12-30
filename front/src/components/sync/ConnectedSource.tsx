import { FileUp, LoaderCircle, PlugZap, RefreshCw, Unplug } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import type { SyncControl } from '../../hooks/useSync'
import { errorMessage } from '../../services/apiClient'
import { dataSourceService, syncService } from '../../services/bizlyticsApi'
import type { DataSource, SyncRun } from '../../types/api'
import { formatDateTime, formatNumber, formatRelative } from '../../utils/format'
import { formatDuration } from '../../utils/ml'
import {
  describeAnalytics,
  describeAutoSync,
  describeChanges,
  describeSetAside,
  sourceStatus,
} from '../../utils/sync'
import { Button } from '../ui/Button'
import { Card, CardBody, CardHeader } from '../ui/Card'
import { Alert, Badge } from '../ui/Feedback'
import { DataTable } from '../ui/Layout'

function Fact({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="min-w-0">
      <dt className="text-xs font-medium tracking-label text-muted uppercase">{label}</dt>
      <dd className="mt-1 truncate text-sm font-semibold">{children}</dd>
    </div>
  )
}

/** The outcome of the most recent sync, exactly as the server recorded it. */
function LastRun({ run, onRetry, retrying }: { run: SyncRun; onRetry: () => void; retrying: boolean }) {
  if (run.status === 'SYNCING') return null
  if (run.status === 'FAILED') {
    return (
      <Alert
        tone="error"
        title="Sync Failed"
        action={
          <Button size="sm" variant="secondary" onClick={onRetry} loading={retrying}>
            Try again
          </Button>
        }
      >
        <p>We couldn’t update your sales data. The data you already have is unchanged.</p>
        <p className="mt-2">
          <span className="font-medium">Reason: </span>
          {run.error_message}
        </p>
      </Alert>
    )
  }
  const setAside = describeSetAside(run)
  const analytics = describeAnalytics(run)
  return (
    <Alert tone={run.changed ? 'success' : 'info'} title={run.changed ? 'Sync complete' : 'Already up to date'}>
      <p>
        {describeChanges(run)}
        {setAside && ` ${setAside}`}
      </p>
      {analytics && <p className="mt-1">{analytics}</p>}
      <p className="mt-1 text-xs opacity-80">
        {run.trigger === 'SCHEDULED' ? 'Automatic sync' : 'Manual sync'} · {formatDateTime(run.completed_at)}
        {run.duration_ms !== null && ` · took ${formatDuration(run.duration_ms)}`}
      </p>
    </Alert>
  )
}

interface ConnectedSourceProps {
  source: DataSource
  sync: SyncControl
  /** Data-quality health score (0–100), once this import has been analysed. */
  healthScore: number | null
  /** Called after Reconnect / Disconnect changed the source. */
  onChanged: () => void
}

/**
 * "Connected Source": what is connected, its real sync state, and the three things
 * a user can do about it — Sync Now, Reconnect, Disconnect.
 */
export function ConnectedSource({ source, sync, healthScore, onChanged }: ConnectedSourceProps) {
  const [busy, setBusy] = useState<'reconnect' | 'disconnect' | 'upload' | null>(null)
  const [newFile, setNewFile] = useState<File | null>(null)
  const isUpload = source.provider === 'FILE_UPLOAD'
  const [confirmDisconnect, setConfirmDisconnect] = useState(false)
  const [notice, setNotice] = useState<{ tone: 'success' | 'error'; text: string } | null>(null)

  const state = sync.state
  const status = sourceStatus(
    state?.connection_status ?? source.connection_status,
    state?.status ?? source.sync_status,
    sync.syncing,
  )
  const disconnected = (state?.connection_status ?? source.connection_status) === 'DISCONNECTED'
  const lastSync = state?.last_sync_at ?? source.last_sync_at
  const latest = state?.latest ?? null

  async function reconnect() {
    setBusy('reconnect')
    setNotice(null)
    try {
      await syncService.reconnect(source.id)
      setNotice({ tone: 'success', text: 'Connection checked: Bizlytics can read this sheet. Use Sync Now to fetch the latest data.' })
      onChanged()
      sync.reload()
    } catch (error) {
      setNotice({ tone: 'error', text: errorMessage(error) })
    } finally {
      setBusy(null)
    }
  }

  async function uploadNewVersion() {
    if (!newFile) return
    setBusy('upload')
    setNotice(null)
    try {
      await dataSourceService.uploadNewVersion(source.id, newFile)
      setNotice({ tone: 'success', text: `“${newFile.name}” was compared with your stored data and applied. See the result below.` })
      setNewFile(null)
      onChanged()
      sync.reload()
    } catch (error) {
      setNotice({ tone: 'error', text: errorMessage(error) })
    } finally {
      setBusy(null)
    }
  }

  async function disconnect() {
    setBusy('disconnect')
    setNotice(null)
    try {
      await syncService.disconnect(source.id)
      setConfirmDisconnect(false)
      setNotice({ tone: 'success', text: 'Disconnected. This sheet is no longer synchronised; your imported data and analytics are still here.' })
      onChanged()
      sync.reload()
    } catch (error) {
      setNotice({ tone: 'error', text: errorMessage(error) })
    } finally {
      setBusy(null)
    }
  }

  return (
    <Card>
      <CardHeader
        title="Connected Source"
        description={
          isUpload
            ? 'An uploaded file. To update the data, upload a new version: only the rows that changed are processed again.'
            : state
              ? describeAutoSync(state.auto_sync.enabled && !disconnected, state.auto_sync.interval_minutes)
              : undefined
        }
        action={<Badge tone={status.tone}>{status.label}</Badge>}
      />
      <CardBody className="space-y-5">
        <dl className="grid grid-cols-2 gap-x-6 gap-y-5 sm:grid-cols-3 lg:grid-cols-7">
          <Fact label={isUpload ? 'Name' : 'Spreadsheet'}>{source.spreadsheet_name}</Fact>
          <Fact label={isUpload ? 'File' : 'Sheet'}>{source.sheet_name}</Fact>
          <Fact label="Status">{status.label}</Fact>
          <Fact label="Rows">{formatNumber(source.row_count)}</Fact>
          <Fact label="Columns">{formatNumber(source.column_count)}</Fact>
          <Fact label={isUpload ? 'Last Updated' : 'Last Sync'}>
            <span title={formatDateTime(lastSync)}>{formatRelative(lastSync)}</span>
          </Fact>
          <Fact label="Data Quality">{healthScore === null ? '—' : `${healthScore}%`}</Fact>
        </dl>

        {isUpload ? (
          <div className="flex flex-wrap items-center gap-3">
            <input
              type="file"
              accept=".csv,.xlsx,.xlsm,.txt,.tsv"
              aria-label="New version of the file"
              onChange={(event) => setNewFile(event.target.files?.[0] ?? null)}
              className="text-sm file:mr-3 file:rounded-lg file:border file:border-muted/25 file:bg-canvas/50 file:px-3 file:py-2 file:text-sm file:font-medium"
            />
            <Button onClick={uploadNewVersion} loading={busy === 'upload'} disabled={!newFile || busy !== null} icon={<FileUp className="size-4" />}>
              {busy === 'upload' ? 'Updating…' : 'Upload new version'}
            </Button>
          </div>
        ) : (
          <div className="flex flex-wrap items-center gap-2">
            <Button onClick={sync.syncNow} loading={sync.syncing} disabled={disconnected || busy !== null} icon={<RefreshCw className="size-4" />}>
              {sync.syncing ? 'Syncing…' : 'Sync Now'}
            </Button>
            <Button variant="secondary" onClick={reconnect} loading={busy === 'reconnect'} disabled={sync.syncing || busy !== null} icon={<PlugZap className="size-4" />}>
              Reconnect
            </Button>
            {confirmDisconnect ? (
              <>
                <Button variant="danger" onClick={disconnect} loading={busy === 'disconnect'}>
                  Yes, disconnect
                </Button>
                <Button variant="ghost" onClick={() => setConfirmDisconnect(false)} disabled={busy !== null}>
                  Cancel
                </Button>
              </>
            ) : (
              <Button variant="ghost" onClick={() => setConfirmDisconnect(true)} disabled={disconnected || sync.syncing || busy !== null} icon={<Unplug className="size-4" />}>
                Disconnect
              </Button>
            )}
          </div>
        )}
        {confirmDisconnect && (
          <p className="text-sm text-muted">
            Disconnecting stops Bizlytics from reading this sheet. Nothing is deleted: your imported data, dashboard and
            analytics stay, and you can reconnect at any time.
          </p>
        )}
        {disconnected && !confirmDisconnect && (
          <p className="text-sm text-muted">
            This sheet is disconnected, so it is not being synchronised. Choose Reconnect to resume.
          </p>
        )}

        {notice && (
          <Alert tone={notice.tone} onDismiss={() => setNotice(null)}>
            {notice.text}
          </Alert>
        )}
        {sync.error && <Alert tone="error">{sync.error.message}</Alert>}

        {sync.syncing && (
          <div className="flex items-center gap-3 text-sm" role="status" aria-live="polite">
            <LoaderCircle className="size-5 shrink-0 animate-spin text-accent" aria-hidden />
            <p>Reading the sheet and comparing it with your stored data…</p>
          </div>
        )}
        {!sync.syncing && latest && <LastRun run={latest} onRetry={sync.syncNow} retrying={sync.syncing} />}

        {state && state.history.length > 1 && (
          <details className="text-sm">
            <summary className="cursor-pointer font-medium text-muted select-none hover:text-ink">
              Sync history ({state.history.length})
            </summary>
            <div className="mt-3 overflow-hidden rounded-xl border border-muted/15">
              <DataTable<SyncRun>
                caption="Recent syncs"
                rows={state.history}
                rowKey={(run) => run.id}
                columns={[
                  { key: 'when', header: 'When', render: (run) => formatDateTime(run.started_at) },
                  { key: 'trigger', header: 'Started by', render: (run) => (run.trigger === 'SCHEDULED' ? 'Schedule' : 'You') },
                  {
                    key: 'result',
                    header: 'Result',
                    render: (run) =>
                      run.status === 'FAILED' ? (
                        <Badge tone="error">Failed</Badge>
                      ) : run.status === 'SYNCING' ? (
                        <Badge tone="info">Syncing</Badge>
                      ) : (
                        <Badge tone="success">Success</Badge>
                      ),
                  },
                  {
                    key: 'what',
                    header: 'What happened',
                    className: 'text-muted',
                    render: (run) => (run.status === 'FAILED' ? run.error_message : run.status === 'SYNCING' ? '—' : describeChanges(run)),
                  },
                  {
                    key: 'duration',
                    header: 'Took',
                    align: 'right',
                    render: (run) => (run.duration_ms === null ? '—' : formatDuration(run.duration_ms)),
                  },
                ]}
              />
            </div>
          </details>
        )}
      </CardBody>
    </Card>
  )
}
