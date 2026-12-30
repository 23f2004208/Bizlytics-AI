import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError } from '../services/apiClient'
import { syncService } from '../services/bizlyticsApi'
import type { SyncState } from '../types/api'

export interface SyncControl {
  state: SyncState | null
  /** Loading the state, or starting a sync, failed (e.g. one is already running). */
  error: ApiError | null
  loading: boolean
  /** A sync is being started or is running on the server right now. */
  syncing: boolean
  syncNow: () => void
  reload: () => void
}

function toApiError(error: unknown): ApiError {
  return error instanceof ApiError ? error : new ApiError(0, 'UNKNOWN', 'Something went wrong. Please try again.')
}

/**
 * The synchronisation state of one data source, as the server reports it.
 *
 * Nothing here is simulated: "syncing" is shown only while the server says a sync
 * is running (the state is polled until it is not), and the counts shown afterwards
 * are those of the comparison the server actually made. `onFinished` is called once
 * each time a sync ends, so the page can reload what the sync may have changed.
 */
export function useSync(
  dataSourceId: number | null,
  { pollMs = 1500, onFinished }: { pollMs?: number; onFinished?: (state: SyncState) => void } = {},
): SyncControl {
  const [state, setState] = useState<SyncState | null>(null)
  // Two different failures: the state could not be read, or a sync could not be started. The second
  // must stay on screen while the state is re-read to show what the server is doing instead.
  const [loadError, setLoadError] = useState<ApiError | null>(null)
  const [startError, setStartError] = useState<ApiError | null>(null)
  const [loadedFor, setLoadedFor] = useState<number | null>(null)
  const [starting, setStarting] = useState(false)
  const [nonce, setNonce] = useState(0)
  const onFinishedRef = useRef(onFinished)
  // The run that was in progress when we last looked; when it is no longer SYNCING, it has just finished.
  const watching = useRef<number | null>(null)

  useEffect(() => {
    onFinishedRef.current = onFinished
  })

  const accept = useCallback((next: SyncState) => {
    setState(next)
    setLoadError(null)
    setLoadedFor(next.data_source_id)
    const latest = next.latest
    if (next.status === 'SYNCING' && latest) {
      watching.current = latest.id
    } else if (watching.current !== null) {
      watching.current = null
      onFinishedRef.current?.(next)
    }
  }, [])

  useEffect(() => {
    if (dataSourceId === null) return
    const controller = new AbortController()
    syncService
      .state(dataSourceId, controller.signal)
      .then((next) => {
        if (!controller.signal.aborted) accept(next)
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return
        setLoadError(toApiError(err))
        setLoadedFor(dataSourceId)
      })
    return () => controller.abort()
  }, [dataSourceId, nonce, accept])

  // Poll while the server reports a sync in progress.
  const current = state !== null && state.data_source_id === dataSourceId ? state : null
  useEffect(() => {
    if (dataSourceId === null || current === null || current.status !== 'SYNCING') return
    const controller = new AbortController()
    const timer = setTimeout(() => {
      syncService
        .state(dataSourceId, controller.signal)
        .then((next) => {
          if (!controller.signal.aborted) accept(next)
        })
        .catch((err: unknown) => {
          if (!controller.signal.aborted) setLoadError(toApiError(err))
        })
    }, pollMs)
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [dataSourceId, current, pollMs, accept])

  const syncNow = useCallback(() => {
    if (dataSourceId === null) return
    setStarting(true)
    setStartError(null)
    syncService
      .syncNow(dataSourceId)
      .then((next) => {
        // The run this request started: finished already (a quick sync) or still going.
        watching.current = next.latest?.id ?? null
        accept(next)
      })
      .catch((err: unknown) => {
        setStartError(toApiError(err))
        setNonce((n) => n + 1) // show the server's current state next to the error
      })
      .finally(() => setStarting(false))
  }, [dataSourceId, accept])

  const reload = useCallback(() => setNonce((n) => n + 1), [])

  return {
    state: current,
    error: startError ?? loadError,
    loading: dataSourceId !== null && loadedFor !== dataSourceId,
    syncing: starting || current?.status === 'SYNCING',
    syncNow,
    reload,
  }
}
