import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError } from '../services/apiClient'
import type { MlResult, MlStatus } from '../types/api'

const IN_PROGRESS: ReadonlySet<MlStatus> = new Set<MlStatus>(['PENDING', 'RUNNING'])

/** Anything the server prepares in the background and reports with a status. */
interface WithStatus {
  status: MlStatus
}

export interface Job<T> {
  data: T | null
  error: ApiError | null
  /** The stored result is being fetched for the first time. */
  loading: boolean
  /** A run is being submitted, is queued, or is working in the background. */
  running: boolean
  /** Start a (re-)run with the given request, e.g. new options or `force`. */
  run: (start: () => Promise<T>) => void
}

export type MlJob<Result, Metrics> = Job<MlResult<Result, Metrics>>

interface Settled<T> {
  key: string
  data: T | null
  error: ApiError | null
}

function toApiError(error: unknown): ApiError {
  return error instanceof ApiError ? error : new ApiError(0, 'UNKNOWN', 'Something went wrong. Please try again.')
}

/**
 * A background job, as seen from the page:
 *
 * 1. fetch the stored result (this never computes anything);
 * 2. if nothing has been run for this dataset yet, start it once (`autoStart`);
 * 3. while it is queued or running, poll the stored result until it settles.
 *
 * So the work is done the first time its page is opened for a dataset and never on
 * later page loads — those are answered from storage until the data changes or the
 * user asks for a re-run. Pass `key = null` to do nothing (e.g. a hidden tab).
 */
export function useJob<T extends WithStatus>(
  key: string | null,
  fetchStored: (signal: AbortSignal) => Promise<T>,
  startRun: () => Promise<T>,
  { autoStart = true, pollMs = 1500 }: { autoStart?: boolean; pollMs?: number } = {},
): Job<T> {
  const [settled, setSettled] = useState<Settled<T> | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const fetchRef = useRef(fetchStored)
  const startRef = useRef(startRun)
  const autoStartedFor = useRef<string | null>(null)

  useEffect(() => {
    fetchRef.current = fetchStored
    startRef.current = startRun
  })

  // 1 + 2: load the stored result; start the first run if there is none.
  useEffect(() => {
    if (key === null) return
    const controller = new AbortController()
    fetchRef
      .current(controller.signal)
      .then(async (stored) => {
        if (controller.signal.aborted) return
        let data = stored
        if (data.status === 'NOT_RUN' && autoStart && autoStartedFor.current !== key) {
          autoStartedFor.current = key
          data = await startRef.current()
          if (controller.signal.aborted) return
        }
        setSettled({ key, data, error: null })
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) setSettled({ key, data: null, error: toApiError(error) })
      })
    return () => controller.abort()
  }, [key, autoStart])

  // 3: poll while the job is in progress. Each poll result is a new object, which
  // re-runs this effect and schedules the next poll until the status settles.
  const current = key !== null && settled?.key === key ? settled : null
  const polled = current?.data ?? null
  useEffect(() => {
    if (key === null || polled === null || !IN_PROGRESS.has(polled.status)) return
    const controller = new AbortController()
    const timer = setTimeout(() => {
      fetchRef
        .current(controller.signal)
        .then((data) => {
          if (!controller.signal.aborted) setSettled({ key, data, error: null })
        })
        .catch((error: unknown) => {
          // Keep what we have and stop polling; the error is shown with a way to retry.
          if (!controller.signal.aborted) setSettled((previous) => ({ key, data: previous?.data ?? null, error: toApiError(error) }))
        })
    }, pollMs)
    return () => {
      clearTimeout(timer)
      controller.abort()
    }
  }, [key, polled, pollMs])

  const run = useCallback(
    (start: () => Promise<T>) => {
      if (key === null) return
      setSubmitting(true)
      start()
        .then((data) => setSettled({ key, data, error: null }))
        .catch((error: unknown) =>
          setSettled((previous) => ({ key, data: previous?.key === key ? previous.data : null, error: toApiError(error) })),
        )
        .finally(() => setSubmitting(false))
    },
    [key],
  )

  return {
    data: current?.data ?? null,
    error: current?.error ?? null,
    loading: key !== null && current === null,
    running: submitting || (current?.data ? IN_PROGRESS.has(current.data.status) : false),
    run,
  }
}

/** A background ML analysis: `useJob` for the ML result envelope. */
export function useMlJob<Result, Metrics = Record<string, number | string | null>>(
  key: string | null,
  fetchStored: (signal: AbortSignal) => Promise<MlResult<Result, Metrics>>,
  startRun: () => Promise<MlResult<Result, Metrics>>,
  options: { autoStart?: boolean; pollMs?: number } = {},
): MlJob<Result, Metrics> {
  return useJob<MlResult<Result, Metrics>>(key, fetchStored, startRun, options)
}
