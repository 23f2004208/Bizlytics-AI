import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError } from '../services/apiClient'

export interface Resource<T> {
  data: T | null
  error: ApiError | null
  loading: boolean
  /** True while `data` is the previous key's result kept on screen (see `keepPrevious`). */
  stale: boolean
  reload: () => void
  setData: (data: T | null) => void
}

interface Settled<T> {
  key: string | number
  nonce: number
  data: T | null
  error: ApiError | null
}

/**
 * Load data from the API when `key` changes, cancelling stale requests.
 * `load` receives an AbortSignal; pass `key = null` to skip loading.
 *
 * `loading` and `data` are derived from the last settled request, so data for a
 * previous key is never shown while a different resource is loading — unless
 * `keepPrevious` is set, for views (like a chart switching granularity) that should
 * hold their last render, marked `stale`, instead of flashing a skeleton.
 */
export function useResource<T>(
  load: (signal: AbortSignal) => Promise<T>,
  key: string | number | null,
  { keepPrevious = false }: { keepPrevious?: boolean } = {},
): Resource<T> {
  const [nonce, setNonce] = useState(0)
  const [settled, setSettled] = useState<Settled<T> | null>(null)
  const loadRef = useRef(load)

  useEffect(() => {
    loadRef.current = load
  })

  useEffect(() => {
    if (key === null) return
    const controller = new AbortController()
    loadRef
      .current(controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) setSettled({ key, nonce, data, error: null })
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted) return
        const error =
          err instanceof ApiError ? err : new ApiError(0, 'UNKNOWN', 'Something went wrong. Please try again.')
        setSettled((previous) => ({
          key,
          nonce,
          data: previous?.key === key ? previous.data : null,
          error,
        }))
      })
    return () => controller.abort()
  }, [key, nonce])

  const reload = useCallback(() => setNonce((n) => n + 1), [])
  const setData = useCallback(
    (data: T | null) => {
      if (key !== null) setSettled({ key, nonce, data, error: null })
    },
    [key, nonce],
  )

  const current = key !== null && settled?.key === key ? settled : null
  const stale = keepPrevious && key !== null && current === null && Boolean(settled?.data)
  return {
    data: current?.data ?? (stale ? (settled?.data ?? null) : null),
    error: current?.nonce === nonce ? current.error : null,
    loading: key !== null && (current === null || current.nonce !== nonce),
    stale,
    reload,
    setData,
  }
}
