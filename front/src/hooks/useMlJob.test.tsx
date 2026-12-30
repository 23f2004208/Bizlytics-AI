import { act, renderHook, waitFor } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { ApiError } from '../services/apiClient'
import type { MlResult, MlStatus } from '../types/api'
import { useMlJob } from './useMlJob'

type Result = { value: number }

function envelope(status: MlStatus, value = 0): MlResult<Result> {
  return {
    dataset: { data_source_id: 1, spreadsheet_name: 'S', sheet_name: 'T', import_id: 1, processing_status: 'COMPLETED', processed_at: null },
    analysis: 'forecast',
    scope: 'overall',
    status,
    available: status !== 'UNAVAILABLE',
    message: null,
    currency: null,
    request: {},
    model: null,
    metrics: null,
    result: status === 'COMPLETED' ? { value } : null,
    requested_at: null,
    started_at: null,
    completed_at: null,
    duration_ms: null,
  }
}

const FAST = { pollMs: 5 }

describe('useMlJob', () => {
  it('serves a stored result without starting a run', async () => {
    const fetchStored = vi.fn(async () => envelope('COMPLETED', 7))
    const startRun = vi.fn(async () => envelope('COMPLETED', 99))
    const { result } = renderHook(() => useMlJob('k', fetchStored, startRun, FAST))

    expect(result.current.loading).toBe(true)
    await waitFor(() => expect(result.current.data?.result).toEqual({ value: 7 }))
    expect(result.current.running).toBe(false)
    expect(startRun).not.toHaveBeenCalled()
    expect(fetchStored).toHaveBeenCalledTimes(1) // a settled result is not polled
  })

  it('starts the first run once, then polls until it finishes', async () => {
    // The "server": nothing stored, then a job that stays RUNNING until the test finishes it.
    let stored: MlStatus = 'NOT_RUN'
    const fetchStored = vi.fn(async () => envelope(stored, 3))
    const startRun = vi.fn(async () => {
      stored = 'RUNNING'
      return envelope('PENDING')
    })
    const { result } = renderHook(() => useMlJob('k', fetchStored, startRun, FAST))

    await waitFor(() => expect(result.current.running).toBe(true))
    await waitFor(() => expect(result.current.data?.status).toBe('RUNNING'))
    const pollsWhileRunning = fetchStored.mock.calls.length
    await waitFor(() => expect(fetchStored.mock.calls.length).toBeGreaterThan(pollsWhileRunning)) // it keeps polling
    expect(result.current.data?.result).toBeNull()

    stored = 'COMPLETED'
    await waitFor(() => expect(result.current.data?.status).toBe('COMPLETED'))
    expect(result.current.running).toBe(false)
    expect(result.current.data?.result).toEqual({ value: 3 })
    expect(startRun).toHaveBeenCalledTimes(1)

    const pollsWhenDone = fetchStored.mock.calls.length
    await new Promise((resolve) => setTimeout(resolve, 40))
    expect(fetchStored.mock.calls.length).toBe(pollsWhenDone) // and stops once the result is in
  })

  it('does not start a run when autoStart is off', async () => {
    const fetchStored = vi.fn(async () => envelope('NOT_RUN'))
    const startRun = vi.fn(async () => envelope('PENDING'))
    const { result } = renderHook(() => useMlJob('k', fetchStored, startRun, { ...FAST, autoStart: false }))
    await waitFor(() => expect(result.current.data?.status).toBe('NOT_RUN'))
    expect(startRun).not.toHaveBeenCalled()
  })

  it('never starts a run for an analysis the data cannot support', async () => {
    const fetchStored = vi.fn(async () => ({ ...envelope('UNAVAILABLE'), message: 'Customer ID was not detected.' }))
    const startRun = vi.fn(async () => envelope('PENDING'))
    const { result } = renderHook(() => useMlJob('k', fetchStored, startRun, FAST))
    await waitFor(() => expect(result.current.data?.message).toBe('Customer ID was not detected.'))
    expect(startRun).not.toHaveBeenCalled()
    expect(result.current.running).toBe(false)
  })

  it('re-runs on request and keeps polling the new run', async () => {
    let status: MlStatus = 'COMPLETED'
    const fetchStored = vi.fn(async () => envelope(status, status === 'COMPLETED' ? 1 : 0))
    const { result } = renderHook(() => useMlJob('k', fetchStored, async () => envelope('PENDING'), FAST))
    await waitFor(() => expect(result.current.data?.status).toBe('COMPLETED'))

    const forced = vi.fn(async () => {
      status = 'RUNNING'
      setTimeout(() => (status = 'COMPLETED'), 20)
      return envelope('PENDING')
    })
    const fetchesBefore = fetchStored.mock.calls.length
    act(() => result.current.run(forced))
    await waitFor(() => expect(result.current.running).toBe(true))
    // Wait for the run to end, not for "COMPLETED": the previous result is still on screen (and
    // still COMPLETED) until the new run answers, so that status alone says nothing about the new run.
    await waitFor(() => expect(result.current.running).toBe(false))
    expect(result.current.data?.status).toBe('COMPLETED')
    expect(forced).toHaveBeenCalledTimes(1)
    expect(fetchStored.mock.calls.length).toBeGreaterThan(fetchesBefore) // the new run was polled
  })

  it('reports an error from the first fetch', async () => {
    const fetchStored = vi.fn(async () => {
      throw new ApiError(404, 'NO_DATASET', 'No analysed sales data yet.')
    })
    const { result } = renderHook(() => useMlJob<Result>('k', fetchStored, async () => envelope('PENDING'), FAST))
    await waitFor(() => expect(result.current.error?.code).toBe('NO_DATASET'))
    expect(result.current.data).toBeNull()
    expect(result.current.loading).toBe(false)
  })

  it('keeps the last result and stops polling when a poll fails', async () => {
    let calls = 0
    const fetchStored = vi.fn(async () => {
      calls += 1
      if (calls === 1) return envelope('RUNNING')
      throw new ApiError(0, 'NETWORK_ERROR', 'Offline')
    })
    const { result } = renderHook(() => useMlJob('k', fetchStored, async () => envelope('PENDING'), FAST))
    await waitFor(() => expect(result.current.error?.code).toBe('NETWORK_ERROR'))
    expect(result.current.data?.status).toBe('RUNNING')
    await new Promise((resolve) => setTimeout(resolve, 40))
    expect(fetchStored).toHaveBeenCalledTimes(2)
  })

  it('does nothing without a key, and reloads when the key changes', async () => {
    const fetchStored = vi.fn(async () => envelope('COMPLETED', 5))
    const { result, rerender } = renderHook(({ id }: { id: string | null }) => useMlJob(id, fetchStored, async () => envelope('PENDING'), FAST), {
      initialProps: { id: null as string | null },
    })
    expect(result.current.loading).toBe(false)
    expect(fetchStored).not.toHaveBeenCalled()

    rerender({ id: 'a' })
    await waitFor(() => expect(result.current.data?.result).toEqual({ value: 5 }))
    rerender({ id: 'b' })
    expect(result.current.data).toBeNull() // never shows another dataset's result while loading
    await waitFor(() => expect(result.current.data?.result).toEqual({ value: 5 }))
    expect(fetchStored).toHaveBeenCalledTimes(2)
  })
})
