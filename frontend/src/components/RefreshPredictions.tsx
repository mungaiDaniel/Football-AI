import { useEffect, useState } from 'react'
import { useRefreshPredictions } from '../hooks/usePredictions'

/** Stages shown while the server fits the models (the request is one call, so these are timed). */
const STAGES = [
  'Loading finished matches…',
  'Fitting the full-time model…',
  'Fitting the half-time models…',
  'Pricing every market for each fixture…',
  'Saving predictions…',
]

function useElapsed(active: boolean): number {
  const [seconds, setSeconds] = useState(0)
  useEffect(() => {
    if (!active) return
    const start = Date.now()
    const id = window.setInterval(() => setSeconds(Math.floor((Date.now() - start) / 1000)), 500)
    return () => {
      window.clearInterval(id)
      setSeconds(0)
    }
  }, [active])
  return seconds
}

/** "Refresh predictions": POST /api/predictions/refresh with a progress bar, result and errors. */
export default function RefreshPredictions() {
  const refresh = useRefreshPredictions()
  const seconds = useElapsed(refresh.isPending)
  const stage = STAGES[Math.min(Math.floor(seconds / 4), STAGES.length - 1)]

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-3">
        <button
          type="button"
          onClick={() => refresh.mutate()}
          disabled={refresh.isPending}
          className="rounded-full bg-primary px-5 py-2 text-sm font-semibold text-white shadow-card hover:bg-primary/90 disabled:opacity-60"
        >
          {refresh.isPending ? 'Refreshing…' : 'Refresh predictions'}
        </button>
        {refresh.isPending && (
          <span className="text-sm text-muted tabular-nums">{seconds}s elapsed</span>
        )}
      </div>

      {refresh.isPending && (
        <div role="status" aria-live="polite" className="space-y-1.5">
          <div className="h-2 w-full max-w-md overflow-hidden rounded-full bg-primary/15">
            <div className="h-full w-1/3 progress-slide rounded-full bg-primary" />
          </div>
          <p className="text-sm text-muted">{stage} This usually takes under a minute.</p>
        </div>
      )}

      {refresh.isError && (
        <p role="alert" className="rounded-2xl bg-red-100 px-4 py-3 text-sm font-medium text-red-900">
          Refresh failed: {refresh.error.message}
        </p>
      )}
      {refresh.isSuccess && (
        <p role="status" className="rounded-2xl bg-green-100 px-4 py-3 text-sm font-medium text-green-900">
          {refresh.data.message}
        </p>
      )}
    </div>
  )
}
