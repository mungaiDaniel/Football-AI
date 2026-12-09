import type { UpcomingPrediction } from '../api/types'
import FixtureCard from '../components/FixtureCard'
import QueryState from '../components/QueryState'
import RefreshPredictions from '../components/RefreshPredictions'
import { useSyncFixtures } from '../hooks/useFixtures'
import { useUpcomingPredictions } from '../hooks/usePredictions'
import { ukDateTime, ukLongDate } from '../lib/format'

const DAYS = 14
const UK = 'Europe/London'

const dayKey = new Intl.DateTimeFormat('en-CA', { timeZone: UK }) // YYYY-MM-DD

interface Group {
  key: string
  label: string
  items: UpcomingPrediction[]
}

/** Group fixtures by UK calendar day; list order (soonest first) is preserved. */
function groupByUkDate(items: UpcomingPrediction[]): Group[] {
  const groups = new Map<string, Group>()
  for (const item of items) {
    const f = item.fixture
    const when = f.kickoff_utc ? new Date(f.kickoff_utc) : new Date(`${f.date}T12:00:00Z`)
    const key = f.kickoff_utc ? dayKey.format(when) : f.date
    if (!groups.has(key)) groups.set(key, { key, label: ukLongDate(when.toISOString()), items: [] })
    groups.get(key)!.items.push(item)
  }
  return [...groups.values()]
}

export default function FixturesPage() {
  const fixtures = useUpcomingPredictions(DAYS)
  const sync = useSyncFixtures()
  const latest = fixtures.data?.find((x) => x.prediction)?.prediction

  return (
    <section className="space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <h2 className="text-3xl text-primary">Fixtures</h2>
        <button
          type="button"
          onClick={() => sync.mutate()}
          disabled={sync.isPending}
          className="rounded-full border border-primary/60 bg-white px-4 py-2 text-sm font-semibold text-primary shadow-card hover:bg-primary/5 disabled:opacity-60"
        >
          {sync.isPending ? 'Syncing…' : 'Sync fixtures'}
        </button>
      </div>

      <RefreshPredictions />

      {sync.isError && (
        <p role="alert" className="rounded-2xl bg-red-100 px-4 py-3 text-sm font-medium text-red-900">
          {sync.error.message}
        </p>
      )}
      {sync.isSuccess && (
        <p role="status" className="rounded-2xl bg-green-100 px-4 py-3 text-sm font-medium text-green-900">
          Synced {sync.data.season.replace('-', '/')}: {sync.data.inserted} new,{' '}
          {sync.data.scores_filled} scores filled, {sync.data.rescheduled} rescheduled.
        </p>
      )}

      <p className="text-sm text-muted">
        Next {DAYS} days · kick-off times are UK time · percentages are the model’s probabilities
        {latest && <> · last refreshed {ukDateTime(latest.predicted_at)}</>}
      </p>

      <QueryState isPending={fixtures.isPending} error={fixtures.error}>
        {fixtures.data?.length === 0 && (
          <p className="text-muted">No fixtures in the next {DAYS} days.</p>
        )}
        {fixtures.data && fixtures.data.length > 0 && fixtures.data.every((x) => !x.prediction) && (
          <p className="rounded-2xl bg-white px-4 py-3 text-sm text-muted shadow-card">
            No predictions stored yet. Press “Refresh predictions” to make them.
          </p>
        )}
        {fixtures.data &&
          groupByUkDate(fixtures.data).map((group) => (
            <div key={group.key}>
              <h3 className="mb-2 mt-6 text-sm uppercase tracking-wide text-primary">
                {group.label}
              </h3>
              <ul className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                {group.items.map((item) => (
                  <FixtureCard key={item.fixture.id} item={item} />
                ))}
              </ul>
            </div>
          ))}
      </QueryState>
    </section>
  )
}
