import type { Fixture } from '../api/types'
import FixtureCard from '../components/FixtureCard'
import QueryState from '../components/QueryState'
import { useSyncFixtures, useUpcomingFixtures } from '../hooks/useFixtures'

const DAYS = 14
const UK = 'Europe/London'

const dayKey = new Intl.DateTimeFormat('en-CA', { timeZone: UK }) // YYYY-MM-DD
const dayLabel = new Intl.DateTimeFormat('en-GB', {
  timeZone: UK,
  weekday: 'long',
  day: 'numeric',
  month: 'long',
})

/** Group fixtures by UK calendar day; list order (soonest first) is preserved. */
function groupByUkDate(fixtures: Fixture[]): { key: string; label: string; items: Fixture[] }[] {
  const groups = new Map<string, { key: string; label: string; items: Fixture[] }>()
  for (const f of fixtures) {
    const when = f.kickoff_utc ? new Date(f.kickoff_utc) : new Date(`${f.date}T12:00:00Z`)
    const key = f.kickoff_utc ? dayKey.format(when) : f.date
    if (!groups.has(key)) groups.set(key, { key, label: dayLabel.format(when), items: [] })
    groups.get(key)!.items.push(f)
  }
  return [...groups.values()]
}

export default function FixturesPage() {
  const fixtures = useUpcomingFixtures(DAYS)
  const sync = useSyncFixtures()

  return (
    <section className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-3xl text-primary">Fixtures</h2>
        <button
          type="button"
          onClick={() => sync.mutate()}
          disabled={sync.isPending}
          className="rounded-full bg-primary px-5 py-2 text-sm font-semibold text-white shadow-card hover:bg-primary/90 disabled:opacity-60"
        >
          {sync.isPending ? 'Syncing…' : 'Refresh fixtures'}
        </button>
      </div>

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
        Next {DAYS} days · kick-off times are UK time · predictions are not built yet
      </p>

      <QueryState isPending={fixtures.isPending} error={fixtures.error}>
        {fixtures.data?.length === 0 && (
          <p className="text-muted">No fixtures in the next {DAYS} days.</p>
        )}
        {fixtures.data &&
          groupByUkDate(fixtures.data).map((group) => (
            <div key={group.key}>
              <h3 className="mb-2 mt-6 text-sm uppercase tracking-wide text-primary">
                {group.label}
              </h3>
              <ul className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                {group.items.map((f) => (
                  <FixtureCard key={f.id} fixture={f} />
                ))}
              </ul>
            </div>
          ))}
      </QueryState>
    </section>
  )
}
