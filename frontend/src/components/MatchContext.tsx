import type { Headline, TeamContext, UnavailablePlayer } from '../api/types'
import { useMatchContext } from '../hooks/usePredictions'
import { ukDate, ukDateTime } from '../lib/format'
import QueryState from './QueryState'

const STATUS_STYLE: Record<string, string> = {
  i: 'bg-red-100 text-red-900',
  d: 'bg-amber-100 text-amber-900',
  s: 'bg-slate-200 text-slate-800',
}

function Player({ p }: { p: UnavailablePlayer }) {
  const chance = p.chance_this_round != null ? `${p.chance_this_round}% chance of playing` : null
  return (
    <li className="py-1.5">
      <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
        <span className="font-medium">{p.name}</span>
        <span className="text-xs text-muted">{p.position}</span>
        <span className={`rounded-full px-2 py-0.5 text-xs font-semibold ${STATUS_STYLE[p.status] ?? 'bg-slate-100'}`}>
          {p.status_label}
        </span>
      </div>
      {(p.news || chance) && <p className="text-xs text-muted">{p.news || chance}</p>}
    </li>
  )
}

function Headlines({ items }: { items: Headline[] }) {
  if (items.length === 0) return <p className="text-sm text-muted">No recent headlines stored.</p>
  return (
    <ul className="space-y-1.5">
      {items.map((h) => (
        <li key={h.url} className="text-sm">
          <a href={h.url} target="_blank" rel="noreferrer noopener" className="font-medium text-primary hover:underline">
            {h.title}
          </a>
          <span className="block text-xs text-muted">The Guardian · {ukDate(h.published)}</span>
        </li>
      ))}
    </ul>
  )
}

function Team({ t }: { t: TeamContext }) {
  return (
    <div className="min-w-0">
      <h4 className="mb-1 text-lg text-primary">{t.team}</h4>
      <h5 className="text-xs font-semibold uppercase tracking-wide text-muted">Injured, doubtful or suspended</h5>
      {t.unavailable.length === 0 ? (
        <p className="py-1.5 text-sm text-muted">None listed.</p>
      ) : (
        <ul className="divide-y divide-primary/10">
          {t.unavailable.map((p) => (
            <Player key={p.player_id} p={p} />
          ))}
        </ul>
      )}
      {t.availability_as_of && (
        <p className="mt-1 text-xs text-muted">Squad news as of {ukDateTime(t.availability_as_of)}</p>
      )}
      <h5 className="mb-1 mt-4 text-xs font-semibold uppercase tracking-wide text-muted">Latest headlines</h5>
      <Headlines items={t.headlines} />
    </div>
  )
}

/** Injuries and headlines for both teams, shown for context only: no prediction uses them. */
export default function MatchContext({ matchId }: { matchId: number }) {
  const query = useMatchContext(matchId)
  const d = query.data
  return (
    <section aria-labelledby="context-heading" className="rounded-2xl bg-white p-4 shadow-card">
      <h3 id="context-heading" className="text-xl text-primary">
        Team news <span className="text-sm font-medium text-muted">(for context)</span>
      </h3>
      <p className="mb-3 text-xs text-muted">
        Availability comes from the Fantasy Premier League feed as it is now, not as it was when the prediction was
        made. Headlines are from The Guardian. The model does not use either.
      </p>
      <QueryState isPending={query.isPending} error={query.error}>
        {d && (
          <>
            <div className="grid gap-6 sm:grid-cols-2">
              <Team t={d.home} />
              <Team t={d.away} />
            </div>
            {!d.headlines_available && (
              <p className="mt-3 text-xs text-muted">
                No Guardian articles are cached yet (a Guardian API key is needed to fetch them).
              </p>
            )}
          </>
        )}
      </QueryState>
    </section>
  )
}
