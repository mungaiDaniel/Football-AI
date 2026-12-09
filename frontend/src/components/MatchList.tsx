import type { Match } from '../api/types'
import TeamCrest from './TeamCrest'

const BOOKMAKERS: Record<string, string> = {
  avg: 'avg',
  pinnacle: 'Pinnacle',
  b365: 'Bet365',
  max: 'best',
}

function formatDate(iso: string): string {
  return new Date(`${iso}T12:00:00`).toLocaleDateString('en-GB', {
    day: 'numeric',
    month: 'short',
    year: 'numeric',
  })
}

/** Full name on wider screens, the 3-letter code on phones. */
function TeamName({ name, short }: { name: string; short: string | null }) {
  return (
    <>
      <span className="hidden sm:inline">{name}</span>
      <span className="sm:hidden" aria-hidden>
        {short ?? name}
      </span>
      <span className="sr-only sm:hidden">{name}</span>
    </>
  )
}

export default function MatchList({ matches }: { matches: Match[] }) {
  if (matches.length === 0) return <p className="text-muted">No results.</p>
  return (
    <ul className="divide-y divide-primary/10 overflow-hidden rounded-2xl bg-white shadow-card">
      {matches.map((m) => (
        <li key={m.id} className="px-3 py-3 sm:px-4">
          <div className="grid grid-cols-[1fr_auto_1fr] items-center gap-2 sm:gap-3">
            <span className="flex items-center justify-end gap-2 text-right text-sm font-semibold">
              <TeamName name={m.home_team} short={m.home_short_name} />
              <TeamCrest name={m.home_team} shortName={m.home_short_name} crestUrl={m.home_crest_url} size="sm" />
            </span>
            <span className="rounded-lg bg-primary px-2.5 py-1 text-sm font-extrabold tabular-nums text-white">
              {m.home_goals}–{m.away_goals}
            </span>
            <span className="flex items-center gap-2 text-sm font-semibold">
              <TeamCrest name={m.away_team} shortName={m.away_short_name} crestUrl={m.away_crest_url} size="sm" />
              <TeamName name={m.away_team} short={m.away_short_name} />
            </span>
          </div>
          <p className="mt-1.5 text-center text-xs text-muted">
            {formatDate(m.date)}
            {' · '}
            {m.closing_odds
              ? `closing ${m.closing_odds.home.toFixed(2)} / ${m.closing_odds.draw.toFixed(2)} / ${m.closing_odds.away.toFixed(2)} (${BOOKMAKERS[m.closing_odds.bookmaker] ?? m.closing_odds.bookmaker})`
              : 'no closing odds'}
          </p>
        </li>
      ))}
    </ul>
  )
}
