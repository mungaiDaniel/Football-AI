import { Link } from 'react-router-dom'
import type { UpcomingPrediction } from '../api/types'
import { pct, ukTime } from '../lib/format'
import { MarketCompact } from './MarketCompare'
import ProbabilityBar from './ProbabilityBar'
import TeamCrest from './TeamCrest'

function Side({ name, short, crest }: { name: string; short: string | null; crest: string | null }) {
  return (
    <div className="flex min-w-0 flex-col items-center gap-2 text-center">
      <TeamCrest name={name} shortName={short} crestUrl={crest} size="lg" />
      <span className="text-sm font-semibold leading-tight">{name}</span>
    </div>
  )
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl bg-page px-2 py-1.5 text-center">
      <dt className="text-[11px] font-semibold uppercase tracking-wide text-muted">{label}</dt>
      <dd className="text-sm font-bold tabular-nums">{value}</dd>
    </div>
  )
}

/** One upcoming match: crests, UK kick-off, the model's 1X2 bar, goals markets and likeliest score. */
export default function FixtureCard({ item }: { item: UpcomingPrediction }) {
  const { fixture: f, prediction: p } = item
  const home = f.home_short_name ?? f.home_team
  const away = f.away_short_name ?? f.away_team
  const top = p?.top_scores[0]

  return (
    <li className="rounded-2xl border-t-2 border-t-accent bg-white shadow-card transition-shadow focus-within:shadow-md hover:shadow-md">
      <Link
        to={`/match/${f.id}`}
        aria-label={`${f.home_team} v ${f.away_team}: match detail`}
        className="block space-y-4 rounded-2xl p-4"
      >
        <div className="grid grid-cols-[1fr_auto_1fr] items-center gap-2">
          <Side name={f.home_team} short={f.home_short_name} crest={f.home_crest_url} />
          <div className="text-center">
            <div className="text-xl font-extrabold tabular-nums text-primary">
              {f.kickoff_utc ? ukTime(f.kickoff_utc) : 'TBC'}
            </div>
            <div className="text-xs font-medium text-muted">UK time</div>
          </div>
          <Side name={f.away_team} short={f.away_short_name} crest={f.away_crest_url} />
        </div>

        {p ? (
          <>
            <ProbabilityBar
              home={p.result_1x2.home.probability}
              draw={p.result_1x2.draw.probability}
              away={p.result_1x2.away.probability}
              homeLabel={home}
              awayLabel={away}
            />
            {item.market && <MarketCompact comparison={item.market} />}
            <dl className="grid grid-cols-[1fr_1fr_1.4fr] gap-2">
              <Stat label="Over 2.5" value={pct(p.over_under_25.over.probability)} />
              <Stat label="BTTS" value={pct(p.btts.yes.probability)} />
              <Stat label="Likeliest score" value={top ? `${top.score} · ${pct(top.probability)}` : '–'} />
            </dl>
          </>
        ) : (
          <p className="rounded-xl bg-page px-3 py-2 text-center text-sm text-muted">
            No prediction yet. Press “Refresh predictions”.
          </p>
        )}
      </Link>
    </li>
  )
}
