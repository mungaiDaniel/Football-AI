import { Link, useParams } from 'react-router-dom'
import { ApiError } from '../api/client'
import type { PredictionDetail } from '../api/types'
import MarketTabs from '../components/MarketTabs'
import MarketCompare from '../components/MarketCompare'
import MatchContext from '../components/MatchContext'
import QueryState from '../components/QueryState'
import ScoreHeatmap from '../components/ScoreHeatmap'
import TeamCrest from '../components/TeamCrest'
import { usePredictionDetail } from '../hooks/usePredictions'
import { num, ukDate, ukDateTime, ukTime } from '../lib/format'

function Header({ d }: { d: PredictionDetail }) {
  const m = d.match
  const finished = m.status === 'finished' && m.home_goals != null && m.away_goals != null
  return (
    <div className="rounded-2xl border-t-2 border-t-accent bg-white p-4 shadow-card">
      <div className="grid grid-cols-[1fr_auto_1fr] items-center gap-2">
        <div className="flex flex-col items-center gap-2 text-center">
          <TeamCrest name={m.home_team} shortName={m.home_short_name} crestUrl={m.home_crest_url} size="lg" />
          <span className="font-semibold leading-tight">{m.home_team}</span>
        </div>
        <div className="text-center">
          {finished ? (
            <div className="text-3xl font-extrabold tabular-nums text-primary">
              {m.home_goals}–{m.away_goals}
            </div>
          ) : (
            <div className="text-2xl font-extrabold tabular-nums text-primary">
              {m.kickoff_utc ? ukTime(m.kickoff_utc) : 'TBC'}
            </div>
          )}
          <div className="text-xs font-medium text-muted">
            {finished ? 'Full time' : 'UK time'} · {ukDate(m.kickoff_utc ?? m.date)}
          </div>
        </div>
        <div className="flex flex-col items-center gap-2 text-center">
          <TeamCrest name={m.away_team} shortName={m.away_short_name} crestUrl={m.away_crest_url} size="lg" />
          <span className="font-semibold leading-tight">{m.away_team}</span>
        </div>
      </div>
    </div>
  )
}

function ExpectedGoals({ d }: { d: PredictionDetail }) {
  const m = d.match
  const rows = [
    { label: 'Full time', h: d.exp_home_goals, a: d.exp_away_goals },
    ...(d.ht_exp_home_goals != null && d.ht_exp_away_goals != null
      ? [{ label: 'Half time', h: d.ht_exp_home_goals, a: d.ht_exp_away_goals }]
      : []),
  ]
  return (
    <section aria-labelledby="xg-heading" className="rounded-2xl bg-white p-4 shadow-card">
      <h3 id="xg-heading" className="mb-2 text-xl text-primary">Expected goals</h3>
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-primary/15 text-xs uppercase tracking-wide text-muted">
            <th scope="col" className="py-1.5 text-left font-semibold"><span className="sr-only">Period</span></th>
            <th scope="col" className="px-2 py-1.5 text-right font-semibold">{m.home_short_name ?? m.home_team}</th>
            <th scope="col" className="px-2 py-1.5 text-right font-semibold">{m.away_short_name ?? m.away_team}</th>
            <th scope="col" className="py-1.5 pl-2 text-right font-semibold">Total</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.label} className="border-b border-primary/10 last:border-0">
              <th scope="row" className="py-2 text-left font-medium">{r.label}</th>
              <td className="px-2 py-2 text-right text-lg font-bold tabular-nums">{num(r.h, 2)}</td>
              <td className="px-2 py-2 text-right text-lg font-bold tabular-nums">{num(r.a, 2)}</td>
              <td className="py-2 pl-2 text-right text-lg font-bold tabular-nums">{num(r.h + r.a, 2)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  )
}

export default function MatchPage() {
  const id = Number(useParams().id)
  const query = usePredictionDetail(id)
  const d = query.data
  const notPredicted = query.error instanceof ApiError && query.error.status === 404

  return (
    <section className="space-y-4">
      <Link to="/" className="inline-block text-sm font-semibold text-primary hover:underline">
        ← Fixtures
      </Link>

      {!Number.isInteger(id) || id <= 0 ? (
        <p role="alert" className="rounded-2xl bg-red-100 px-4 py-3 text-sm font-medium text-red-900">
          That is not a valid match id.
        </p>
      ) : notPredicted ? (
        <p role="alert" className="rounded-2xl bg-white px-4 py-3 text-sm text-muted shadow-card">
          No prediction was saved for this match before kick-off. Go back to Fixtures and press “Refresh
          predictions” for matches that have not started.
        </p>
      ) : (
        <QueryState isPending={query.isPending} error={query.error}>
          {d && (
            <>
              <h2 className="sr-only">
                {d.match.home_team} v {d.match.away_team}
              </h2>
              <Header d={d} />
              <p className="text-sm text-muted">
                Prediction made {ukDateTime(d.predicted_at)}
                {d.trained_up_to && <> · model fitted on matches up to {ukDate(d.trained_up_to)}</>}
                {d.xi != null && <> · time-decay {d.xi}</>}
              </p>

              <ExpectedGoals d={d} />

              <MarketCompare comparison={d.comparison} home={d.match.home_team} away={d.match.away_team} />

              <section aria-labelledby="grid-heading" className="rounded-2xl bg-white p-4 shadow-card">
                <h3 id="grid-heading" className="mb-2 text-xl text-primary">Scoreline probabilities</h3>
                <ScoreHeatmap grid={d.score_grid} home={d.match.home_team} away={d.match.away_team} />
              </section>

              <section aria-labelledby="markets-heading" className="rounded-2xl bg-white p-4 shadow-card">
                <h3 id="markets-heading" className="mb-2 text-xl text-primary">Markets</h3>
                <p className="mb-3 text-xs text-muted">
                  Fair odds are 1 ÷ probability with no margin. They describe the model’s view only.
                  {d.odds.length === 0 && ' No bookmaker odds are stored for this match.'}
                </p>
                <MarketTabs
                  markets={d.markets}
                  bookOdds={d.odds}
                  teams={{
                    home: d.match.home_team,
                    away: d.match.away_team,
                    homeShort: d.match.home_short_name ?? d.match.home_team,
                    awayShort: d.match.away_short_name ?? d.match.away_team,
                  }}
                />
              </section>

              <MatchContext matchId={id} />
            </>
          )}
        </QueryState>
      )}
    </section>
  )
}
