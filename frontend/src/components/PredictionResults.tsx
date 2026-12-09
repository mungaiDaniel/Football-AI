import { Link } from 'react-router-dom'
import type { HistoryRow } from '../api/types'
import { useLiveRecord, usePredictionHistory } from '../hooks/usePredictions'
import { num, pct, ukDate } from '../lib/format'
import { pendingText } from '../lib/liveRecord'
import QueryState from './QueryState'
import TeamCrest from './TeamCrest'

interface Running {
  row: HistoryRow
  modelRps: number // mean over every scored match so far
  marketRps: number | null // mean over matches so far that have market odds
  modelLikeForLike: number | null // model mean over the same matches as marketRps
}

/** Running means in match order. The market and like-for-like model means use only matches with odds. */
function withRunning(rows: HistoryRow[]): Running[] {
  let n = 0
  let sum = 0
  let nm = 0
  let sumMarket = 0
  let sumModelOnMarket = 0
  return rows.map((row) => {
    n += 1
    sum += row.rps_model
    if (row.rps_market != null) {
      nm += 1
      sumMarket += row.rps_market
      sumModelOnMarket += row.rps_model
    }
    return {
      row,
      modelRps: sum / n,
      marketRps: nm ? sumMarket / nm : null,
      modelLikeForLike: nm ? sumModelOnMarket / nm : null,
    }
  })
}

const outcomeWord = { home: 'home win', draw: 'draw', away: 'away win' } as const

/** Past live predictions beside the actual results, with the RPS of each and a running RPS. */
export default function PredictionResults() {
  const history = usePredictionHistory(undefined)
  const live = useLiveRecord()
  const rows = history.data ? withRunning(history.data) : []
  const last = rows.at(-1)

  return (
    <section aria-labelledby="pred-heading" className="space-y-3 rounded-2xl bg-white p-4 shadow-card">
      <h3 id="pred-heading" className="text-xl text-primary">Predictions v results</h3>
      <QueryState isPending={history.isPending} error={history.error}>
        {history.data && history.data.length === 0 && (
          <p role="status" className="rounded-xl bg-page px-3 py-2 text-sm font-medium">
            {pendingText(live.data)}
          </p>
        )}
        {last && (
          <>
            <p className="text-sm text-muted">
              Each prediction was saved before kick-off. RPS measures forecast error, so lower is better.
              Running RPS after {rows.length} {rows.length === 1 ? 'match' : 'matches'}: model{' '}
              <strong className="text-ink">{num(last.modelRps)}</strong>
              {last.marketRps != null && last.modelLikeForLike != null && (
                <>
                  ; on the matches with closing odds, model{' '}
                  <strong className="text-ink">{num(last.modelLikeForLike)}</strong> v bookmakers{' '}
                  <strong className="text-ink">{num(last.marketRps)}</strong>
                </>
              )}
              .
            </p>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[40rem] text-sm">
                <thead>
                  <tr className="border-b border-primary/15 text-xs uppercase tracking-wide text-muted">
                    <th scope="col" className="py-1.5 text-left font-semibold">Date</th>
                    <th scope="col" className="px-2 py-1.5 text-left font-semibold">Match</th>
                    <th scope="col" className="px-2 py-1.5 text-center font-semibold">Result</th>
                    <th scope="col" className="px-2 py-1.5 text-right font-semibold">Home / Draw / Away</th>
                    <th scope="col" className="px-2 py-1.5 text-right font-semibold">RPS model</th>
                    <th scope="col" className="px-2 py-1.5 text-right font-semibold">RPS market</th>
                    <th scope="col" className="py-1.5 pl-2 text-right font-semibold">Running RPS</th>
                  </tr>
                </thead>
                <tbody>
                  {[...rows].reverse().map(({ row: r, modelRps }) => {
                    const m = r.match
                    const p = r.result_1x2
                    return (
                      <tr key={r.prediction_id} className="border-b border-primary/10 last:border-0">
                        <td className="whitespace-nowrap py-2 text-muted">{ukDate(m.date)}</td>
                        <td className="px-2 py-2">
                          <Link to={`/match/${m.id}`} className="flex items-center gap-2 font-medium hover:underline">
                            <TeamCrest name={m.home_team} shortName={m.home_short_name} crestUrl={m.home_crest_url} size="sm" />
                            <span>{m.home_short_name ?? m.home_team} v {m.away_short_name ?? m.away_team}</span>
                            <TeamCrest name={m.away_team} shortName={m.away_short_name} crestUrl={m.away_crest_url} size="sm" />
                          </Link>
                        </td>
                        <td className="px-2 py-2 text-center font-bold tabular-nums">
                          {m.home_goals}–{m.away_goals}
                          <span className="sr-only"> ({outcomeWord[r.outcome]})</span>
                        </td>
                        <td className="px-2 py-2 text-right tabular-nums">
                          {(['home', 'draw', 'away'] as const).map((k, i) => (
                            <span key={k}>
                              {i > 0 && ' / '}
                              <span className={r.outcome === k ? 'font-bold underline decoration-pink decoration-2 underline-offset-2' : ''}>
                                {pct(p[k].probability)}
                              </span>
                            </span>
                          ))}
                        </td>
                        <td className="px-2 py-2 text-right tabular-nums">{num(r.rps_model)}</td>
                        <td className="px-2 py-2 text-right tabular-nums">{num(r.rps_market)}</td>
                        <td className="py-2 pl-2 text-right tabular-nums">{num(modelRps)}</td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
            <p className="text-xs text-muted">The underlined percentage is the outcome that happened.</p>
          </>
        )}
      </QueryState>
    </section>
  )
}
