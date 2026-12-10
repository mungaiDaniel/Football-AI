import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { PaperBet, PaperSummary } from '../api/types'
import QueryState from '../components/QueryState'
import { num, odds, pct, signed, ukDate } from '../lib/format'
import { usePaperBets } from '../hooks/usePaperBets'

const SELECTION: Record<string, string> = {
  home: 'Home win',
  draw: 'Draw',
  away: 'Away win',
  over: 'Over 2.5',
  under: 'Under 2.5',
}

const VERDICT_STYLE: Record<string, string> = {
  'Beating the closing line': 'bg-accent text-primary',
  'Not beating the closing line': 'bg-red-100 text-red-900',
  'Too early to judge': 'bg-slate-200 text-slate-800',
}

function Stat({ label, value, note }: { label: string; value: string; note?: string }) {
  return (
    <div className="rounded-xl bg-page px-3 py-2">
      <dt className="text-[11px] font-semibold uppercase tracking-wide text-muted">{label}</dt>
      <dd className="text-lg font-bold tabular-nums">{value}</dd>
      {note && <dd className="text-xs text-muted">{note}</dd>}
    </div>
  )
}

function Summary({ s }: { s: PaperSummary }) {
  return (
    <section className="rounded-2xl border-t-2 border-t-accent bg-white p-4 shadow-card" aria-label={s.label}>
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-xl text-primary">{s.label}</h3>
        <span className={`rounded-full px-3 py-1 text-sm font-bold ${VERDICT_STYLE[s.verdict] ?? 'bg-slate-100'}`}>
          {s.verdict}
        </span>
      </div>
      <dl className="grid grid-cols-2 gap-2 sm:grid-cols-3">
        <Stat label="Running profit" value={`${signed(s.profit, 2)} units`} note="settled bets, 1 unit each" />
        <Stat label="ROI" value={s.roi == null ? '–' : `${signed(s.roi * 100, 1)}%`} />
        <Stat
          label="Average CLV"
          value={s.avg_clv == null ? '–' : `${signed(s.avg_clv * 100, 2)}%`}
          note={s.clv_se == null ? `${s.clv_bets} bets with a closing price` : `± ${num(s.clv_se * 100, 2)}% SE, ${s.clv_bets} bets`}
        />
        <Stat label="Bets" value={String(s.bets)} note={`${s.settled} settled, ${s.open} open`} />
      </dl>
      {s.settled < 200 && (
        <p className="mt-2 text-xs text-muted">
          A verdict needs at least 200 settled bets ({s.settled} so far). It then says “Beating the closing line” only if
          average CLV is above zero by more than 2 standard errors.
        </p>
      )}
    </section>
  )
}

function ProfitChart({ summaries }: { summaries: PaperSummary[] }) {
  const n = Math.max(...summaries.map((s) => s.profit_series.length))
  if (n === 0) return null
  const data = Array.from({ length: n }, (_, i) => ({
    bet: i + 1,
    live: summaries[0]?.profit_series[i],
    challenger: summaries[1]?.profit_series[i],
  }))
  return (
    <figure className="rounded-2xl bg-white p-4 shadow-card">
      <figcaption>
        <h3 className="text-xl text-primary">Running profit</h3>
        <p className="mb-2 mt-1 text-sm text-muted">Cumulative units won or lost after each settled bet.</p>
      </figcaption>
      <div className="h-64 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 8, right: 16, bottom: 8, left: 0 }}>
            <CartesianGrid stroke="#e6e0e9" />
            <XAxis dataKey="bet" label={{ value: 'Settled bet', position: 'insideBottom', offset: -2 }} />
            <YAxis />
            <Tooltip />
            <Legend />
            <ReferenceLine y={0} stroke="#7d6f85" strokeDasharray="4 4" />
            <Line type="monotone" dataKey="live" name="Live model" stroke="#37003c" dot={false} strokeWidth={2} />
            <Line type="monotone" dataKey="challenger" name="Challenger" stroke="#e90052" dot={false} strokeWidth={2} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </figure>
  )
}

function BetsTable({ bets }: { bets: PaperBet[] }) {
  if (bets.length === 0) {
    return (
      <p className="rounded-2xl bg-white px-4 py-3 text-sm text-muted shadow-card">
        No paper bets yet. They are recorded when you run the refresh, once upcoming matches have pre-match odds and
        a prediction.
      </p>
    )
  }
  return (
    <div className="overflow-x-auto rounded-2xl bg-white p-4 shadow-card">
      <table className="w-full min-w-[720px] text-sm">
        <caption className="mb-2 text-left text-xl text-primary">Bets (newest first)</caption>
        <thead>
          <tr className="border-b border-primary/15 text-xs uppercase tracking-wide text-muted">
            <th scope="col" className="py-1.5 text-left font-semibold">Match</th>
            <th scope="col" className="px-2 py-1.5 text-left font-semibold">Model</th>
            <th scope="col" className="px-2 py-1.5 text-left font-semibold">Bet</th>
            <th scope="col" className="px-2 py-1.5 text-right font-semibold">Model</th>
            <th scope="col" className="px-2 py-1.5 text-right font-semibold">Taken</th>
            <th scope="col" className="px-2 py-1.5 text-right font-semibold">Closing</th>
            <th scope="col" className="px-2 py-1.5 text-right font-semibold">CLV</th>
            <th scope="col" className="py-1.5 pl-2 text-right font-semibold">Result</th>
          </tr>
        </thead>
        <tbody>
          {bets.map((b) => (
            <tr key={b.id} className="border-b border-primary/10 last:border-0">
              <td className="py-2">
                {b.home_team} v {b.away_team}
                <span className="block text-xs text-muted">{ukDate(b.date)}</span>
              </td>
              <td className="px-2 py-2 text-xs">{b.model === 'dc_live' ? 'Live' : 'Challenger'}</td>
              <td className="px-2 py-2">{SELECTION[b.selection] ?? b.selection}</td>
              <td className="px-2 py-2 text-right tabular-nums">{pct(b.model_prob)}</td>
              <td className="px-2 py-2 text-right tabular-nums">{odds(b.odds_taken)}</td>
              <td className="px-2 py-2 text-right tabular-nums">{odds(b.closing_odds)}</td>
              <td className="px-2 py-2 text-right tabular-nums">{b.clv == null ? '–' : `${signed(b.clv * 100, 1)}%`}</td>
              <td className="py-2 pl-2 text-right font-semibold tabular-nums">
                {b.status === 'open' ? 'Open' : `${b.won ? 'Won' : 'Lost'} ${signed(b.profit, 2)}`}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export default function PaperBetsPage() {
  const query = usePaperBets()
  const d = query.data
  return (
    <section className="space-y-4">
      <h2 className="text-3xl text-primary">Paper bets</h2>
      <p className="rounded-2xl bg-white px-4 py-2 text-sm text-muted shadow-card">
        Hypothetical bets only. Nothing is ever placed with a bookmaker, and this app never connects to a betting
        account. {d?.rule}
      </p>
      <QueryState isPending={query.isPending} error={query.error}>
        {d && (
          <>
            {d.summaries.map((s) => (
              <Summary key={s.model} s={s} />
            ))}
            <ProfitChart summaries={d.summaries} />
            <BetsTable bets={d.bets} />
            <p className="text-xs text-muted">
              Closing line value = odds taken ÷ best closing odds − 1, using the closing prices in the football-data.co.uk
              CSV. The price taken is the best available pre-match price, so it is compared with the best closing price.
            </p>
          </>
        )}
      </QueryState>
    </section>
  )
}
