import { Link } from 'react-router-dom'
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { LiveRecord } from '../api/types'
import { useLiveRecord } from '../hooks/usePredictions'
import { num, signed, ukDate } from '../lib/format'
import { pendingText } from '../lib/liveRecord'
import QueryState from './QueryState'

/** Small one-line summary for the header bar. */
export function LiveRecordSummary() {
  const { data, isPending, error } = useLiveRecord()
  let text: string
  if (error) text = 'Live record unavailable'
  else if (isPending) text = 'Live record loading…'
  else if (data.matches_scored === 0) text = pendingText(data)
  else {
    text =
      `Live record since ${data.started ? ukDate(data.started) : '–'}: ${data.matches_scored} scored` +
      (data.model_rps != null && data.market_rps != null
        ? ` · RPS model ${num(data.model_rps)} v market ${num(data.market_rps)}`
        : data.model_rps_all != null
          ? ` · model RPS ${num(data.model_rps_all)} (market odds pending)`
          : '')
  }
  return (
    <Link to="/backtest#live" className="block py-1.5 text-xs font-medium text-white/90 hover:text-white hover:underline">
      {text}
    </Link>
  )
}

function Figure({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="rounded-xl bg-page px-3 py-2">
      <dt className="text-[11px] font-semibold uppercase tracking-wide text-muted">{label}</dt>
      <dd className="text-lg font-bold tabular-nums">{value}</dd>
      {hint && <dd className="text-xs text-muted">{hint}</dd>}
    </div>
  )
}

/** The out-of-sample record: predictions stored before kick-off, scored once results arrive. */
export default function LiveRecordPanel() {
  const { data, isPending, error } = useLiveRecord()
  return (
    <section id="live" aria-labelledby="live-heading" className="scroll-mt-4 space-y-3 rounded-2xl bg-white p-4 shadow-card">
      <h3 id="live-heading" className="text-xl text-primary">
        Live record
      </h3>
      <QueryState isPending={isPending} error={error}>
        {data && (
          <>
            <p className="text-sm text-muted">
              Predictions saved before kick-off and scored against the result afterwards. Nothing is
              back-filled, so this is the honest test.
            </p>
            <dl className="grid grid-cols-2 gap-2 sm:grid-cols-4">
              <Figure label="Started" value={data.started ? ukDate(data.started) : '–'} />
              <Figure
                label="Matches scored"
                value={String(data.matches_scored)}
                hint={`${data.pending} still to play`}
              />
              <Figure label="Model RPS" value={num(data.model_rps ?? data.model_rps_all)} hint="lower is better" />
              <Figure
                label="Market RPS"
                value={num(data.market_rps)}
                hint={data.rps_diff != null ? `model − market ${signed(data.rps_diff)}` : 'closing odds pending'}
              />
            </dl>
            {data.matches_scored === 0 ? (
              <p role="status" className="rounded-xl bg-page px-3 py-2 text-sm font-medium">
                {pendingText(data)}
              </p>
            ) : (
              data.series.length > 0 && <LiveSeries record={data} />
            )}
          </>
        )}
      </QueryState>
    </section>
  )
}

function LiveSeries({ record }: { record: LiveRecord }) {
  return (
    <figure>
      <figcaption className="mb-1 text-sm font-semibold text-primary">
        Running RPS, matches with closing odds (lower is better)
      </figcaption>
      <div className="h-56 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={record.series} margin={{ top: 8, right: 12, bottom: 4, left: 0 }}>
            <CartesianGrid stroke="#e6e0e9" />
            <XAxis dataKey="date" tickFormatter={ukDate} tick={{ fontSize: 12 }} minTickGap={32} />
            <YAxis domain={['auto', 'auto']} tick={{ fontSize: 12 }} width={48} tickFormatter={(v: number) => v.toFixed(3)} />
            <Tooltip labelFormatter={(l) => ukDate(String(l))} formatter={(v) => num(Number(v))} />
            <Legend />
            <Line type="monotone" dataKey="model_rps" name="Model" stroke="#37003c" strokeWidth={2} dot={false} />
            <Line type="monotone" dataKey="market_rps" name="Market" stroke="#e90052" strokeWidth={2} dot={false} strokeDasharray="5 3" />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </figure>
  )
}
