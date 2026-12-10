import { useEffect } from 'react'
import { useLocation } from 'react-router-dom'
import type { HoldoutMetrics } from '../api/types'
import { CalibrationChart, ProfitChart, TuningChart } from '../components/BacktestCharts'
import ChallengerPanel from '../components/ChallengerPanel'
import LiveRecordPanel from '../components/LiveRecord'
import QueryState from '../components/QueryState'
import { useHoldoutBacktest, useTuningBacktest } from '../hooks/usePredictions'
import { useUnderstatStatus } from '../hooks/useUnderstat'
import { num, pct, seasonLabel, signed, ukDate } from '../lib/format'

/** The bet summary the verdict rule uses (keys are strings like "0.0", so compare as numbers). */
function ruleBets(m: HoldoutMetrics) {
  const thresholds = m.bets[m.verdict.rule_bets_book]?.thresholds ?? {}
  return Object.entries(thresholds).find(([k]) => Number(k) === m.verdict.rule_bets_threshold)?.[1]
}

/** The verdict in plain words, whichever way it went. */
function Verdict({ m }: { m: HoldoutMetrics }) {
  const v = m.verdict
  const x = m.vs_market_1x2
  const bets = ruleBets(m)
  const checks = [
    {
      ok: v.rps_beats_market,
      text: `Forecast accuracy (RPS, lower is better): model ${num(x.model.rps)} v market ${num(x.market.rps)}`,
    },
    {
      ok: v.roi_positive,
      text: `Simulated flat-stake value bets at closing odds: ${bets ? `${pct(bets.roi)} return on ${bets.bets.toLocaleString('en-GB')} bets` : 'no bets'}`,
    },
    {
      ok: v.enough_bets,
      text: `At least ${v.min_bets} simulated bets to judge it`,
    },
  ]
  return (
    <section
      aria-labelledby="verdict-heading"
      className={`rounded-2xl border-l-8 bg-white p-5 shadow-card ${v.passed ? 'border-l-green-700' : 'border-l-pink'}`}
    >
      <p className="text-xs font-bold uppercase tracking-wide text-muted">
        Hold-out verdict · {m.n_matches.toLocaleString('en-GB')} matches, {ukDate(m.first_date)} to {ukDate(m.last_date)}
      </p>
      <h3 id="verdict-heading" className="mt-1 text-2xl text-primary sm:text-3xl">
        {v.passed
          ? 'The model beats the bookmakers’ closing odds on this test'
          : 'The model does not beat the bookmakers’ closing odds'}
      </h3>
      <p className="mt-2 text-sm">
        {v.passed
          ? 'It passed both tests on matches it never saw while being built. One pass is not proof of an edge, so the live record below is the real check.'
          : 'On matches it never saw while being built, the market’s closing odds forecast results more accurately than the model, and the simulated value bets lost money. There is no evidence of an edge. These predictions are for research and learning.'}
      </p>
      <ul className="mt-3 space-y-1 text-sm">
        {checks.map((c) => (
          <li key={c.text} className="flex gap-2">
            <span aria-hidden className={`font-bold ${c.ok ? 'text-green-800' : 'text-pink'}`}>
              {c.ok ? '✓' : '✗'}
            </span>
            <span>
              <span className="sr-only">{c.ok ? 'Passed: ' : 'Failed: '}</span>
              {c.text}
            </span>
          </li>
        ))}
      </ul>
      <p className="mt-3 text-xs text-muted">
        The rule: the model must beat the market on RPS <em>and</em> make a profit in the simulation over at
        least {v.min_bets} bets. Benchmark: {m.benchmark}.
      </p>
    </section>
  )
}

function Row({
  market,
  measure,
  model,
  mkt,
  digits = 4,
  higherBetter = false,
  asPct = false,
}: {
  market: string
  measure: string
  model: number
  mkt: number
  digits?: number
  higherBetter?: boolean
  asPct?: boolean
}) {
  const diff = model - mkt
  const modelWins = higherBetter ? diff > 0 : diff < 0
  const show = (v: number) => (asPct ? pct(v) : num(v, digits))
  return (
    <tr className="border-b border-primary/10 last:border-0">
      <th scope="row" className="py-2 pr-2 text-left font-medium">{market}</th>
      <td className="px-2 py-2">{measure}</td>
      <td className="px-2 py-2 text-right tabular-nums">{show(model)}</td>
      <td className="px-2 py-2 text-right tabular-nums">{show(mkt)}</td>
      <td className="px-2 py-2 text-right tabular-nums">{asPct ? `${diff >= 0 ? '+' : '−'}${(Math.abs(diff) * 100).toFixed(1)} pts` : signed(diff, digits)}</td>
      <td className="py-2 pl-2 text-right font-semibold">{modelWins ? 'Model' : 'Market'}</td>
    </tr>
  )
}

function ComparisonTable({ m }: { m: HoldoutMetrics }) {
  const x = m.vs_market_1x2
  return (
    <section aria-labelledby="cmp-heading" className="rounded-2xl bg-white p-4 shadow-card">
      <h3 id="cmp-heading" className="text-xl text-primary">Model v market</h3>
      <p className="mb-2 mt-1 text-sm text-muted">
        The market is the average closing odds with the bookmaker’s margin removed. Lower is better for every
        measure except accuracy.
      </p>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[34rem] text-sm">
          <thead>
            <tr className="border-b border-primary/15 text-xs uppercase tracking-wide text-muted">
              <th scope="col" className="py-1.5 text-left font-semibold">Market</th>
              <th scope="col" className="px-2 py-1.5 text-left font-semibold">Measure</th>
              <th scope="col" className="px-2 py-1.5 text-right font-semibold">Model</th>
              <th scope="col" className="px-2 py-1.5 text-right font-semibold">Bookmakers</th>
              <th scope="col" className="px-2 py-1.5 text-right font-semibold">Difference</th>
              <th scope="col" className="py-1.5 pl-2 text-right font-semibold">Better</th>
            </tr>
          </thead>
          <tbody>
            <Row market="Match result (1X2)" measure="RPS" model={x.model.rps} mkt={x.market.rps} />
            <Row market="Match result (1X2)" measure="Log loss" model={x.model.log_loss} mkt={x.market.log_loss} />
            <Row market="Match result (1X2)" measure="Brier score" model={x.model.brier} mkt={x.market.brier} />
            <Row market="Match result (1X2)" measure="Accuracy" model={x.model.accuracy} mkt={x.market.accuracy} higherBetter asPct />
            <Row market="Over / under 2.5 goals" measure="Log loss" model={m.ou25.model_log_loss} mkt={m.ou25.market_log_loss} />
            <Row market="Asian handicap (main line)" measure="Log loss" model={m.ah_main_line.model_log_loss} mkt={m.ah_main_line.market_log_loss} />
          </tbody>
        </table>
      </div>
      <p className="mt-2 text-xs text-muted">
        Match result: {x.model.n.toLocaleString('en-GB')} matches; the RPS gap is {signed(x.rps_diff)} (± {num(x.rps_diff_se)}
        standard error). Over/under: {m.ou25.n.toLocaleString('en-GB')} matches; handicap:{' '}
        {m.ah_main_line.n.toLocaleString('en-GB')}. Only the match result has an RPS, Brier score and accuracy.
      </p>

      <h4 className="mt-5 text-base font-extrabold text-primary">By season (RPS, match result)</h4>
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-primary/15 text-xs uppercase tracking-wide text-muted">
              <th scope="col" className="py-1.5 text-left font-semibold">Season</th>
              <th scope="col" className="px-2 py-1.5 text-right font-semibold">Matches</th>
              <th scope="col" className="px-2 py-1.5 text-right font-semibold">Model</th>
              <th scope="col" className="py-1.5 pl-2 text-right font-semibold">Bookmakers</th>
            </tr>
          </thead>
          <tbody>
            {m.by_season.map((s) => (
              <tr key={s.season} className="border-b border-primary/10 last:border-0">
                <th scope="row" className="py-1.5 text-left font-medium">{seasonLabel(s.season)}</th>
                <td className="px-2 py-1.5 text-right tabular-nums">{s.n}</td>
                <td className="px-2 py-1.5 text-right tabular-nums">{num(s.model_rps)}</td>
                <td className="py-1.5 pl-2 text-right tabular-nums">{num(s.market_rps)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}

const MARKET_NAMES: Record<string, string> = { '1x2': 'Match result', ou25: 'Over / under 2.5', ah: 'Asian handicap' }

function SimulationTable({ m }: { m: HoldoutMetrics }) {
  const all = ruleBets(m)
  if (!all) return null
  const rows = [['All three markets', all] as const, ...Object.entries(all.by_market).map(([k, v]) => [MARKET_NAMES[k] ?? k, v] as const)]
  return (
    <section aria-labelledby="sim-heading" className="rounded-2xl bg-white p-4 shadow-card">
      <h3 id="sim-heading" className="text-xl text-primary">Value-bet simulation, by market</h3>
      <p className="mb-2 mt-1 text-sm text-muted">
        Flat 1-unit stakes at the average closing odds on past matches, to test for an edge. A positive return
        over at least {m.verdict.min_bets} bets would be needed. Return is profit divided by the amount staked.
      </p>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[28rem] text-sm">
          <thead>
            <tr className="border-b border-primary/15 text-xs uppercase tracking-wide text-muted">
              <th scope="col" className="py-1.5 text-left font-semibold">Market</th>
              <th scope="col" className="px-2 py-1.5 text-right font-semibold">Bets</th>
              <th scope="col" className="px-2 py-1.5 text-right font-semibold">Profit (units)</th>
              <th scope="col" className="py-1.5 pl-2 text-right font-semibold">Return</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(([name, s]) => (
              <tr key={name} className="border-b border-primary/10 last:border-0">
                <th scope="row" className="py-1.5 text-left font-medium">{name}</th>
                <td className="px-2 py-1.5 text-right tabular-nums">{s.bets.toLocaleString('en-GB')}</td>
                <td className="px-2 py-1.5 text-right tabular-nums">{s.profit.toFixed(1)}</td>
                <td className="py-1.5 pl-2 text-right tabular-nums">
                  {pct(s.roi)} <span className="text-xs text-muted">± {pct(s.roi_se)}</span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}

/** Shown once the daily check has seen Understat's xG endpoint return data again. */
function UnderstatBanner() {
  const { data } = useUnderstatStatus()
  if (!data?.available) return null
  return (
    <p role="status" className="rounded-2xl bg-accent px-4 py-3 text-sm font-semibold text-primary shadow-card">
      Understat is available again{data.checked_on ? ` (checked ${ukDate(data.checked_on)})` : ''}. Ready for the xG
      rewrite.
    </p>
  )
}

export default function BacktestPage() {
  const holdout = useHoldoutBacktest()
  const tuning = useTuningBacktest()
  const { hash } = useLocation()
  const m = holdout.data?.run?.metrics ?? null
  const curve = m?.bets[m.verdict.rule_bets_book]?.profit_curve
  const tuned = tuning.data?.run?.metrics ?? null

  // React Router does not scroll to #live by itself, and the panel only exists after the data loads.
  useEffect(() => {
    if (hash && holdout.isSuccess) document.getElementById(hash.slice(1))?.scrollIntoView()
  }, [hash, holdout.isSuccess])

  return (
    <section className="space-y-5">
      <h2 className="text-3xl text-primary">Backtest</h2>
      <UnderstatBanner />

      <QueryState isPending={holdout.isPending} error={holdout.error}>
        {holdout.data?.running && (
          <p role="status" className="rounded-2xl bg-white px-4 py-3 text-sm shadow-card">
            A backtest is running{holdout.data.progress ? `: ${holdout.data.progress}` : ''}. The figures
            below are from the last finished run.
          </p>
        )}
        {holdout.data?.error && (
          <p role="alert" className="rounded-2xl bg-red-100 px-4 py-3 text-sm font-medium text-red-900">
            The last backtest failed: {holdout.data.error}
          </p>
        )}
        {m ? (
          <>
            <Verdict m={m} />
            <LiveRecordPanel />
            <ChallengerPanel />
            <ComparisonTable m={m} />
            <CalibrationChart model={m.vs_market_1x2.calibration_model} market={m.vs_market_1x2.calibration_market} />
            {curve && curve.length > 0 && <ProfitChart curve={curve} />}
            <SimulationTable m={m} />
          </>
        ) : (
          <>
            <p className="rounded-2xl bg-white px-4 py-3 text-sm text-muted shadow-card">
              No hold-out backtest has been stored yet. Run <code>python -m scripts.run_backtest --mode holdout</code>.
            </p>
            <LiveRecordPanel />
            <ChallengerPanel />
          </>
        )}
      </QueryState>

      <QueryState isPending={tuning.isPending} error={tuning.error}>
        {tuned && <TuningChart tuning={tuned} />}
      </QueryState>
    </section>
  )
}
