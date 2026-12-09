import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceDot,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { CalibrationBin, TuningMetrics } from '../api/types'
import { num, pct, ukDate } from '../lib/format'

const MODEL = '#37003c'
const MARKET = '#e90052'
const GRID = '#e6e0e9'

function Chart({ title, caption, children }: { title: string; caption: string; children: React.ReactNode }) {
  return (
    <figure className="rounded-2xl bg-white p-4 shadow-card">
      <figcaption>
        <h3 className="text-xl text-primary">{title}</h3>
        <p className="mb-2 mt-1 text-sm text-muted">{caption}</p>
      </figcaption>
      <div className="h-72 w-full">{children}</div>
    </figure>
  )
}

/** Forecast probability v how often it happened, model and market, against the perfect diagonal. */
export function CalibrationChart({ model, market }: { model: CalibrationBin[]; market: CalibrationBin[] }) {
  const toPoints = (bins: CalibrationBin[]) =>
    bins.map((b) => ({ forecast: b.mean_forecast, observed: b.observed, n: b.n }))
  return (
    <Chart
      title="Calibration"
      caption="When a forecaster says 30%, does it happen about 30% of the time? The closer a line is to the dotted diagonal, the better. Home, draw and away forecasts are pooled."
    >
      <ResponsiveContainer width="100%" height="100%">
        <LineChart margin={{ top: 8, right: 16, bottom: 20, left: 4 }}>
          <CartesianGrid stroke={GRID} />
          <XAxis
            type="number"
            dataKey="forecast"
            domain={[0, 1]}
            tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
            tick={{ fontSize: 12 }}
            label={{ value: 'Forecast probability', position: 'insideBottom', offset: -12, fontSize: 12 }}
          />
          <YAxis
            type="number"
            domain={[0, 1]}
            tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
            tick={{ fontSize: 12 }}
            width={44}
            label={{ value: 'Observed', angle: -90, position: 'insideLeft', fontSize: 12 }}
          />
          <ReferenceLine
            segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]}
            stroke="#5b4b63"
            strokeDasharray="2 4"
            ifOverflow="extendDomain"
          />
          <Tooltip
            formatter={(v, name) => [pct(Number(v)), name === 'observed' ? 'Happened' : String(name)]}
            labelFormatter={(l) => `Forecast ${pct(Number(l))}`}
          />
          <Legend verticalAlign="top" />
          <Line data={toPoints(model)} name="Model" dataKey="observed" stroke={MODEL} strokeWidth={2} dot={{ r: 3 }} isAnimationActive={false} />
          <Line data={toPoints(market)} name="Market" dataKey="observed" stroke={MARKET} strokeWidth={2} strokeDasharray="5 3" dot={{ r: 3 }} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    </Chart>
  )
}

/** Running profit (in units) of the simulated flat-stake value-bet test. */
export function ProfitChart({ curve }: { curve: [string, number, number][] }) {
  const data = curve.map(([date, profit, bets]) => ({ date, profit, bets }))
  return (
    <Chart
      title="Simulated profit from value bets"
      caption="A test of whether the model finds prices the market gets wrong: 1 unit staked at the average closing odds whenever the model rates an outcome likelier than the market does, in a simulation on past matches. A line that stays below zero means there is no edge. This is not a strategy to follow."
    >
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 8, right: 16, bottom: 4, left: 0 }}>
          <CartesianGrid stroke={GRID} />
          <XAxis dataKey="date" tickFormatter={ukDate} tick={{ fontSize: 12 }} minTickGap={48} />
          <YAxis tick={{ fontSize: 12 }} width={52} tickFormatter={(v: number) => `${v}u`} />
          <ReferenceLine y={0} stroke="#1f1024" />
          <Tooltip
            labelFormatter={(l) => ukDate(String(l))}
            formatter={(v, _n, item) => [`${Number(v).toFixed(1)} units after ${item.payload.bets} bets`, 'Cumulative']}
          />
          <Line type="monotone" dataKey="profit" name="Cumulative profit" stroke={MODEL} strokeWidth={2} dot={false} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    </Chart>
  )
}

/** RPS of the tuning seasons for each decay rate xi; lower is better. */
export function TuningChart({ tuning }: { tuning: TuningMetrics }) {
  const best = tuning.table.find((r) => r.xi === tuning.best_xi)
  return (
    <Chart
      title="Choosing the time-decay (xi)"
      caption={`Older matches count for less in the model; xi sets how fast. Each point is the ranked probability score (RPS, lower is better) over ${tuning.n_matches.toLocaleString('en-GB')} matches in 2005/06–2021/22. The hold-out seasons were not used to choose it.`}
    >
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={tuning.table} margin={{ top: 8, right: 16, bottom: 20, left: 4 }}>
          <CartesianGrid stroke={GRID} />
          <XAxis
            dataKey="xi"
            type="number"
            domain={['dataMin', 'dataMax']}
            ticks={tuning.table.map((r) => r.xi)}
            tick={{ fontSize: 12 }}
            label={{ value: 'xi (decay rate)', position: 'insideBottom', offset: -12, fontSize: 12 }}
          />
          <YAxis domain={['auto', 'auto']} tick={{ fontSize: 12 }} width={52} tickFormatter={(v: number) => v.toFixed(4)} />
          <Tooltip formatter={(v) => [num(Number(v)), 'RPS']} labelFormatter={(l) => `xi ${l}`} />
          <Line type="monotone" dataKey="rps" name="RPS" stroke={MODEL} strokeWidth={2} dot={{ r: 4 }} isAnimationActive={false} />
          {best && (
            <ReferenceDot
              x={best.xi}
              y={best.rps}
              r={8}
              fill="none"
              stroke={MARKET}
              strokeWidth={2}
              label={{ value: `best: ${best.xi}`, position: 'top', fontSize: 12, fill: '#1f1024' }}
            />
          )}
        </LineChart>
      </ResponsiveContainer>
    </Chart>
  )
}
