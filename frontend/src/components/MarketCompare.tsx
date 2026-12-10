import type { ComparisonRow, MarketComparison } from '../api/types'
import { pct } from '../lib/format'

/** A percentage-point difference with an explicit sign, e.g. +3.2 pts. */
function pts(diff: number): string {
  const v = (diff * 100).toFixed(1)
  return `${diff >= 0 ? '+' : '−'}${Math.abs(Number(v)).toFixed(1)} pts`
}

const LABEL: Record<string, string> = {
  home: 'Home win',
  draw: 'Draw',
  away: 'Away win',
  over: 'Over 2.5',
  under: 'Under 2.5',
}

function Table({ title, rows }: { title: string; rows: ComparisonRow[] }) {
  return (
    <table className="w-full text-sm">
      <caption className="mb-1 text-left text-xs font-semibold uppercase tracking-wide text-muted">{title}</caption>
      <thead>
        <tr className="border-b border-primary/15 text-xs uppercase tracking-wide text-muted">
          <th scope="col" className="py-1.5 text-left font-semibold"><span className="sr-only">Selection</span></th>
          <th scope="col" className="px-2 py-1.5 text-right font-semibold">Model</th>
          <th scope="col" className="px-2 py-1.5 text-right font-semibold">Market</th>
          <th scope="col" className="py-1.5 pl-2 text-right font-semibold">Difference</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.selection} className="border-b border-primary/10 last:border-0">
            <th scope="row" className="py-2 text-left font-medium">{LABEL[r.selection] ?? r.selection}</th>
            <td className="px-2 py-2 text-right font-bold tabular-nums">{pct(r.model_prob)}</td>
            <td className="px-2 py-2 text-right tabular-nums">{pct(r.market_prob)}</td>
            <td className="py-2 pl-2 text-right font-semibold tabular-nums">{pts(r.difference)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

/** Model v margin-free market probabilities for a match (match page). */
export default function MarketCompare({
  comparison,
}: {
  comparison: MarketComparison | null
  home?: string
  away?: string
}) {
  return (
    <section aria-labelledby="market-heading" className="rounded-2xl bg-white p-4 shadow-card">
      <h3 id="market-heading" className="text-xl text-primary">Model v market</h3>
      {comparison ? (
        <>
          <p className="mb-3 text-xs text-muted">
            Market = {comparison.source}
            {comparison.margin_1x2 != null && <> (margin removed: {(comparison.margin_1x2 * 100).toFixed(1)}%)</>}. The
            market is shown for comparison only; the model does not use it.
          </p>
          <div className="grid gap-4 sm:grid-cols-2">
            <Table title="Result (1X2)" rows={comparison.rows.filter((r) => r.market === '1x2')} />
            {comparison.rows.some((r) => r.market === 'ou25') && (
              <Table title="Total goals 2.5" rows={comparison.rows.filter((r) => r.market === 'ou25')} />
            )}
          </div>
        </>
      ) : (
        <p className="text-sm text-muted">No pre-match odds are stored for this match yet.</p>
      )}
    </section>
  )
}

/** One line for the fixture card: the market's 1X2 and the model's difference to it. */
export function MarketCompact({ comparison }: { comparison: MarketComparison }) {
  const rows = comparison.rows.filter((r) => r.market === '1x2')
  if (rows.length === 0) return null
  const short: Record<string, string> = { home: 'H', draw: 'D', away: 'A' }
  return (
    <p className="rounded-xl bg-page px-3 py-1.5 text-center text-xs text-muted" aria-label="Market probabilities and model difference">
      <span className="font-semibold uppercase tracking-wide">Market</span>{' '}
      {rows.map((r) => (
        <span key={r.selection} className="ml-2 whitespace-nowrap tabular-nums">
          {short[r.selection]} {pct(r.market_prob)} <span className="font-semibold text-ink">({pts(r.difference)})</span>
        </span>
      ))}
    </p>
  )
}
