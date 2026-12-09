import { pct } from '../lib/format'

const SIZE = 6 // goals 0..5 each side

interface Props {
  /** grid[h][a] = P(home scores h, away scores a), goals 0..10. */
  grid: number[][]
  home: string
  away: string
}

/** Scoreline probabilities for 0-5 goals each side. Darker = more likely; outlined = likeliest. */
export default function ScoreHeatmap({ grid, home, away }: Props) {
  const cells = grid.slice(0, SIZE).map((row) => row.slice(0, SIZE))
  const shown = cells.flat().reduce((a, b) => a + b, 0)
  const max = Math.max(...cells.flat())
  let best = [0, 0]
  cells.forEach((row, h) => row.forEach((p, a) => p === max && (best = [h, a])))

  return (
    <figure>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[19rem] border-separate border-spacing-1 text-center text-[11px] sm:text-sm">
          <caption className="sr-only">
            Probability of each scoreline, {home} goals down the side, {away} goals across the top
          </caption>
          <thead>
            <tr>
              <th className="p-0" />
              <th colSpan={SIZE} scope="colgroup" className="pb-1 text-xs font-semibold text-pink">
                {away} goals
              </th>
            </tr>
            <tr>
              <th scope="col" className="w-8 p-0" />
              {Array.from({ length: SIZE }, (_, a) => (
                <th key={a} scope="col" className="pb-0.5 text-xs font-bold text-muted">
                  {a}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {cells.map((row, h) => (
              <tr key={h}>
                <th scope="row" className="pr-1 text-xs font-bold text-muted">
                  {h}
                </th>
                {row.map((p, a) => {
                  // Light tints only (max alpha 0.5) so dark text keeps AA contrast on every cell.
                  const alpha = 0.05 + 0.45 * (p / max)
                  const isBest = h === best[0] && a === best[1]
                  return (
                    <td
                      key={a}
                      title={`${home} ${h}–${a} ${away}: ${pct(p)}`}
                      style={{ backgroundColor: `rgb(55 0 60 / ${alpha.toFixed(3)})` }}
                      className={`rounded-md px-0.5 py-2 font-semibold tabular-nums text-ink ${
                        isBest ? 'outline outline-2 -outline-offset-2 outline-primary' : ''
                      }`}
                    >
                      {pct(p)}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <figcaption className="mt-2 text-xs text-muted">
        Rows: {home} goals · columns: {away} goals · outlined cell is the likeliest score ({best[0]}–
        {best[1]}). Scorelines beyond 5 goals for either side hold the other {pct(1 - shown)}.
      </figcaption>
    </figure>
  )
}
