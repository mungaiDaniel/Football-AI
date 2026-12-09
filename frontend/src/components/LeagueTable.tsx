import type { TableRow } from '../api/types'
import TeamCrest from './TeamCrest'

/** Zones for a 20-team league: 1-4 Champions League places, 18-20 relegation. */
function zone(position: number): 'top4' | 'relegation' | null {
  if (position <= 4) return 'top4'
  if (position >= 18) return 'relegation'
  return null
}

const EDGE = {
  top4: 'border-l-cyan',
  relegation: 'border-l-pink',
  none: 'border-l-transparent',
} as const

export default function LeagueTable({ rows }: { rows: TableRow[] }) {
  const th = 'px-2 py-2.5 text-right font-semibold'
  const td = 'px-2 py-2 text-right tabular-nums'
  const twenty = rows.length >= 20

  return (
    <div>
      <div className="overflow-hidden rounded-2xl bg-white shadow-card">
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <caption className="sr-only">League table</caption>
            <thead className="bg-primary text-xs uppercase tracking-wide text-white">
              <tr>
                <th scope="col" className="w-10 py-2.5 pl-3 pr-1 text-right font-semibold">
                  #
                </th>
                <th scope="col" className="px-2 py-2.5 text-left font-semibold">
                  Team
                </th>
                <th scope="col" className={th}>P</th>
                <th scope="col" className={`${th} hidden sm:table-cell`}>W</th>
                <th scope="col" className={`${th} hidden sm:table-cell`}>D</th>
                <th scope="col" className={`${th} hidden sm:table-cell`}>L</th>
                <th scope="col" className={`${th} hidden sm:table-cell`}>GF</th>
                <th scope="col" className={`${th} hidden sm:table-cell`}>GA</th>
                <th scope="col" className={th}>GD</th>
                <th scope="col" className={`${th} pr-3`}>Pts</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-primary/10">
              {rows.map((r) => {
                const z = twenty ? zone(r.position) : null
                return (
                  <tr key={r.team_id} className="hover:bg-page">
                    <td
                      className={`border-l-4 py-2 pl-2 pr-1 text-right tabular-nums text-muted ${
                        EDGE[z ?? 'none']
                      }`}
                    >
                      {r.position}
                      {z === 'top4' && <span className="sr-only"> (top four)</span>}
                      {z === 'relegation' && <span className="sr-only"> (relegation zone)</span>}
                    </td>
                    <td className="px-2 py-2">
                      <span className="flex items-center gap-2.5 font-semibold">
                        <TeamCrest name={r.team} shortName={r.short_name} crestUrl={r.crest_url} size="sm" />
                        {r.team}
                      </span>
                    </td>
                    <td className={td}>{r.played}</td>
                    <td className={`${td} hidden sm:table-cell`}>{r.won}</td>
                    <td className={`${td} hidden sm:table-cell`}>{r.drawn}</td>
                    <td className={`${td} hidden sm:table-cell`}>{r.lost}</td>
                    <td className={`${td} hidden sm:table-cell`}>{r.goals_for}</td>
                    <td className={`${td} hidden sm:table-cell`}>{r.goals_against}</td>
                    <td className={td}>
                      {r.goal_difference > 0 ? `+${r.goal_difference}` : r.goal_difference}
                    </td>
                    <td className={`${td} pr-3 font-extrabold text-primary`}>{r.points}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </div>
      {twenty && (
        <p className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-xs text-muted">
          <span className="flex items-center gap-1.5">
            <span className="h-3 w-1 rounded-sm bg-cyan" aria-hidden /> Top four
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-3 w-1 rounded-sm bg-pink" aria-hidden /> Relegation zone
          </span>
        </p>
      )}
    </div>
  )
}

