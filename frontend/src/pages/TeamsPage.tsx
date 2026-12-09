import { Link } from 'react-router-dom'
import LeagueTable from '../components/LeagueTable'
import QueryState from '../components/QueryState'
import SeasonPicker from '../components/SeasonPicker'
import TeamCrest from '../components/TeamCrest'
import { useSelectedSeason } from '../hooks/useSeasons'
import { useTable } from '../hooks/useTable'
import { useTeams } from '../hooks/useTeams'

export default function TeamsPage() {
  const { seasons, season, setSeason } = useSelectedSeason()
  const teams = useTeams(season)
  const table = useTable(season)

  return (
    <section className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-3xl text-primary">Teams</h2>
        {seasons.data && (
          <SeasonPicker seasons={seasons.data} value={season} onChange={setSeason} />
        )}
      </div>

      <QueryState isPending={seasons.isPending} error={seasons.error}>
        <div>
          <h3 className="mb-2 text-lg text-primary">League table</h3>
          <QueryState isPending={table.isPending} error={table.error}>
            {table.data && <LeagueTable rows={table.data} />}
          </QueryState>
        </div>

        <div>
          <h3 className="mb-2 text-lg text-primary">
            Teams in {season?.replace('-', '/')}
            {teams.data && <span className="font-medium text-muted"> ({teams.data.length})</span>}
          </h3>
          <QueryState isPending={teams.isPending} error={teams.error}>
            <ul className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
              {teams.data?.map((t) => (
                <li key={t.id}>
                  <Link
                    to={`/results?season=${season}&team=${t.id}`}
                    className="flex items-center gap-3 rounded-2xl bg-white p-3 shadow-card transition-shadow hover:shadow-md"
                  >
                    <TeamCrest name={t.name} shortName={t.short_name} crestUrl={t.crest_url} size="md" />
                    <span className="min-w-0 flex-1 text-sm font-semibold">{t.name}</span>
                    <span className="text-xs font-semibold text-muted">{t.short_name}</span>
                  </Link>
                </li>
              ))}
            </ul>
          </QueryState>
        </div>
      </QueryState>
    </section>
  )
}
