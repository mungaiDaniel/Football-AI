import { useSearchParams } from 'react-router-dom'
import MatchList from '../components/MatchList'
import PredictionResults from '../components/PredictionResults'
import QueryState from '../components/QueryState'
import SeasonPicker from '../components/SeasonPicker'
import { useMatches } from '../hooks/useMatches'
import { useSelectedSeason } from '../hooks/useSeasons'
import { useTeams } from '../hooks/useTeams'

export default function ResultsPage() {
  const { seasons, season, setSeason } = useSelectedSeason()
  const [params, setParams] = useSearchParams()
  const teams = useTeams(season)

  const teamParam = Number(params.get('team'))
  const teamId =
    teamParam && teams.data?.some((t) => t.id === teamParam) ? teamParam : undefined

  const matches = useMatches(season, teamId)

  const setTeam = (value: string) => {
    setParams(
      (prev) => {
        const p = new URLSearchParams(prev)
        if (value) p.set('team', value)
        else p.delete('team')
        return p
      },
      { replace: true },
    )
  }

  return (
    <section className="space-y-4">
      <h2 className="text-3xl text-primary">Results</h2>
      <PredictionResults />
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h3 className="text-xl text-primary">All results</h3>
        <div className="flex flex-wrap items-center gap-4">
          {seasons.data && (
            <SeasonPicker seasons={seasons.data} value={season} onChange={setSeason} />
          )}
          <label className="flex items-center gap-2 text-sm font-semibold text-primary">
            Team
            <select
              value={teamId ?? ''}
              onChange={(e) => setTeam(e.target.value)}
              disabled={!teams.data}
              className="rounded-xl border border-primary/60 bg-white px-3 py-1.5 text-sm font-medium text-ink shadow-card"
            >
              <option value="">All teams</option>
              {teams.data?.map((t) => (
                <option key={t.id} value={t.id}>
                  {t.name}
                </option>
              ))}
            </select>
          </label>
        </div>
      </div>

      <QueryState isPending={seasons.isPending || matches.isPending} error={seasons.error ?? matches.error}>
        {matches.data && (
          <>
            <p className="text-sm text-muted">
              {matches.data.length} results · odds are closing 1 / X / 2
            </p>
            <MatchList matches={matches.data} />
          </>
        )}
      </QueryState>
    </section>
  )
}

