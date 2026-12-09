import { useQuery } from '@tanstack/react-query'
import { useSearchParams } from 'react-router-dom'
import { getSeasons } from '../api/client'
import type { Season } from '../api/types'

export function useSeasons() {
  return useQuery({
    queryKey: ['seasons'],
    queryFn: ({ signal }) => getSeasons(signal),
    staleTime: 5 * 60_000,
  })
}

/**
 * The selected season, kept in the URL (?season=) so it survives navigation and reloads.
 * Falls back to the newest season until one is chosen.
 */
export function useSelectedSeason() {
  const seasons = useSeasons()
  const [params, setParams] = useSearchParams()

  const fromUrl = params.get('season')
  const season: Season | undefined =
    fromUrl && seasons.data?.includes(fromUrl) ? fromUrl : seasons.data?.[0]

  const setSeason = (next: Season) => {
    setParams(
      (prev) => {
        const p = new URLSearchParams(prev)
        p.set('season', next)
        p.delete('team') // a team may not exist in the new season
        return p
      },
      { replace: true },
    )
  }

  return { seasons, season, setSeason }
}
