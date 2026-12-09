import { useQuery } from '@tanstack/react-query'
import { getMatches } from '../api/client'
import type { Season } from '../api/types'

export function useMatches(season: Season | undefined, team?: number) {
  return useQuery({
    queryKey: ['matches', season, team ?? null],
    queryFn: ({ signal }) => getMatches({ season, team }, signal),
    enabled: season !== undefined,
  })
}
