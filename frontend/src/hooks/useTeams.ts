import { useQuery } from '@tanstack/react-query'
import { getTeams } from '../api/client'
import type { Season } from '../api/types'

export function useTeams(season: Season | undefined) {
  return useQuery({
    queryKey: ['teams', season],
    queryFn: ({ signal }) => getTeams(season!, signal),
    enabled: season !== undefined,
  })
}
