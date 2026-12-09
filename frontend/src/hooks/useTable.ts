import { useQuery } from '@tanstack/react-query'
import { getTable } from '../api/client'
import type { Season } from '../api/types'

export function useTable(season: Season | undefined) {
  return useQuery({
    queryKey: ['table', season],
    queryFn: ({ signal }) => getTable(season!, signal),
    enabled: season !== undefined,
  })
}
