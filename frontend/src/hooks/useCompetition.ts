import { useQuery } from '@tanstack/react-query'
import { getCompetition } from '../api/client'

export function useCompetition() {
  return useQuery({
    queryKey: ['competition'],
    queryFn: ({ signal }) => getCompetition(signal),
    staleTime: 60 * 60_000,
  })
}
