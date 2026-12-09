import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { getUpcomingFixtures, syncFixtures } from '../api/client'

export function useUpcomingFixtures(days = 14) {
  return useQuery({
    queryKey: ['fixtures', 'upcoming', days],
    queryFn: ({ signal }) => getUpcomingFixtures(days, signal),
  })
}

/** Pull the latest fixtures/results from football-data.org, then refetch everything. */
export function useSyncFixtures() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: () => syncFixtures(true),
    onSuccess: () => queryClient.invalidateQueries(),
  })
}
