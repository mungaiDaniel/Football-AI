import { useQuery } from '@tanstack/react-query'
import { getHeadlinesNews, getInjuriesNews } from '../api/client'

export function useInjuriesNews() {
  return useQuery({ queryKey: ['news', 'injuries'], queryFn: ({ signal }) => getInjuriesNews(signal) })
}

export function useHeadlinesNews(teamId: number | undefined) {
  return useQuery({
    queryKey: ['news', 'headlines', teamId],
    queryFn: ({ signal }) => getHeadlinesNews(teamId, signal),
  })
}
