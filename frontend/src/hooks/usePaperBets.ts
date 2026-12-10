import { useQuery } from '@tanstack/react-query'
import { getPaperBets } from '../api/client'

export function usePaperBets() {
  return useQuery({ queryKey: ['paper-bets'], queryFn: ({ signal }) => getPaperBets(signal) })
}
