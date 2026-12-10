import { useQuery } from '@tanstack/react-query'
import { getUnderstatStatus } from '../api/client'

/** Whether the daily check has seen Understat's xG endpoint working (no request to Understat is made). */
export function useUnderstatStatus() {
  return useQuery({ queryKey: ['understat-status'], queryFn: ({ signal }) => getUnderstatStatus(signal) })
}
