import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  getLatestBacktest,
  getMatchContext,
  getLiveRecord,
  getPredictionDetail,
  getPredictionHistory,
  getUpcomingPredictions,
  refreshPredictions,
} from '../api/client'
import type { HoldoutMetrics, Season, TuningMetrics } from '../api/types'

export function useUpcomingPredictions(days = 14) {
  return useQuery({
    queryKey: ['predictions', 'upcoming', days],
    queryFn: ({ signal }) => getUpcomingPredictions(days, signal),
  })
}

export function usePredictionDetail(matchId: number) {
  return useQuery({
    queryKey: ['predictions', 'detail', matchId],
    queryFn: ({ signal }) => getPredictionDetail(matchId, signal),
    enabled: Number.isInteger(matchId) && matchId > 0,
    retry: false, // a 404 means "never predicted before kick-off"; retrying will not change that
  })
}

export function usePredictionHistory(season: Season | undefined) {
  return useQuery({
    queryKey: ['predictions', 'history', season ?? 'all'],
    queryFn: ({ signal }) => getPredictionHistory(season, signal),
  })
}

export function useLiveRecord() {
  return useQuery({
    queryKey: ['predictions', 'live-record'],
    queryFn: ({ signal }) => getLiveRecord(signal),
  })
}

/** POST /api/predictions/refresh, then refetch everything that depends on predictions. */
export function useRefreshPredictions() {
  const queryClient = useQueryClient()
  return useMutation({
    mutationFn: refreshPredictions,
    onSuccess: () => queryClient.invalidateQueries({ queryKey: ['predictions'] }),
  })
}

export function useHoldoutBacktest() {
  return useQuery({
    queryKey: ['backtest', 'holdout'],
    queryFn: ({ signal }) => getLatestBacktest<HoldoutMetrics>('holdout', signal),
  })
}

export function useTuningBacktest() {
  return useQuery({
    queryKey: ['backtest', 'tuning'],
    queryFn: ({ signal }) => getLatestBacktest<TuningMetrics>('tuning', signal),
  })
}

export function useMatchContext(matchId: number) {
  return useQuery({
    queryKey: ['matches', 'context', matchId],
    queryFn: ({ signal }) => getMatchContext(matchId, signal),
    enabled: Number.isInteger(matchId) && matchId > 0,
  })
}
