import type {
  Competition,
  Fixture,
  BacktestLatest,
  HealthResponse,
  HeadlinesNews,
  HistoryRow,
  InjuriesNews,
  LiveRecord,
  Match,
  MatchContext,
  PaperBets,
  PredictionDetail,
  RefreshReport,
  Season,
  SyncReport,
  TableRow,
  UnderstatStatus,
  Team,
  UpcomingPrediction,
} from './types'

export class ApiError extends Error {
  readonly status: number

  constructor(status: number, message: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

type Params = Record<string, string | number | boolean | undefined>

function withQuery(path: string, params?: Params): string {
  const query = new URLSearchParams()
  for (const [key, value] of Object.entries(params ?? {})) {
    if (value !== undefined && value !== '') query.set(key, String(value))
  }
  const qs = query.toString()
  return qs ? `${path}?${qs}` : path
}

async function request<T>(
  method: 'GET' | 'POST',
  path: string,
  params?: Params,
  signal?: AbortSignal,
): Promise<T> {
  const res = await fetch(`/api${withQuery(path, params)}`, {
    method,
    headers: { Accept: 'application/json' },
    signal,
  })
  if (!res.ok) {
    let detail = res.statusText || 'Request failed'
    try {
      const body = (await res.json()) as { detail?: unknown }
      if (typeof body.detail === 'string') detail = body.detail
    } catch {
      // body was not JSON; keep the status text
    }
    throw new ApiError(res.status, `${res.status} ${detail}`)
  }
  return (await res.json()) as T
}

/** GET JSON from the backend (proxied under /api); throws ApiError on non-2xx. */
export const apiGet = <T>(path: string, params?: Params, signal?: AbortSignal) =>
  request<T>('GET', path, params, signal)

export const getHealth = (signal?: AbortSignal) =>
  apiGet<HealthResponse>('/health', undefined, signal)

export const getSeasons = (signal?: AbortSignal) => apiGet<Season[]>('/seasons', undefined, signal)

export const getCompetition = (signal?: AbortSignal) =>
  apiGet<Competition>('/competition', undefined, signal)

export const getTeams = (season: Season, signal?: AbortSignal) =>
  apiGet<Team[]>('/teams', { season }, signal)

export const getMatches = (
  params: { season?: Season; team?: number; limit?: number },
  signal?: AbortSignal,
) => apiGet<Match[]>('/matches', params, signal)

export const getTable = (season: Season, signal?: AbortSignal) =>
  apiGet<TableRow[]>('/table', { season }, signal)

export const getUpcomingFixtures = (days: number, signal?: AbortSignal) =>
  apiGet<Fixture[]>('/fixtures/upcoming', { days }, signal)

export const syncFixtures = (refresh: boolean) =>
  request<SyncReport>('POST', '/fixtures/sync', { refresh })

export const getUpcomingPredictions = (days: number, signal?: AbortSignal) =>
  apiGet<UpcomingPrediction[]>('/predictions/upcoming', { days }, signal)

export const getPredictionDetail = (matchId: number, signal?: AbortSignal) =>
  apiGet<PredictionDetail>(`/predictions/${matchId}`, undefined, signal)

export const getPredictionHistory = (season: Season | undefined, signal?: AbortSignal) =>
  apiGet<HistoryRow[]>('/predictions/history', { season }, signal)

export const getLiveRecord = (signal?: AbortSignal) =>
  apiGet<LiveRecord>('/predictions/live-record', undefined, signal)

/** Fits the models on every finished match; can take a while. */
export const refreshPredictions = () => request<RefreshReport>('POST', '/predictions/refresh')

export const getLatestBacktest = <M>(kind: 'holdout' | 'tuning', signal?: AbortSignal) =>
  apiGet<BacktestLatest<M>>('/backtests/latest', { kind }, signal)

export const getMatchContext = (matchId: number, signal?: AbortSignal) =>
  apiGet<MatchContext>(`/matches/${matchId}/context`, undefined, signal)

export const getInjuriesNews = (signal?: AbortSignal) =>
  apiGet<InjuriesNews>('/news/injuries', undefined, signal)

export const getHeadlinesNews = (teamId: number | undefined, signal?: AbortSignal) =>
  apiGet<HeadlinesNews>('/news/headlines', { team_id: teamId }, signal)

export const getPaperBets = (signal?: AbortSignal) => apiGet<PaperBets>('/paper-bets', undefined, signal)

export const getUnderstatStatus = (signal?: AbortSignal) =>
  apiGet<UnderstatStatus>('/understat/status', undefined, signal)
