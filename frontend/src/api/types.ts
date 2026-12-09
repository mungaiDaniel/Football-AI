/** Response of GET /api/health. `message` is present only when db is "error". */
export interface HealthResponse {
  status: 'ok'
  db: 'ok' | 'error'
  message?: string
}

/** Season label as stored by the backend, e.g. "2025-2026". */
export type Season = string

/** Response of GET /api/competition. emblem_url is null until a fixture sync has run. */
export interface Competition {
  name: string
  code: string
  emblem_url: string | null
  current_season: Season
}

export interface Team {
  id: number
  name: string
  short_name: string | null
  /** Image URL from football-data.org; null for clubs the API does not know. */
  crest_url: string | null
}

export interface ClosingOdds1x2 {
  bookmaker: string
  home: number
  draw: number
  away: number
}

export interface Match {
  id: number
  season: Season
  date: string // ISO date, YYYY-MM-DD
  kickoff_utc: string | null
  home_team_id: number
  home_team: string
  home_short_name: string | null
  home_crest_url: string | null
  away_team_id: number
  away_team: string
  away_short_name: string | null
  away_crest_url: string | null
  home_goals: number
  away_goals: number
  closing_odds: ClosingOdds1x2 | null
}

export interface Fixture {
  id: number
  season: Season
  date: string // UK local date, YYYY-MM-DD
  kickoff_utc: string | null
  home_team_id: number
  home_team: string
  home_short_name: string | null
  home_crest_url: string | null
  away_team_id: number
  away_team: string
  away_short_name: string | null
  away_crest_url: string | null
}

export interface SyncReport {
  season: Season
  fetched: number
  inserted: number
  scores_filled: number
  rescheduled: number
  linked: number
  unchanged: number
  crests_updated: number
  skipped: string[]
}

export interface TableRow {
  position: number
  team_id: number
  team: string
  short_name: string | null
  crest_url: string | null
  played: number
  won: number
  drawn: number
  lost: number
  goals_for: number
  goals_against: number
  goal_difference: number
  points: number
}
