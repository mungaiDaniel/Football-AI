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

/** A decimal-odds price with its probability; fair_odds is null for a 0% outcome. */
export interface Price {
  probability: number
  fair_odds: number | null
}

export interface PredictionSummary {
  prediction_id: number
  model_run_id: number
  predicted_at: string
  exp_home_goals: number
  exp_away_goals: number
  result_1x2: { home: Price; draw: Price; away: Price }
  over_under_25: { line: number; over: Price; under: Price }
  btts: { yes: Price; no: Price }
  top_scores: { score: string; probability: number }[]
}

export interface UpcomingPrediction {
  fixture: Fixture
  /** null until a refresh has covered this fixture. */
  prediction: PredictionSummary | null
  /** Model v margin-free market; null without pre-match odds. */
  market: MarketComparison | null
}

export interface MatchBrief {
  id: number
  season: Season
  date: string
  kickoff_utc: string | null
  status: 'scheduled' | 'finished' | string
  home_team: string
  home_short_name: string | null
  home_crest_url: string | null
  away_team: string
  away_short_name: string | null
  away_crest_url: string | null
  home_goals: number | null
  away_goals: number | null
}

export interface MarketLine {
  selection: string
  line: number | null
  probability: number
  fair_odds: number | null
}

export interface BookOdds {
  bookmaker: 'avg' | 'max' | 'b365' | 'pinnacle' | string
  market: '1x2' | 'ou25' | 'ah' | string
  timing: 'pre' | 'closing' | string
  line: number | null
  price_1: number | null
  price_x: number | null
  price_2: number | null
}

export interface PredictionDetail {
  match: MatchBrief
  comparison: MarketComparison | null
  prediction_id: number
  model_run_id: number
  predicted_at: string
  trained_up_to: string | null
  xi: number | null
  exp_home_goals: number
  exp_away_goals: number
  ht_exp_home_goals: number | null
  ht_exp_away_goals: number | null
  /** score_grid[h][a] = P(home h, away a), goals 0..10. */
  score_grid: number[][]
  markets: Record<string, MarketLine[]>
  odds: BookOdds[]
}

export interface RefreshReport {
  created: boolean
  model_run_id: number
  fixtures_predicted: number
  market_rows: number
  n_matches: number
  trained_up_to: string | null
  xi: number
  message: string
}

export interface HistoryRow {
  match: MatchBrief
  prediction_id: number
  predicted_at: string
  exp_home_goals: number
  exp_away_goals: number
  result_1x2: { home: Price; draw: Price; away: Price }
  outcome: 'home' | 'draw' | 'away'
  rps_model: number
  rps_market: number | null
}

export interface LiveSeriesPoint {
  date: string
  matches: number
  model_rps: number
  market_rps: number
}

export interface LiveRecord {
  started: string | null
  first_match_scored: string | null
  predictions_made: number
  pending: number
  matches_scored: number
  matches_with_market: number
  model_rps_all: number | null
  model_rps: number | null
  market_rps: number | null
  /** model minus market; negative means the model is better. */
  rps_diff: number | null
  rps_diff_se: number | null
  series: LiveSeriesPoint[]
  note: string
  /** The challenger model's own record, from its own start date (only on the top-level record). */
  challenger?: LiveRecord | null
  versus?: VersusRecord | null
}

/** Challenger against the live model, on matches both predicted before kick-off. */
export interface VersusRecord {
  matches: number
  live_rps: number | null
  challenger_rps: number | null
  /** challenger minus live; negative means the challenger is better. */
  rps_diff: number | null
  rps_diff_se: number | null
  note: string
}

/** Scores for one forecaster on the 1X2 market. */
export interface ForecastScores {
  n: number
  rps: number
  brier: number
  log_loss: number
  accuracy: number
  rps_se: number
}

export interface CalibrationBin {
  n: number
  low: number
  high: number
  observed: number
  mean_forecast: number
}

export interface BetSummary {
  roi: number
  bets: number
  profit: number
  roi_se: number
  avg_odds: number
  win_rate: number
}

export interface TwoWayScore {
  n: number
  model_log_loss: number
  market_log_loss: number
}

/** metrics of a stored hold-out backtest run (the fields the page uses). */
export interface HoldoutMetrics {
  n_matches: number
  first_date: string
  last_date: string
  benchmark: string
  verdict: {
    label: 'PASS' | 'FAIL' | string
    passed: boolean
    min_bets: number
    enough_bets: boolean
    roi_positive: boolean
    rps_beats_market: boolean
    rule_bets_book: string
    rule_bets_threshold: number
  }
  vs_market_1x2: {
    model: ForecastScores
    market: ForecastScores
    rps_diff: number
    rps_diff_se: number
    closing_share: number
    calibration_model: CalibrationBin[]
    calibration_market: CalibrationBin[]
  }
  ou25: TwoWayScore
  ah_main_line: TwoWayScore
  by_season: { season: string; n: number; model_rps: number; market_rps: number }[]
  bets: Record<
    string,
    {
      book: string
      thresholds: Record<string, BetSummary & { by_market: Record<string, BetSummary> }>
      /** [date, cumulative profit in units, bets so far] */
      profit_curve: [string, number, number][]
    }
  >
}

export interface TuningMetrics {
  best_xi: number
  n_matches: number
  table: { xi: number; rps: number; brier: number; accuracy: number; log_loss: number }[]
}

export interface BacktestRun<M> {
  id: number
  kind: string
  created_at: string
  trained_up_to: string | null
  params: Record<string, unknown>
  metrics: M | null
}

export interface BacktestLatest<M> {
  running: boolean
  progress: string | null
  error: string | null
  run: BacktestRun<M> | null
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

export interface UnavailablePlayer {
  player_id: number
  name: string
  position: string
  /** i injured, d doubtful, s suspended */
  status: 'i' | 'd' | 's' | string
  status_label: string
  chance_this_round: number | null
  chance_next_round: number | null
  news: string
  news_added: string | null
  taken_at: string
}

export interface Headline {
  title: string
  url: string
  published: string
}

export interface TeamContext {
  team_id: number
  team: string
  unavailable: UnavailablePlayer[]
  availability_as_of: string | null
  headlines: Headline[]
}

/** Background for the match page. Not an input to any prediction. */
export interface MatchContext {
  match_id: number
  home: TeamContext
  away: TeamContext
  headlines_available: boolean
}

export interface InjuredPlayer {
  player_id: number
  name: string
  position: string
  /** i injured, d doubtful, s suspended */
  status: 'i' | 'd' | 's' | string
  status_label: string
  chance_this_round: number | null
  chance_next_round: number | null
  news: string
  news_added: string | null
  last_change_at: string
  status_changed_at: string | null
  /** Entered this status within the last 48 hours. */
  recently_changed: boolean
}

export interface ClubInjuries {
  team_id: number
  team: string
  short_name: string | null
  crest_url: string | null
  players: InjuredPlayer[]
}

export interface SnapshotStatus {
  /** False when the latest FPL download failed. */
  ok: boolean
  last_success: string | null
  last_attempt: string | null
  error: string | null
}

export interface InjuriesNews {
  as_of: string | null
  highlight_hours: number
  clubs: ClubInjuries[]
  snapshot: SnapshotStatus
}

export interface NewsArticle {
  team_id: number
  team: string
  short_name: string | null
  crest_url: string | null
  title: string
  url: string
  published: string
}

export interface HeadlinesNews {
  latest_fetch: string | null
  articles: NewsArticle[]
}

export interface ComparisonRow {
  /** 1x2 | ou25 */
  market: string
  /** home | draw | away | over | under */
  selection: string
  model_prob: number
  /** Margin-free, from the latest pre-match average price. */
  market_prob: number
  /** model_prob - market_prob */
  difference: number
}

export interface MarketComparison {
  source: string
  margin_1x2: number | null
  rows: ComparisonRow[]
}

export interface PaperBet {
  id: number
  match_id: number
  date: string
  home_team: string
  away_team: string
  model: string
  market: string
  selection: string
  model_prob: number
  odds_taken: number
  odds_bookmaker: string
  placed_at: string
  status: 'open' | 'settled' | string
  won: boolean | null
  profit: number | null
  closing_odds: number | null
  clv: number | null
}

export interface PaperSummary {
  model: string
  label: string
  bets: number
  settled: number
  open: number
  profit: number
  roi: number | null
  avg_clv: number | null
  clv_se: number | null
  clv_bets: number
  verdict: string
  profit_series: number[]
}

export interface PaperBets {
  rule: string
  summaries: PaperSummary[]
  bets: PaperBet[]
}

export interface UnderstatStatus {
  /** The daily check has seen JSON from Understat's xG endpoint. */
  available: boolean
  checked_on: string | null
}
