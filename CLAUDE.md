# Football AI â€” project brief

Premier League match-prediction and analysis app. Research tool only: it must NEVER place bets
or connect to a betting account. Runs locally, single user, no login.

## Stack
- Database: PostgreSQL 16 installed locally (not Docker). DATABASE_URL in backend/.env:
  postgresql+psycopg://football:<password>@localhost:5432/football_ai
- backend/: Python 3.11+, FastAPI, Uvicorn, Pydantic v2, pydantic-settings, SQLAlchemy 2.0,
  psycopg[binary] 3, Alembic, httpx, pandas, numpy, scipy, penaltyblog, pytest
- frontend/: React 18 + Vite + TypeScript, React Router, TanStack Query, Recharts, Tailwind CSS

## Folder structure
backend/
  .env.example, requirements.txt, alembic.ini, alembic/, data/ (git-ignored), scripts/, tests/
  app/
    main.py            FastAPI app, CORS for http://localhost:5173, routers under /api
    core/config.py     Settings (pydantic-settings): DATABASE_URL, FOOTBALL_DATA_API_KEY,
                       SEASONS_START=2005, DC_TIME_DECAY_XI=0.002 (tuned), MAX_GOALS=10, DATA_DIR
    core/database.py   engine, SessionLocal, Base, get_db dependency
    models/            SQLAlchemy tables (one file each)
    schemas/           Pydantic request/response models
    routes/            thin routers: parse input -> call controller -> return schema
    controllers/       business logic: team, match, fixture, prediction, backtest
    services/          external data: footballdata_csv.py, footballdata_api.py, team_names.py
    ml/                prediction code (NOT models/): features.py, dixon_coles.py, markets.py,
                       elo.py, odds.py, evaluation.py, backtest.py
frontend/
  vite.config.ts (proxy /api -> http://localhost:8000), src/{api,hooks,components,pages}

## Rules
- Routes never touch the DB or ML code directly; controllers do.
- No future data: any model used to predict a match is fitted only on matches before it.
- Ask before adding dependencies not listed here. Never commit .env or data/.
- Small typed functions; docstrings in ml/ and controllers/; tests for every ml/ module.

## Data model
- Team: id, name (unique, canonical), short_name, aliases (JSONB)
- Match: id, season ("2025-2026"), date, kickoff_utc, home_team_id, away_team_id, status
  ("scheduled" | "finished"), home_goals, away_goals, ht_home_goals, ht_away_goals,
  shots, shots_on_target, corners, fouls, yellow, red (home_/away_ each), referee,
  external_id (football-data.org), source; unique(season, home_team_id, away_team_id)
- Odds: id, match_id, bookmaker ("avg" | "max" | "b365" | "pinnacle"), market ("1x2" | "ou25" |
  "ah"), timing ("pre" | "closing"), line (nullable), price_1, price_x, price_2
- ModelRun: id, model_name, params_json (JSONB), trained_up_to, created_at, metrics_json (JSONB)
- Prediction: id, match_id, model_run_id, exp_home_goals, exp_away_goals, ht_exp_home_goals,
  ht_exp_away_goals, score_grid (JSONB), created_at
- MarketPrice: id, prediction_id, market, selection, line (nullable), probability, fair_odds

## Markets
Full-time grid: 1X2; double chance; draw no bet; total goals O/U 0.5â€“5.5; exact total 0â€“6+;
BTTS; result+BTTS; result+O/U 2.5; team goals O/U 0.5/1.5/2.5; clean sheet; win to nil;
winning margin; Asian handicap âˆ’2.5..+2.5 in 0.25 steps (quarter lines split, pushes refunded);
European handicap âˆ’3..+3; correct score to 5â€“5 + "any other".
Half-time model: HT 1X2, first-half O/U 0.5/1.5, HT/FT (9 outcomes).
Benchmark odds exist only for 1X2, O/U 2.5 and the main Asian handicap.

## Evaluation
Walk-forward by gameweek. Tune on 2005/06â€“2021/22, hold-out 2022/23 onwards.
Compare RPS, log loss and Brier with the closing odds after removing the margin.
An edge exists only if the hold-out RPS beats the market's AND flat-stake value bets at the
closing odds show ROI > 0 over at least 500 bets.

### News feature group (Step 13b) - rule fixed on 2026-12-10
- Usable article: a Guardian football article tagged with the club, not a live blog and not tagged
  tone/minutebyminute or tone/matchreports, published (webPublicationDate; lastModified is ignored)
  before kick-off, and whose text does not give away that match's result (final score within 200
  characters of the opponent's name, or "beat / lost to / drew with <opponent>").
- Rule: the news group is tested only if at least 1 usable article per team exists in the 7 days
  before kick-off for at least 90% of the selection-window matches (2016/17-2019/20).
- Why: the first choice (3 articles per team) gave only 69.1% coverage of the selection window and
  1 article gives 93.4%. It was chosen on 2026-12-10 from coverage alone, before any RPS for this
  rule was seen. It is not to be changed after seeing results.
- Kept fixed: the leak filters, the 8-14 day comparison window ("canary", never selectable), the
  stop if any news variant beats base DC by more than 0.005 RPS, the stop if the 0-7 day window
  beats the canary by more than 0.003 and 2 SE, the forward-selection rule (add only if the gain
  is more than 1 SE) and DC_TIME_DECAY_XI = 0.002. Validation (2020/21-2021/22) is scored only if
  a news group is chosen and no leak stop fires; promotion needs a validation gain of more than
  1 SE over base.
- Result (2026-12-10, selection 2016/17-2019/20, coverage 93.4%): news alone 0.1950 RPS vs base DC
  0.1919 (gain -0.0032 +/- 0.0012); the 8-14 day comparison window 0.1984 (gain -0.0065). No news
  group chosen (forward selection kept base DC), validation not scored. The window-vs-canary stop
  tripped narrowly (+0.0034, bar 0.0032) although neither window helped. **news: not promoted.**
  The Guardian headlines stay on the match page as context only.
