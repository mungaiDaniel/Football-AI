"""Bring everything up to date: fixtures, results and odds, then predictions.

Run from backend/:   python -m scripts.refresh [--skip-sync] [--skip-csv] [--force]

0. snapshot player availability from FPL (one request, cached an hour)
1. sync fixtures and results from football-data.org (needs FOOTBALL_DATA_API_KEY)
2. re-download and re-ingest the current season's football-data.co.uk CSV (results + closing odds)
3. refresh predictions for the next 14 days (new ModelRun; stored predictions are never changed),
   from the live model (dc_live, shown in the app) and the challenger (dc_sot_live, stored and scored only)
4. print the live record so far

A failing step is reported and the rest still run; the exit code is 1 if any step failed.
"""

import argparse

from app.controllers import challenger_controller, fixture_controller, ingest_controller, prediction_controller
from app.ml.challenger import ChallengerError
from app.core import config_guard
from app.core.config import settings
from app.core.database import SessionLocal
from scripts import snapshot_availability
from app.services import guardian_api
from app.services.footballdata_api import FootballDataApiError, FootballDataClient, MissingApiKeyError


def guardian_clubs(db) -> list[str]:
    """Clubs that play in the newest season we hold."""
    from sqlalchemy import select, union

    from app.models import Match, Team

    season = db.scalar(select(Match.season).order_by(Match.season.desc()).limit(1))
    ids = union(select(Match.home_team_id).where(Match.season == season), select(Match.away_team_id).where(Match.season == season))
    return list(db.scalars(select(Team.name).where(Team.id.in_(ids))))


def _step(title: str) -> None:
    print(f"\n== {title}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-sync", action="store_true", help="skip the football-data.org fixture sync")
    parser.add_argument("--skip-csv", action="store_true", help="skip the CSV re-ingest")
    parser.add_argument("--force", action="store_true", help="make a new prediction run even if nothing changed")
    args = parser.parse_args()
    with SessionLocal() as db:
        try:
            config_guard.check_xi(db)
        except config_guard.ConfigMismatch as exc:
            print(f"REFUSING TO RUN: {exc}")
            return 3
    failures = 0

    _step("0/3 Player availability (FPL)")
    try:
        if not snapshot_availability.run():
            failures += 1
    except Exception as exc:  # availability must never stop the refresh
        failures += 1
        print(f"  FAILED: {type(exc).__name__}: {exc}")

    if settings.GUARDIAN_API_KEY:
        _step("0b/3 Recent Guardian headlines (context for the match page)")
        try:
            with SessionLocal() as db:
                clubs = [t for t in guardian_clubs(db) if t in guardian_api.TAGS]
            client = guardian_api.GuardianClient()
            units = guardian_api.refresh_recent(client, clubs)
            print(f"  {units} club-months refreshed ({client.calls} API calls)")
        except Exception as exc:  # headlines are optional context; never stop the refresh
            print(f"  skipped: {type(exc).__name__}: {exc}")

    if not args.skip_sync:
        _step("1/3 Fixtures and results (football-data.org)")
        with SessionLocal() as db:
            try:
                r = fixture_controller.sync_current_season(db, FootballDataClient(), refresh=True)
                print(f"  {r.season}: {r.fetched} fetched, {r.inserted} new, {r.scores_filled} scores filled, "
                      f"{r.rescheduled} rescheduled, {r.crests_updated} crests")
            except fixture_controller.UnmatchedTeamsError as exc:
                failures += 1
                print(f"  FAILED, nothing written. Unmatched team names: {exc.names}")
            except (MissingApiKeyError, FootballDataApiError) as exc:
                failures += 1
                print(f"  FAILED: {exc}")

    if not args.skip_csv:
        _step("2/3 Current-season CSV (football-data.co.uk)")
        with SessionLocal() as db:
            try:
                report = ingest_controller.ingest_current_season(db, settings.DATA_DIR)
            except Exception as exc:  # network or parse problems must not stop the predictions
                db.rollback()
                failures += 1
                print(f"  FAILED: {type(exc).__name__}: {exc}")
            else:
                if report is None:
                    print("  not available upstream and nothing cached")
                else:
                    odds = sum(report.odds_by_key.values())
                    print(f"  {report.season}: {report.matches} matches, {odds} odds rows, "
                          f"{len(report.skipped)} rows skipped")

    _step("3/3 Predictions")
    with SessionLocal() as db:
        try:
            p = prediction_controller.refresh_predictions(db, force=args.force)
            print(f"  {p.message} (run {p.model_run_id}, xi={p.xi}, fitted on {p.n_matches} matches up to "
                  f"{p.trained_up_to}; {p.market_rows} market rows)")
        except prediction_controller.PredictionError as exc:
            failures += 1
            print(f"  FAILED: {exc}")

    _step("3b/3 Challenger predictions (dc_sot_live)")
    with SessionLocal() as db:
        try:
            c = challenger_controller.refresh_challenger(db, force=args.force)
            print(f"  {c.message} (run {c.model_run_id}, trained on {c.n_matches} matches)")
        except (challenger_controller.ChallengerUnavailable, ChallengerError) as exc:
            print(f"  skipped: {exc}")  # the live model is unaffected
        except Exception as exc:  # the challenger must never stop the refresh
            db.rollback()
            failures += 1
            print(f"  FAILED: {type(exc).__name__}: {exc}")
        record = prediction_controller.live_record(db)

    _step("Live record (out-of-sample, predictions stored before kickoff)")
    print(f"  started {record.started or 'n/a'}; {record.predictions_made} fixtures predicted, "
          f"{record.pending} still to play, {record.matches_scored} scored")
    if record.matches_with_market:
        print(f"  on {record.matches_with_market} matches with closing odds: model RPS {record.model_rps:.4f} "
              f"vs market {record.market_rps:.4f} (diff {record.rps_diff:+.4f} +/- {record.rps_diff_se:.4f})")
    else:
        print("  no scored matches with closing odds yet")
    ch = record.challenger
    if ch is not None and ch.predictions_made:
        print(f"  challenger (dc_sot_live): started {ch.started}; {ch.predictions_made} fixtures predicted, "
              f"{ch.matches_scored} scored")
        if record.versus and record.versus.matches:
            v = record.versus
            print(f"  challenger vs live on {v.matches} shared matches: RPS diff {v.rps_diff:+.4f} +/- {v.rps_diff_se:.4f}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
