"""Sync the current season's fixtures and results from football-data.org.

Run from backend/:   python -m scripts.sync_fixtures [--refresh]
"""

from app.core.tls import use_system_certificates
use_system_certificates()  # trust the Windows certificate store (verification stays on)

import argparse

from app.controllers import fixture_controller
from app.core.database import SessionLocal
from app.services import footballdata_csv as fd_csv
from app.services.footballdata_api import FootballDataApiError, FootballDataClient


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="bypass the 1-hour cache")
    parser.add_argument(
        "--crests-back", type=int, default=0, metavar="N",
        help="also fill missing team crests from the previous N seasons (crests only)",
    )
    args = parser.parse_args()

    with SessionLocal() as db:
        try:
            report = fixture_controller.sync_current_season(
                db, FootballDataClient(), refresh=args.refresh
            )
        except fixture_controller.UnmatchedTeamsError as exc:
            print("SYNC FAILED - nothing was written.")
            print("Unmatched team names:")
            for name in exc.names:
                print(f"  {name!r}")
            print("Add them to app/services/team_names.py and run again.")
            return 1
        except FootballDataApiError as exc:
            print(f"SYNC FAILED: {exc}")
            return 1

        if args.crests_back > 0:
            latest = fd_csv.current_season_start()
            years = [latest - k for k in range(1, args.crests_back + 1)]
            try:
                done = fixture_controller.backfill_crests(
                    db, FootballDataClient(), years, refresh=args.refresh
                )
                print(f"Crest backfill over {done['seasons']} earlier seasons: "
                      f"{done['filled']} teams filled, {done['unmapped_names']} unmapped names")
            except FootballDataApiError as exc:
                print(f"Crest backfill failed (current season already synced): {exc}")

    print(f"Season {report.season}: {report.fetched} matches from the API")
    print(f"  inserted:      {report.inserted}")
    print(f"  scores filled: {report.scores_filled}")
    print(f"  rescheduled:   {report.rescheduled}")
    print(f"  linked ids:    {report.linked}")
    print(f"  unchanged:     {report.unchanged}")
    print(f"  crests saved:  {report.crests_updated}")
    print(f"  skipped:       {len(report.skipped)}")
    for line in report.skipped:
        print(f"    {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
