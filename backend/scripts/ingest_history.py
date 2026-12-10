"""Load Premier League history from football-data.co.uk into the database.

Run from backend/:   python -m scripts.ingest_history [--from 2005] [--force]
"""

from app.core.tls import use_system_certificates
use_system_certificates()  # trust the Windows certificate store (verification stays on)

import argparse
import logging
from collections import Counter

from app.controllers import ingest_controller
from app.core.config import settings
from app.core.database import SessionLocal
from app.services import footballdata_csv as fd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="first", type=int, default=settings.SEASONS_START,
                        help="first season start year (default: SEASONS_START)")
    parser.add_argument("--force", action="store_true", help="re-download every season")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    last = fd.current_season_start()
    reports: list[ingest_controller.SeasonReport] = []
    missing: list[str] = []

    with SessionLocal() as db:
        for year in range(args.first, last + 1):
            label = fd.season_label(year)
            path = fd.fetch_season(year, settings.DATA_DIR, force=args.force)
            if path is None:
                missing.append(label)
                continue
            matches, skipped = fd.parse_matches(fd.read_csv(path), label)
            reports.append(ingest_controller.ingest_season(db, label, matches, skipped))
        db.commit()

    print("\nMatches per season")
    for r in reports:
        print(f"  {r.season}: {r.matches}")
    print(f"  total: {sum(r.matches for r in reports)}")

    totals: Counter = Counter()
    for r in reports:
        totals.update(r.odds_by_key)
    print("\nOdds rows per market / timing")
    for (market, timing), n in sorted(totals.items()):
        print(f"  {market:5} {timing:8} {n}")
    print(f"  total: {sum(totals.values())}")

    skipped_all = [s for r in reports for s in r.skipped]
    print(f"\nSkipped rows: {len(skipped_all)}")
    for s in skipped_all:
        print(f"  {s.season} line {s.line_number}: {s.reason}")
    if missing:
        print(f"\nSeasons not available upstream: {', '.join(missing)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
