"""Download Guardian football articles for every club, month by month, and cache them.

Run from backend/:   python -m scripts.fetch_guardian [--from 2016-07] [--to 2022-07] [--clubs Arsenal ...]

Needs GUARDIAN_API_KEY in backend/.env. Safe to run every day: finished (club, month) units are
read from data/raw/guardian/ for free, the run stops when the day's allowance (from the response
headers) is nearly used up, and the next run carries on from there. Months still running are
refreshed each time. Exit code 0 when everything asked for is cached, 2 when stopped early by the
allowance (run again tomorrow), 1 on an error.
"""

import argparse
from datetime import date

from app.services import guardian_api as g


def parse_month(text: str) -> date:
    year, month = text.split("-")
    return date(int(year), int(month), 1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="first", default="2016-07", help="first month, YYYY-MM (default %(default)s)")
    parser.add_argument("--to", dest="last", default="2022-07", help="last month, YYYY-MM (default %(default)s; the hold-out is not needed)")
    parser.add_argument("--clubs", nargs="+", default=sorted(g.TAGS), help="canonical club names (default: all)")
    args = parser.parse_args()
    client = g.GuardianClient()
    fetched = cached = empty = 0
    try:
        for unit in client.crawl(args.clubs, parse_month(args.first), parse_month(args.last)):
            if unit.from_cache:
                cached += 1
            else:
                fetched += 1
                print(f"  {unit.tag} {unit.month}: {unit.articles} articles ({unit.pages} pages); "
                      f"allowance left today: {client.remaining_today if client.remaining_today is not None else 'unknown'}")
            empty += unit.articles == 0
    except g.AllowanceReached as exc:
        print(f"\nStopped: {exc}. {fetched} units fetched this run, {cached} already cached. Run again tomorrow.")
        return 2
    except g.GuardianError as exc:
        print(f"\nFAILED: {exc}")
        return 1
    print(f"\nDone: {fetched} units fetched, {cached} already cached, {client.calls} API calls.")
    if empty:
        print(f"WARNING: {empty} (club, month) units had no articles; check the club tag names in guardian_api.TAGS.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
