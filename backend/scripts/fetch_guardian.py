"""Download Guardian football articles for every club, season by season, and cache them.

Run from backend/:   python -m scripts.fetch_guardian [--from 2016-2017] [--to 2026-2027] [--clubs Arsenal ...]

Needs GUARDIAN_API_KEY in backend/.env (free key: 60 calls a minute, 500 a day). Safe to run every
day: finished (club, season) units are read from data/raw/guardian/ for free, the run stops when
the day's allowance (response headers) is nearly used up, and the next run carries on from there.
The season still running is refreshed each time. Oldest seasons come first, so the selection
window (2016/17-2019/20) is complete before anything newer. Prints the coverage per season.
Exit code 0 when everything asked for is cached, 2 when stopped early by the allowance (run again
tomorrow), 1 on an error.
"""

from app.core.tls import use_system_certificates
use_system_certificates()  # trust the Windows certificate store (verification stays on)

import argparse

from sqlalchemy import select

from app.core.database import SessionLocal
from app.models import Match, Team
from app.ml import news_signals as ns
from app.services import guardian_api as g


def club_seasons(first: str, last: str, clubs: list[str] | None = None) -> dict[str, list[str]]:
    """Canonical club name -> seasons (first..last) in which it played a league match we hold."""
    out: dict[str, set[str]] = {}
    with SessionLocal() as db:
        names = dict(db.execute(select(Team.id, Team.name)).all())
        for season, home, away in db.execute(select(Match.season, Match.home_team_id, Match.away_team_id)
                                             .where(Match.season >= first, Match.season <= last)):
            for team in (home, away):
                out.setdefault(names[team], set()).add(season)
    return {c: sorted(s) for c, s in out.items() if clubs is None or c in clubs}


def print_progress(wanted: dict[str, list[str]]) -> None:
    print("\nCoverage (club-season units cached):")
    done_all = want_all = 0
    for season, (done, want) in g.crawl_progress(wanted).items():
        done_all, want_all = done_all + done, want_all + want
        print(f"  {season}: {done}/{want} clubs  {100 * done / want:5.1f}%")
    print(f"  all:       {done_all}/{want_all} clubs  {100 * done_all / want_all:5.1f}%")


def print_guard_report() -> None:
    """What the leakage guard removes from the cache, per season (no API calls)."""
    report = ns.guard_report(g.load_articles())
    print("\nLeakage guard, cached articles per season (match-independent rules):")
    print(report.to_string())
    print("(unverifiable = cached without tone tags / last-modified time; the crawl re-fetches those units. "
          "Articles edited after kick-off are removed per match on top of this.)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="first", default="2016-2017", help="first season (default %(default)s)")
    parser.add_argument("--to", dest="last", default="2026-2027", help="last season (default %(default)s)")
    parser.add_argument("--clubs", nargs="+", help="canonical club names (default: all)")
    parser.add_argument("--report-only", action="store_true", help="print coverage and the guard report; no API calls")
    args = parser.parse_args()
    wanted = club_seasons(args.first, args.last, args.clubs)
    unknown = sorted(set(wanted) - set(g.TAGS))
    if unknown:
        print(f"No Guardian tag configured for: {unknown}; add them to guardian_api.TAGS.")
        return 1
    if args.report_only:
        print_progress(wanted)
        print_guard_report()
        return 0
    client = g.GuardianClient()
    fetched = cached = 0
    code = 0
    try:
        for unit in client.crawl(wanted):
            if unit.from_cache:
                cached += 1
                continue
            fetched += 1
            warn = "  <-- NO ARTICLES, check the tag" if unit.articles == 0 else ""
            print(f"  {unit.tag} {unit.month}: {unit.articles} articles ({unit.pages} pages); "
                  f"allowance left today: {client.remaining_today if client.remaining_today is not None else 'unknown'}{warn}")
    except g.AllowanceReached as exc:
        print(f"\nStopped: {exc}. {fetched} units fetched this run, {cached} already cached. Run again tomorrow.")
        code = 2
    except g.GuardianError as exc:
        print(f"\nFAILED: {exc}")
        code = 1
    else:
        print(f"\nDone: {fetched} units fetched, {cached} already cached, {client.calls} API calls.")
    print_progress(wanted)
    print_guard_report()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
