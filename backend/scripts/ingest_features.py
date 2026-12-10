"""Load the extra feature data: Understat xG, European fixtures and kick-off weather.

Run from backend/:   python -m scripts.ingest_features [--only xg|european|weather ...]

Each source is independent; one that cannot be reached is reported and the rest still run.
The exit code is 1 if any source failed or has gaps worth knowing about.
"""

from app.core.tls import use_system_certificates
use_system_certificates()  # trust the Windows certificate store (verification stays on)

import argparse

from app.controllers import feature_data_controller as fdc
from app.core.database import SessionLocal


def _xg() -> int:
    with SessionLocal() as db:
        r = fdc.ingest_xg(db)
        db.commit()
    for season, n in r.loaded.items():
        print(f"  {season}: {n} matches with xG")
    for season, why in r.failed.items():
        print(f"  {season}: FAILED  {why}")
    if r.unmapped_teams or r.unmatched:
        print(f"  unmapped teams: {sorted(set(r.unmapped_teams))}; unmatched rows: {len(r.unmatched)}")
    return 1 if r.failed or r.unmapped_teams or r.unmatched else 0


def _european() -> int:
    with SessionLocal() as db:
        r = fdc.ingest_european(db)
        db.commit()
    for (comp, season), n in r.loaded.items():
        print(f"  {comp} {season}: {n} matches with a Premier League club")
    if r.restricted:
        by = {}
        for comp, season in r.restricted:
            by.setdefault(comp, []).append(season)
        for comp, seasons in by.items():
            print(f"  {comp}: not in the free API plan for {', '.join(seasons)}")
    for key, why in r.failed.items():
        print(f"  {key}: FAILED  {why}")
    return 1 if r.failed else 0


def _weather() -> int:
    with SessionLocal() as db:
        r = fdc.ingest_weather(db)
        db.commit()
    print(f"  stored {r.stored} (already had {r.already}); kick-off time assumed (15:00 UK) for {r.kickoff_assumed}")
    if r.missing_hours:
        print(f"  {r.missing_hours} matches had no weather hour in the response")
    for club in r.no_stadium:
        print(f"  no stadium coordinates for {club}")
    for why in r.failed:
        print(f"  FAILED  {why}")
    return 1 if r.failed or r.no_stadium else 0


STEPS = {"xg": ("Understat xG", _xg), "european": ("European fixtures (football-data.org)", _european),
         "weather": ("Kick-off weather (Open-Meteo)", _weather)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=list(STEPS), help="run just these sources")
    args = parser.parse_args()
    failures = 0
    for key in args.only or list(STEPS):
        title, run = STEPS[key]
        print(f"\n== {title}")
        try:
            failures += run()
        except Exception as exc:  # a broken source must not stop the others
            print(f"  FAILED  {type(exc).__name__}: {exc}")
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
