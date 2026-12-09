"""Take a snapshot of player availability (injuries, doubts, suspensions) from the FPL feed.

Run from backend/:   python -m scripts.snapshot_availability

One request to FPL per run (cached for an hour). Append-only: a player gets a new row only
when status, chance of playing or news changed since their last row. Run it daily.
Exit code 1 if the feed could not be read.
"""

from app.controllers import availability_controller
from app.core.database import SessionLocal
from app.services.fpl_api import FplApiError


def run() -> bool:
    """Take and print one snapshot; False if it failed."""
    with SessionLocal() as db:
        try:
            r = availability_controller.run_snapshot(db)
        except FplApiError as exc:
            db.rollback()
            print(f"  FAILED: {exc}")
            return False
    print(f"  {r.players} players ({r.new_players} new, {r.moved_players} changed club); "
          f"{r.inserted} snapshot rows added, {r.unchanged} unchanged")
    for line in r.aliases_added:
        print(f"  alias added: {line}")
    if r.unmapped_teams:
        print(f"  skipped FPL teams with no matching club: {', '.join(r.unmapped_teams)}")
    return True


def main() -> int:
    return 0 if run() else 1


if __name__ == "__main__":
    raise SystemExit(main())
