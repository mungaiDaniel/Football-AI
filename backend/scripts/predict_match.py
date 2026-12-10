"""Print expected goals and the main markets for a fixture.

Run from backend/:   python -m scripts.predict_match "Arsenal" "Chelsea" [--cutoff 2026-12-12]

The model is fitted only on matches before the cutoff (default: today).
"""

from app.core.tls import use_system_certificates
use_system_certificates()  # trust the Windows certificate store (verification stays on)

import argparse
from datetime import date

from app.core.database import SessionLocal
from app.ml import markets
from app.ml.dixon_coles import DixonColesModel, HalfTimeModels
from app.ml.features import load_finished_matches
from app.services.team_names import UnknownTeamError, canonical_name

SEASONS_BACK = 3


def _fmt(row: markets.MarketRow) -> str:
    odds = f"{row.fair_odds:6.2f}" if row.fair_odds else "   n/a"
    return f"{row.probability * 100:5.1f}%  {odds}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home")
    parser.add_argument("away")
    parser.add_argument("--cutoff", type=date.fromisoformat, default=date.today(),
                        help="fit on matches before this date (default: today)")
    args = parser.parse_args()

    try:
        home, away = canonical_name(args.home), canonical_name(args.away)
    except UnknownTeamError as exc:
        print(exc)
        return 1

    with SessionLocal() as db:
        data = load_finished_matches(db, args.cutoff, seasons_back=SEASONS_BACK)
    model = DixonColesModel().fit(data, args.cutoff)
    pred = model.predict(home, away)
    info = model.fit_info

    print(f"\n{home} v {away}   (model fitted on {info['n_matches']} matches before {args.cutoff}, "
          f"from {info['window_start']}; converged, home adv {info['home_advantage']:.3f}, "
          f"rho {info['rho']:.3f})")
    print(f"Expected goals: {home} {pred.exp_home_goals:.2f} - {pred.exp_away_goals:.2f} {away}")
    for team in pred.thin_teams:
        n = model.team_matches.get(team, 0)
        print(f"  note: {team} has only {n} matches in the window; rating is shrunk to the "
              f"promoted-team prior")

    table = {(r.market, r.selection, r.line): r for r in markets.all_markets(pred.grid)}
    show = lambda title, keys: print(  # noqa: E731
        f"\n{title}\n" + "\n".join(f"  {label:<22}{_fmt(table[key])}" for label, key in keys)
    )

    print(f"\n{'':<24}prob   fair odds")
    show("Match result", [(home, ("1x2", "home", None)), ("Draw", ("1x2", "draw", None)),
                          (away, ("1x2", "away", None))])
    show("Double chance", [(f"{home} or draw", ("double_chance", "1X", None)),
                           (f"{home} or {away}", ("double_chance", "12", None)),
                           (f"Draw or {away}", ("double_chance", "X2", None))])
    show("Draw no bet (pushes refunded)", [(home, ("dnb", "home", None)), (away, ("dnb", "away", None))])
    show("Goals", [(f"Over {l}", ("total_goals_ou", "over", l)) for l in (1.5, 2.5, 3.5)]
         + [(f"Under {l}", ("total_goals_ou", "under", l)) for l in (1.5, 2.5, 3.5)]
         + [("BTTS yes", ("btts", "yes", None)), ("BTTS no", ("btts", "no", None))])
    show("Asian handicap (home line; pushes refunded)",
         [(f"{home} {l:+.2f}", ("ah", "home", l)) for l in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0)])

    scores = sorted(
        (r for r in table.values() if r.market == "correct_score" and r.selection != "any_other"),
        key=lambda r: -r.probability,
    )[:5]
    print("\nMost likely scores\n" + "\n".join(f"  {r.selection:<22}{_fmt(r)}" for r in scores))

    # ---- half-time markets: separate Dixon-Coles models on HT goals and second-half goals
    halves = HalfTimeModels().fit(data, args.cutoff)
    hp = halves.predict(home, away)
    ht, sh = hp.first_half, hp.second_half
    print(f"\n--- Half-time models (fitted on {halves.first_half.fit_info['n_matches']} matches; "
          f"halves assumed independent) ---")
    print(f"Expected goals: 1st half {ht.exp_home_goals:.2f} - {ht.exp_away_goals:.2f}, "
          f"2nd half {sh.exp_home_goals:.2f} - {sh.exp_away_goals:.2f}")

    ht_table = {(r.market, r.selection, r.line): r for r in markets.half_time_markets(ht.grid)}
    print(f"\n{'':<24}prob   fair odds")
    show_ht = lambda title, keys: print(  # noqa: E731
        f"\n{title}\n" + "\n".join(f"  {label:<22}{_fmt(ht_table[key])}" for label, key in keys)
    )
    show_ht("Half-time result", [(home, ("ht_1x2", "home", None)), ("Draw", ("ht_1x2", "draw", None)),
                                 (away, ("ht_1x2", "away", None))])
    show_ht("First-half goals", [(f"{side} {l}", ("ht_goals_ou", side.lower(), l))
                                 for l in markets.HT_TOTAL_LINES for side in ("Over", "Under")])

    names = {"H": home, "D": "Draw", "A": away}
    htft = markets.half_time_full_time(ht.grid, sh.grid)
    print("\nHalf-time / full-time\n" + "\n".join(
        f"  {names[r.selection[0]] + ' / ' + names[r.selection[2]]:<36}{_fmt(r)}" for r in htft))
    assert abs(sum(r.probability for r in htft) - 1) < 1e-9

    # ---- consistency check: FT 1X2 implied by the two halves vs the Step 7 full-time model
    implied = markets.result_probs(markets.combine_halves(ht.grid, sh.grid))
    step7 = markets.result_probs(pred.grid)
    gap = markets.result_gap(markets.combine_halves(ht.grid, sh.grid), pred.grid)
    print("\nFull-time 1X2: combined halves vs Step 7 model")
    print(f"  {'':<10}{'halves':>8}{'step 7':>9}{'gap (pp)':>10}")
    for label, a, b, g in zip((home, "Draw", away), implied, step7, gap):
        print(f"  {label[:10]:<10}{a * 100:7.1f}%{b * 100:8.1f}%{g * 100:+9.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
