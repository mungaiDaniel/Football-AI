"""Walk-forward backtest of the Dixon-Coles model against the closing odds.

Run from backend/:

    python -m scripts.run_backtest --mode tune                 # pick xi on 2005/06-2021/22
    python -m scripts.run_backtest --mode holdout              # score 2022/23 onwards ONCE
    python -m scripts.run_backtest --mode holdout --seasons 2025-2026 --xi 0.001   # quick test

Fits are cached in the database per (xi, gameweek block), so an interrupted run resumes.
The hold-out refuses to be scored a second time (it would be peeking); --force-holdout
overrides that and is recorded as a new run.
"""

from app.core.tls import use_system_certificates
use_system_certificates()  # trust the Windows certificate store (verification stays on)

import argparse
import os
import time

from app.controllers import backtest_controller as bc
from app.core.database import SessionLocal

BOOK_LABEL = {"avg": "average price", "max": "best price"}


def _fmt_elapsed(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:d}:{s:02d}"


def make_progress(every: int):
    state = {"last": None}

    def progress(e: dict) -> None:
        season_done = e["block"] == e["n_blocks"]
        if e["error"]:
            print(f"  ! xi={e['xi']} {e['season']} gameweek {e['block']}: {e['error']}")
        if season_done or e["done"] % every == 0 or e["done"] == e["total"]:
            pct = 100 * e["done"] / e["total"]
            print(f"  [{_fmt_elapsed(e['elapsed'])}] fit {e['done']}/{e['total']} ({pct:4.1f}%)  "
                  f"xi={e['xi']:<7} {e['season']} gameweek {e['block']:>2}/{e['n_blocks']}", flush=True)
        state["last"] = e

    return progress


def pct(x: float | None, digits: int = 2, signed: bool = False) -> str:
    if x is None:
        return "n/a"
    return f"{x * 100:+.{digits}f}%" if signed else f"{x * 100:.{digits}f}%"


def print_tuning(metrics: dict) -> None:
    print(f"\nTuning xi on {metrics['n_matches']} matches (same matches for every xi), "
          f"{metrics['blocks_fitted']} blocks fitted, {metrics['blocks_from_cache']} from cache")
    if metrics["failed_blocks"]:
        print(f"  WARNING: {len(metrics['failed_blocks'])} blocks failed to fit and were skipped")
    print(f"  {'xi':<8}{'RPS':>9}{'log loss':>10}{'Brier':>9}{'accuracy':>10}")
    for row in metrics["table"]:
        mark = "  <- best" if row["xi"] == metrics["best_xi"] else ""
        print(f"  {row['xi']:<8}{row['rps']:>9.5f}{row['log_loss']:>10.5f}{row['brier']:>9.5f}"
              f"{pct(row['accuracy'], 1):>10}{mark}")
    print(f"\nChosen xi (lowest RPS): {metrics['best_xi']}")


def print_report(run, metrics: dict) -> None:
    p = run.params_json
    v = metrics["vs_market_1x2"]
    print(f"\n{'=' * 74}\nBACKTEST RESULT  run {run.id}  kind={p['kind']}  xi={p['xi']}\n"
          f"seasons {', '.join(p['seasons'])}  |  {metrics['n_matches']} matches predicted "
          f"({metrics['first_date']} to {metrics['last_date']})\n{'=' * 74}")
    if metrics["failed_blocks"]:
        print(f"WARNING: {len(metrics['failed_blocks'])} blocks failed to fit and are missing")
    if not v:
        print("No odds available for these matches: model-only metrics follow.")
        m = metrics["model_1x2_all_matches"]
        print(f"  RPS {m['rps']:.5f}  log loss {m['log_loss']:.5f}  Brier {m['brier']:.5f}  accuracy {pct(m['accuracy'], 1)}")
        return

    m, k = v["model"], v["market"]
    print(f"\nBenchmark: {metrics['benchmark']}  ({m['n']} matches with odds, "
          f"{pct(v['closing_share'], 0)} closing prices, rest pre-match)")
    print(f"\n1X2                      {'model':>10}{'market':>10}{'diff':>10}")
    for label, key, digits in (("RPS", "rps", 5), ("Log loss", "log_loss", 5), ("Brier", "brier", 5)):
        print(f"  {label:<22}{m[key]:>10.{digits}f}{k[key]:>10.{digits}f}{m[key] - k[key]:>+10.{digits}f}")
    print(f"  {'Accuracy':<22}{pct(m['accuracy'], 1):>10}{pct(k['accuracy'], 1):>10}")
    se = v["rps_diff_se"]
    print(f"  RPS difference (model - market) = {v['rps_diff']:+.5f} +/- {se:.5f} (1 s.e., paired)"
          f"  -> {abs(v['rps_diff']) / se:.1f} s.e. from zero" if se else "")
    for label, key in (("Over/under 2.5 log loss", "ou25"), ("Asian handicap (main line) log loss", "ah_main_line")):
        r = metrics[key]
        if r:
            print(f"  {label:<36}{r['model_log_loss']:>8.5f}{r['market_log_loss']:>10.5f}   (n={r['n']})")

    print("\nBy season (1X2 RPS)       model    market")
    for s in metrics["by_season"]:
        better = "model" if s["model_rps"] < s["market_rps"] else "market"
        print(f"  {s['season']:<12}{s['n']:>4} matches  {s['model_rps']:.5f}  {s['market_rps']:.5f}  {better} better")

    print("\nCalibration, 1X2 outcomes pooled (forecast bucket: mean forecast -> observed, n)")
    cm, ck = v["calibration_model"], {c["low"]: c for c in v["calibration_market"]}
    print(f"  {'bucket':<11}{'model fc':>9}{'observed':>10}{'n':>7}   {'market fc':>10}{'observed':>10}")
    for c in cm:
        o = ck.get(c["low"])
        right = f"{o['mean_forecast']:>10.3f}{o['observed']:>10.3f}" if o else ""
        print(f"  {c['low']:.1f}-{c['high']:.1f}    {c['mean_forecast']:>9.3f}{c['observed']:>10.3f}{c['n']:>7}   {right}")

    print("\nFlat 1-unit value bets: model_prob x odds > 1 + threshold")
    for book, report in metrics["bets"].items():
        print(f"\n  at the {BOOK_LABEL[book]} (closing where present, else pre-match)")
        print(f"    {'threshold':<11}{'bets':>7}{'profit':>10}{'ROI':>10}{'+/- 1 s.e.':>12}{'win rate':>10}{'avg odds':>10}")
        for t, e in report["thresholds"].items():
            se_txt = pct(e["roi_se"], 1) if e["roi_se"] is not None else "n/a"
            print(f"    {t:<11}{e['bets']:>7}{e['profit']:>+10.1f}{pct(e['roi'], 1, True):>10}{se_txt:>12}"
                  f"{pct(e['win_rate'], 1):>10}{(e['avg_odds'] or 0):>10.2f}")
        zero = report["thresholds"]["0.0"]["by_market"]
        print("    threshold 0 by market: " + "; ".join(
            f"{mk} {e['bets']} bets, ROI {pct(e['roi'], 1, True)}" for mk, e in zero.items()))
        curve = report.get("profit_curve") or []
        if curve:
            step = max(1, len(curve) // 8)
            pts = [curve[i] for i in range(0, len(curve), step)] + ([curve[-1]] if (len(curve) - 1) % step else [])
            print("    profit over time (threshold 0): " + "  ".join(f"{d[:7]} {c:+.1f}" for d, c, _ in pts))

    verdict = metrics["verdict"]
    primary = metrics["bets"][verdict["rule_bets_book"]]["thresholds"]["0.0"]
    print(f"\n{'-' * 74}\nVERDICT (rule in CLAUDE.md, threshold 0, {BOOK_LABEL[verdict['rule_bets_book']]}): {verdict['label']}")
    yes = lambda ok: "yes" if ok else "NO"  # noqa: E731
    print(f"  hold-out RPS beats the market's:   {yes(verdict['rps_beats_market'])}  "
          f"({m['rps']:.5f} vs {k['rps']:.5f})")
    print(f"  value-bet ROI > 0:                 {yes(verdict['roi_positive'])}  "
          f"(ROI {pct(primary['roi'], 2, True)}, +/- {pct(primary['roi_se'], 1)} s.e.)")
    print(f"  at least {verdict['min_bets']} bets:                {yes(verdict['enough_bets'])}  ({primary['bets']} bets)")
    print("-" * 74)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("tune", "holdout"), required=True)
    parser.add_argument("--seasons", nargs="+", metavar="SEASON",
                        help="override the default seasons, e.g. 2025-2026 (quick test run)")
    parser.add_argument("--xi", type=float, nargs="+", help="decay rate(s); holdout uses the tuned xi by default")
    parser.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 2)))
    parser.add_argument("--seasons-back", type=int, default=None,
                        help="limit training to this many seasons back (default: all history)")
    parser.add_argument("--fresh", action="store_true", help="discard cached fits first")
    parser.add_argument("--force-holdout", action="store_true", help="allow scoring the hold-out again")
    parser.add_argument("--every", type=int, default=25, help="print progress every N fits")
    args = parser.parse_args()

    started = time.time()
    try:
        with SessionLocal() as db:
            progress = make_progress(args.every)
            if args.mode == "tune":
                xis = args.xi or list(bc.TUNING_XIS)
                seasons = args.seasons or bc.tuning_seasons(db)
                print(f"Tuning xi {xis} over {len(seasons)} seasons ({seasons[0]} .. {seasons[-1]}), "
                      f"{args.workers} workers")
                run, metrics = bc.tune_xi(db, xis, seasons, seasons_back=args.seasons_back,
                                          workers=args.workers, fresh=args.fresh, progress=progress,
                                          kind="tuning" if args.seasons is None and args.xi is None else "custom")
                print_tuning(metrics)
            else:
                xi = args.xi[0] if args.xi else bc.latest_tuned_xi(db)
                if xi is None:
                    print("No tuned xi yet: run --mode tune first, or pass --xi.")
                    return 1
                seasons = args.seasons or bc.holdout_seasons(db)
                print(f"Hold-out run, xi={xi}, seasons {seasons[0]} .. {seasons[-1]}, {args.workers} workers")
                run, metrics = bc.run_backtest(db, xi, seasons, seasons_back=args.seasons_back,
                                               workers=args.workers, fresh=args.fresh,
                                               force_holdout=args.force_holdout, progress=progress)
                print_report(run, metrics)
            print(f"\nSaved as ModelRun {run.id}. Total time {_fmt_elapsed(time.time() - started)}.")
    except bc.BacktestError as exc:
        print(f"\nRefused: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
