"""Feature experiments: ablation, forward selection, then ONE validation scoring.

Run from backend/:   python -m scripts.run_experiments [--selection-only] [--alpha 0.1]
                                                        [--groups sot rest ...] [--force-validation]

Windows (the 2022/23+ hold-out is never loaded):
  selection   2015/16-2019/20   all choices are made here
  validation  2020/21-2021/22   the chosen variant is scored once, at the end

1. base Dixon-Coles, stage 2 with no features (calibration only), then base + each feature
   group alone, then forward selection: a group is added only if the selection-window RPS
   improves by more than 1 standard error (paired over matches).
2. the chosen variant and base DC are scored once on validation. A second run refuses to
   score validation again unless --force-validation is given.
3. every variant is stored as a ModelRun (model_name "feature_experiment"). The live model is
   not touched. A variant that beats base DC on validation is recorded as a promotion
   (model_name "feature_model_promotion") and starts its own live record from that date.
"""

import argparse

from app.core.database import SessionLocal
from app.ml import experiments as ex
from app.ml import feature_model as fm


def pct_pm(v: float | None, se: float | None, digits: int = 4) -> str:
    return "–" if v is None else f"{v:+.{digits}f} ±{se:.{digits}f}"


def table(variants: list[ex.Variant], title: str) -> None:
    print(f"\n{title}")
    head = (f"{'variant':<42}{'RPS':>8}{'±SE':>8}{'log loss':>10}{'ECE':>8}"
            f"{'gap v avg mkt':>20}{'gap v Pinnacle':>20}{'gain v base DC':>20}")
    print(head)
    print("-" * len(head))
    for v in variants:
        m = v.metrics
        a, p = m.get("vs_avg"), m.get("vs_pinnacle")
        gain = pct_pm(v.vs_base["diff"], v.vs_base["se"]) if v.vs_base else "–"
        print(f"{v.name:<42}{m['rps']:>8.4f}{m['rps_se']:>8.4f}{m['log_loss']:>10.4f}{m['ece']:>8.4f}"
              f"{pct_pm(a['gap'], a['gap_se']) if a else '–':>20}"
              f"{pct_pm(p['gap'], p['gap_se']) if p else '–':>20}{gain:>20}")
    print("RPS and log loss: lower is better. ECE: mean |observed - forecast| over 10 probability buckets.")
    print("gap v market = model RPS - margin-free market RPS (negative: model better). "
          "gain v base DC = base RPS - variant RPS (positive: variant better).")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--alpha", type=float, default=fm.ALPHA, help="ridge strength (default %(default)s)")
    parser.add_argument("--groups", nargs="+", choices=list(fm.GROUPS), help="test only these feature groups")
    parser.add_argument("--selection-only", action="store_true", help="stop before validation")
    parser.add_argument("--force-validation", action="store_true", help="score validation again (peeking!)")
    parser.add_argument("--no-store", action="store_true", help="do not save ModelRuns")
    parser.add_argument("--step13b", action="store_true",
                        help="Step 13b: selection 2016/17-2019/20 (availability and news data start in 2016/17); "
                             "validation 2020/21-2021/22 again, recorded as stage validation_13b")
    args = parser.parse_args()

    sel_seasons = ex.SELECTION_SEASONS_13B if args.step13b else ex.SELECTION_SEASONS
    stage = ex.VALIDATION_STAGE_13B if args.step13b else "validation"
    first = sel_seasons[0].replace("-", "/")
    with SessionLocal() as db:
        used = ex.validation_scored(db, stage)
        if used and not args.selection_only and not args.force_validation:
            print(f"The validation window was already scored (ModelRun {used.id}). Scoring it again with other "
                  "choices would be peeking; use --selection-only to look at selection, or --force-validation.")
            return 1
        print("Loading data (matches before 1 Aug 2022 only)...")
        data = ex.load_data(db)
        data.coverage = data.window_coverage(sel_seasons + ex.VALIDATION_SEASONS)
        if args.step13b and ex.validation_scored(db):
            print("\nNOTE: the 2020/21-2021/22 window was already scored once in Step 12 (ModelRun "
                  f"{ex.validation_scored(db).id}). This second scoring is another look at it: treat a small "
                  "win with extra caution.")
        print(f"\nFeature data coverage over {first}-2021/22:")
        for g, desc in fm.GROUPS.items():
            c = data.coverage[g]
            state = "testable" if g in data.available else "NOT TESTABLE (data missing)"
            print(f"  {g:<9} {c:6.1%}  {state:<28} {desc}")
        if data.euro_seasons:
            print(f"  European fixtures exist for seasons: {', '.join(data.euro_seasons)}")

        print(f"\nSelection window {first}-2019/20:")
        sel = ex.run_selection(db, data, alpha=args.alpha, groups=args.groups, progress=print, seasons=sel_seasons)
        table(sel.variants, "ABLATION (selection window)")

        print("\nFORWARD SELECTION (add a group only if RPS improves by more than 1 standard error)")
        for i, step in enumerate(sel.path, 1):
            tried = ", ".join(f"{g} {t['rps']:.4f}" for g, t in sorted(step["tried"].items(), key=lambda kv: kv[1]["rps"]))
            verdict = "ADDED" if step["accepted"] else "stop (not more than 1 SE)"
            print(f"  round {i}: from [{step['from']}]  tried: {tried}")
            print(f"           best {step['best']}: gain {step['gain']:+.4f}, 1 SE = {step['se']:.4f} -> {verdict}")
        chosen_name = ex.variant_name(sel.chosen)
        print(f"\nCHOSEN on the selection window: {chosen_name}")

        if not args.no_store:
            for v in sel.variants:
                ex.store_variant(db, v, stage="selection_13b" if args.step13b else "selection", seasons=sel_seasons, alpha=args.alpha,
                                 extra={"chosen": v.groups == sel.chosen})
            db.commit()

        if args.selection_only:
            print("\n--selection-only: validation not scored.")
            return 0

        if sel.chosen is None:
            print("\nForward selection kept plain Dixon-Coles, so there is nothing to validate or promote. "
                  "The validation window was NOT scored (no reason to look at it again).")
            return 0

        print("\nValidation window 2020/21-2021/22 (scored once):")
        res = ex.run_validation(db, data, sel.chosen, alpha=args.alpha, force=args.force_validation, stage=stage)
        rows = [res["base"]] + ([res["chosen"]] if res["chosen"] else [])
        table(rows, "VALIDATION RESULT")
        print(f"\nDECISION: {'PROMOTE' if res['promote'] else 'DO NOT PROMOTE'} - {res['reason']}")

        if not args.no_store:
            base_run = ex.store_variant(db, res["base"], stage=stage, seasons=ex.VALIDATION_SEASONS, alpha=args.alpha)
            run = base_run
            if res["chosen"]:
                run = ex.store_variant(db, res["chosen"], stage=stage, seasons=ex.VALIDATION_SEASONS,
                                       alpha=args.alpha, extra={"promote": res["promote"]})
            if res["promote"]:
                promo = ex.store_promotion(db, res["chosen"], args.alpha, run.id)
                print(f"Promotion recorded (ModelRun {promo.id}); its live record starts {promo.params_json['promoted_on']}. "
                      "The live prediction model has NOT been changed.")
            db.commit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
