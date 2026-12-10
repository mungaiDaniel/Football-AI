"""Step 14: Elo, pi-ratings and DC ensembles as variants, with every rule of the feature experiments unchanged.

Run from backend/:   python -m scripts.run_ratings [--selection-only] [--no-store] [--force-validation]

1. Tune Elo (K, home advantage) and pi-ratings (lam, gamma) on the selection window 2015/16-2019/20 only.
2. Score on that window: base DC, Elo alone, pi alone, DC+Elo, DC+pi, DC+Elo+pi (ensemble weights fitted
   walk-forward on past blocks) and the equal-weight versions of the three blends.
3. Validation (2020/21-2021/22) is scored ONCE, only for the best variant that beats base DC by more than
   1 standard error on selection. It is promoted only if it also beats base DC by more than 1 SE there.
The 2022/23+ hold-out is never loaded. Variants are stored as ModelRuns; the live model is not changed.
"""

from app.core.tls import use_system_certificates
use_system_certificates()  # trust the Windows certificate store (verification stays on)

import argparse
from datetime import date

from app.core import config_guard
from app.core.config import settings
from app.core.database import SessionLocal
from app.ml import experiments as ex
from app.ml import rating_experiment as rx
from app.models import ModelRun
from scripts.run_experiments import table


def print_tuning(t: rx.Tuning, labels: tuple[str, str]) -> None:
    print(f"\nTUNING {t.kind.upper()} on the selection window (walk-forward RPS; {labels[0]} / {labels[1]}), best five:")
    for a, b, rps in t.results[:5]:
        print(f"  {a:g} / {b:g}: {rps:.4f}")
    print(f"  chosen: {labels[0]} = {t.best[0]:g}, {labels[1]} = {t.best[1]:g}"
          )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selection-only", action="store_true", help="stop before validation")
    parser.add_argument("--force-validation", action="store_true", help="score validation again (peeking!)")
    parser.add_argument("--no-store", action="store_true", help="do not save ModelRuns")
    args = parser.parse_args()
    with SessionLocal() as db:
        try:
            config_guard.check_xi(db)
        except config_guard.ConfigMismatch as exc:
            print(f"REFUSING TO RUN: {exc}")
            return 3
        print("Loading data (matches before 1 Aug 2022 only)...")
        data = ex.load_data(db, extra_sources=False)
        sel = ex.SELECTION_SEASONS
        print(f"Selection window {sel[0]}..{sel[-1]}; Dixon-Coles xi = {settings.DC_TIME_DECAY_XI} (cached walk-forward grids).")
        res = rx.run_selection(db, data, sel, progress=None)
        print_tuning(res.tuning["elo"], ("K", "home advantage"))
        print_tuning(res.tuning["pi"], ("lam", "gamma"))
        table(res.variants, "ABLATION (selection window)")
        print("\nMean ensemble weights over the selection blocks (fitted walk-forward on past matches only):")
        for name, w in res.weights.items():
            print(f"  {name:<36} " + ", ".join(f"{c} {v:.2f}" for c, v in w.items()))
        cands = rx.candidates(res.variants)
        print("\nVariants that beat base DC by more than 1 SE on selection: "
              + (", ".join(f"{v.name} ({v.vs_base['diff']:+.4f} vs 1 SE {v.vs_base['se']:.4f})" for v in cands) or "none"))

        if not args.no_store:
            for v in res.variants:
                ex.store_variant(db, v, stage=rx.STAGE_SELECTION, seasons=sel, alpha=0.0, extra={
                    "kind": "rating_variant", "elo_params": list(res.elo_params), "pi_params": list(res.pi_params),
                    "weights": res.weights.get(v.name), "candidate": v in cands})
            db.commit()
        if args.selection_only:
            print("\n--selection-only: validation not scored.")
            return 0
        if not cands:
            print("\nNo variant beat base DC by more than 1 SE on selection, so validation was NOT scored and nothing "
                  "was promoted.")
            return 0

        chosen = cands[0]
        earlier = ex.validation_scored(db, "validation")
        print(f"\nValidation window 2020/21-2021/22: scoring {chosen.name} against base DC (this step's one look).")
        if earlier:
            print(f"NOTE: this window was also looked at in Step 12 (ModelRun {earlier.id}) and in the superseded runs "
                  "598-617 (sot): treat a small win with extra caution.")
        out = rx.run_validation(db, data, chosen, res, force=args.force_validation)
        table([out["base"], out["chosen"]], "VALIDATION RESULT")
        print(f"\nDECISION: {'PROMOTE' if out['promote'] else 'DO NOT PROMOTE'} - {out['reason']}")
        if not args.no_store:
            ex.store_variant(db, out["base"], stage=rx.STAGE_VALIDATION, seasons=ex.VALIDATION_SEASONS, alpha=0.0)
            run = ex.store_variant(db, out["chosen"], stage=rx.STAGE_VALIDATION, seasons=ex.VALIDATION_SEASONS, alpha=0.0,
                                   extra={"kind": "rating_variant", "elo_params": list(res.elo_params),
                                          "pi_params": list(res.pi_params), "promote": out["promote"]})
            if out["promote"]:
                promo = ModelRun(model_name=rx.PROMOTION_MODEL_NAME, params_json={
                    "variant": chosen.name, "elo_params": list(res.elo_params), "pi_params": list(res.pi_params),
                    "dc_xi": settings.DC_TIME_DECAY_XI, "validation_run_id": run.id,
                    "promoted_on": date.today().isoformat()},
                    metrics_json={"validation": out["chosen"].metrics, "vs_base": out["chosen"].vs_base})
                db.add(promo)
                print(f"Promotion recorded (ModelRun {promo.id}). The live prediction model has NOT been changed.")
            db.commit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
