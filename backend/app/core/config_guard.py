"""Refuse to run when the configured Dixon-Coles decay differs from the one the stored runs used.

A reset .env once silently changed DC_TIME_DECAY_XI from 0.002 to 0.001, which would have made
experiments and live predictions use a different base model from the one that was promoted.
The xi recorded in the active runs is compared with settings.DC_TIME_DECAY_XI at app start-up and
at the start of every experiment and refresh script.
"""

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings

PROMOTION_MODEL = "feature_model_promotion"
LIVE_MODEL = "dc_live"
TOLERANCE = 1e-12


class ConfigMismatch(RuntimeError):
    """DC_TIME_DECAY_XI in the configuration differs from the xi stored with the active runs."""


def stored_xis(db: Session) -> dict[str, float]:
    """The xi recorded with the active promotion (not superseded) and the latest live run, where they exist."""
    from app.models import ModelRun

    out: dict[str, float] = {}
    promo = db.scalar(select(ModelRun).where(ModelRun.model_name == PROMOTION_MODEL,
                                             ModelRun.metrics_json["superseded"].astext.is_(None))
                      .order_by(ModelRun.id.desc()))
    if promo is not None and promo.params_json.get("dc_xi") is not None:
        out[f"promoted model run {promo.id}"] = float(promo.params_json["dc_xi"])
    live = db.scalar(select(ModelRun).where(ModelRun.model_name == LIVE_MODEL).order_by(ModelRun.id.desc()))
    if live is not None and live.params_json.get("xi") is not None:
        out[f"live model run {live.id}"] = float(live.params_json["xi"])
    return out


def check_xi(db: Session, configured: float | None = None) -> None:
    """Raise ConfigMismatch if the configured xi differs from any stored active xi."""
    configured = settings.DC_TIME_DECAY_XI if configured is None else configured
    wrong = {name: xi for name, xi in stored_xis(db).items() if abs(xi - configured) > TOLERANCE}
    if wrong:
        found = ", ".join(f"{name} used xi={xi}" for name, xi in wrong.items())
        raise ConfigMismatch(
            f"DC_TIME_DECAY_XI is {configured} in the configuration (backend/.env or the default) but {found}. "
            "Refusing to run so that nothing is fitted with a different base model. If the .env was reset, restore "
            "the value; if the change is intended, record a new promotion or live run first. "
            "Never rewrite .env: add keys by appending lines only."
        )
