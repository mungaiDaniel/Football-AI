"""The xi guard: refuse to run when DC_TIME_DECAY_XI differs from the xi the active runs used."""

import pytest
from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.core import config_guard as cg
from app.models import ModelRun


@pytest.fixture
def runs(db: Session):
    db.execute(delete(ModelRun).where(ModelRun.model_name.in_([cg.PROMOTION_MODEL, cg.LIVE_MODEL])))  # rolled back
    return db


def test_matching_xi_passes_and_no_runs_means_nothing_to_compare(runs: Session) -> None:
    cg.check_xi(runs, 0.002)  # no stored runs
    runs.add(ModelRun(model_name=cg.PROMOTION_MODEL, params_json={"dc_xi": 0.002, "groups": ["sot"]}, metrics_json={}))
    runs.add(ModelRun(model_name=cg.LIVE_MODEL, params_json={"xi": 0.002}, metrics_json={}))
    runs.flush()
    cg.check_xi(runs, 0.002)


def test_a_different_xi_is_refused_with_a_clear_message(runs: Session) -> None:
    runs.add(ModelRun(model_name=cg.PROMOTION_MODEL, params_json={"dc_xi": 0.002, "groups": ["sot"]}, metrics_json={}))
    runs.add(ModelRun(model_name=cg.LIVE_MODEL, params_json={"xi": 0.002}, metrics_json={}))
    runs.flush()
    with pytest.raises(cg.ConfigMismatch, match=r"0\.001.*promoted model run .* used xi=0\.002.*live model run"):
        cg.check_xi(runs, 0.001)
    with pytest.raises(cg.ConfigMismatch, match="Never rewrite .env"):
        cg.check_xi(runs, 0.001)


def test_a_superseded_promotion_is_not_the_active_one(runs: Session) -> None:
    runs.add(ModelRun(model_name=cg.PROMOTION_MODEL, params_json={"dc_xi": 0.001}, metrics_json={"superseded": True}))
    runs.add(ModelRun(model_name=cg.PROMOTION_MODEL, params_json={"dc_xi": 0.002}, metrics_json={}))
    runs.flush()
    cg.check_xi(runs, 0.002)  # the wrong-xi run is superseded, so it does not count
