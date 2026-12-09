from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class BacktestRunRequest(BaseModel):
    mode: Literal["tune", "holdout"] = Field(
        default="tune",
        description="tune: pick xi on 2005/06-2021/22. holdout: score 2022/23 onwards once.",
    )
    xi: float | None = Field(default=None, gt=0, le=0.05, description="decay rate; holdout defaults to the tuned xi")
    seasons: list[str] | None = Field(default=None, description='e.g. ["2022-2023"] for a quick run')


class BacktestStartedOut(BaseModel):
    status: Literal["started"]
    message: str


class BacktestRunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    kind: str
    created_at: datetime
    trained_up_to: date | None
    params: dict[str, Any]
    metrics: dict[str, Any] | None


class BacktestLatestOut(BaseModel):
    running: bool
    progress: str | None
    error: str | None
    run: BacktestRunOut | None
