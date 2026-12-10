from contextlib import asynccontextmanager

from app.core.tls import use_system_certificates
use_system_certificates()  # trust the Windows certificate store (verification stays on)

from fastapi import APIRouter, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.controllers.backtest_controller import BacktestBusyError, BacktestError
from app.controllers.fixture_controller import UnmatchedTeamsError
from app.controllers.prediction_controller import PredictionError
from app.core import config_guard
from app.core.database import SessionLocal
from app.core.errors import NotFoundError
from app.routes import backtests, competition, fixtures, health, matches, news, paper_bets, predictions, seasons, teams, understat
from app.services.footballdata_api import FootballDataApiError, MissingApiKeyError

@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Refuse to start if DC_TIME_DECAY_XI differs from the xi of the stored active runs."""
    try:
        with SessionLocal() as db:
            config_guard.check_xi(db)
    except config_guard.ConfigMismatch:
        raise
    except Exception:  # database not reachable yet: the routes report that themselves
        pass
    yield


app = FastAPI(title="Football AI", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(NotFoundError)
async def not_found_handler(_request: Request, exc: NotFoundError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.exception_handler(UnmatchedTeamsError)
async def unmatched_teams_handler(_request: Request, exc: UnmatchedTeamsError) -> JSONResponse:
    return JSONResponse(
        status_code=422, content={"detail": str(exc), "unmatched_teams": exc.names}
    )


@app.exception_handler(BacktestBusyError)
async def backtest_busy_handler(_request: Request, exc: BacktestBusyError) -> JSONResponse:
    return JSONResponse(status_code=409, content={"detail": str(exc)})


@app.exception_handler(BacktestError)
async def backtest_error_handler(_request: Request, exc: BacktestError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.exception_handler(PredictionError)
async def prediction_error_handler(_request: Request, exc: PredictionError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(MissingApiKeyError)
async def missing_key_handler(_request: Request, exc: MissingApiKeyError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(FootballDataApiError)
async def upstream_error_handler(_request: Request, exc: FootballDataApiError) -> JSONResponse:
    return JSONResponse(status_code=502, content={"detail": str(exc)})


api_router = APIRouter(prefix="/api")
api_router.include_router(health.router)
api_router.include_router(seasons.router)
api_router.include_router(teams.router)
api_router.include_router(matches.router)
api_router.include_router(fixtures.router)
api_router.include_router(competition.router)
api_router.include_router(backtests.router)
api_router.include_router(predictions.router)
api_router.include_router(news.router)
api_router.include_router(paper_bets.router)
api_router.include_router(understat.router)
app.include_router(api_router)


