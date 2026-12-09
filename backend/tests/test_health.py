from fastapi.testclient import TestClient

from app.core.database import get_db
from app.main import app


class _OkSession:
    def execute(self, *_args, **_kwargs):
        return None


class _FailingSession:
    def execute(self, *_args, **_kwargs):
        raise RuntimeError("connection refused")


def _client(session) -> TestClient:
    app.dependency_overrides[get_db] = lambda: session
    return TestClient(app)


def teardown_function() -> None:
    app.dependency_overrides.clear()


def test_health_ok() -> None:
    resp = _client(_OkSession()).get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "db": "ok"}


def test_health_db_error() -> None:
    resp = _client(_FailingSession()).get("/api/health")
    body = resp.json()
    assert resp.status_code == 200
    assert body["status"] == "ok"
    assert body["db"] == "error"
    assert "connection refused" in body["message"]
