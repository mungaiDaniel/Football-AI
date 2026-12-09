import httpx
import pytest
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.core.database import engine


@pytest.fixture(autouse=True)
def no_real_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any test that tries to make a real HTTP request (MockTransport is unaffected)."""

    def blocked(self, request):  # noqa: ANN001
        raise AssertionError(f"test attempted a real network call: {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", blocked)


@pytest.fixture
def db():
    """A session whose work is rolled back, so the real tables are never changed.

    Skips the test when the database is unreachable. Code under test may flush or even
    commit: a commit only releases a savepoint, never the outer rollback.
    """
    try:
        connection = engine.connect()
    except OperationalError as exc:
        pytest.skip(f"database not reachable: {exc.orig}")
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()


@pytest.fixture(autouse=True)
def no_real_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Same for the `requests` library (penaltyblog's scrapers use it)."""
    import requests

    def blocked(self, method, url, *args, **kwargs):  # noqa: ANN001
        raise AssertionError(f"test attempted a real network call: {url}")

    monkeypatch.setattr(requests.Session, "request", blocked)
