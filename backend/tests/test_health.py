"""Health endpoint tests.

`test_health_with_database` needs a local MongoDB on the configured URI and is
skipped (not silently passed) when none is reachable.
"""

import socket

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def _mongo_reachable(host: str = "localhost", port: int = 27017) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


@pytest.mark.skipif(not _mongo_reachable(), reason="local MongoDB not running")
def test_health_with_database():
    app = create_app(Settings(app_env="test", mongodb_db="mba_test"))
    with TestClient(app) as client:
        res = client.get("/api/v1/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert body["environment"] == "test"
    assert res.headers["X-Request-ID"]


def test_health_reports_unavailable_database():
    # Port 1 is never a MongoDB server: the API must report this honestly with 503.
    app = create_app(
        Settings(app_env="test", mongodb_uri="mongodb://localhost:1", mongodb_timeout_ms=300)
    )
    with TestClient(app) as client:
        res = client.get("/api/v1/health")
    assert res.status_code == 503
    assert res.json()["database"] == "unavailable"


def test_unknown_route_uses_error_shape():
    app = create_app(Settings(app_env="test"))
    with TestClient(app) as client:
        res = client.get("/api/v1/does-not-exist")
    assert res.status_code == 404
    assert res.json()["error"]["code"] == "not_found"
