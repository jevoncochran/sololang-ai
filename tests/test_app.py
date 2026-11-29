from fastapi import APIRouter, Depends
from fastapi.testclient import TestClient

from sololang_ai.auth import require_service_token
from sololang_ai.config import Settings
from sololang_ai.main import create_app

from .conftest import TOKEN


def make_client(settings: Settings) -> TestClient:
    app = create_app(settings)

    # There are no real endpoints yet, so mount a throwaway protected route to prove the
    # auth dependency works. Real routers will be mounted the same way.
    router = APIRouter(dependencies=[Depends(require_service_token)])

    @router.get("/_protected")
    async def protected() -> dict[str, str]:
        return {"ok": "yes"}

    app.include_router(router)
    return TestClient(app)


def test_health_needs_no_auth(settings: Settings) -> None:
    response = make_client(settings).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_protected_route_rejects_missing_token(settings: Settings) -> None:
    assert make_client(settings).get("/_protected").status_code == 401


def test_protected_route_rejects_wrong_token(settings: Settings) -> None:
    response = make_client(settings).get("/_protected", headers={"X-Service-Token": "nope"})
    assert response.status_code == 401


def test_protected_route_accepts_correct_token(settings: Settings) -> None:
    response = make_client(settings).get("/_protected", headers={"X-Service-Token": TOKEN})
    assert response.status_code == 200
