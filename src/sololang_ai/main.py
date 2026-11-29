import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .config import Settings, get_settings
from .features.extract_vocabulary.router import router as extract_vocabulary_router
from .images import InvalidImageError
from .llm.errors import LLMIncompleteError, LLMRefusalError, LLMUnavailableError


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(
        level=settings.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    app = FastAPI(title="SoloLang AI", version="0.1.0")
    app.dependency_overrides[get_settings] = lambda: settings

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    app.include_router(extract_vocabulary_router)

    # Map failures to clear HTTP errors the server can act on. `code` is stable and
    # machine-readable; `detail` is for humans and logs.
    @app.exception_handler(InvalidImageError)
    async def on_invalid_image(_: Request, exc: InvalidImageError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code, content={"code": "invalid_image", "detail": str(exc)}
        )

    @app.exception_handler(LLMRefusalError)
    async def on_refusal(_: Request, exc: LLMRefusalError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"code": "refusal", "detail": str(exc)})

    @app.exception_handler(LLMIncompleteError)
    async def on_incomplete(_: Request, exc: LLMIncompleteError) -> JSONResponse:
        return JSONResponse(status_code=502, content={"code": "incomplete", "detail": str(exc)})

    @app.exception_handler(LLMUnavailableError)
    async def on_unavailable(_: Request, exc: LLMUnavailableError) -> JSONResponse:
        return JSONResponse(
            status_code=503, content={"code": "llm_unavailable", "detail": str(exc)}
        )

    return app
