"""FastAPI application: `uvicorn api.main:app --reload`."""

from __future__ import annotations

from fastapi import FastAPI

from revert_core.config import APP_VERSION, get_settings
from revert_core.logging import configure_logging


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    app = FastAPI(title="Revert API", version=APP_VERSION)

    @app.get("/healthz", tags=["meta"])
    def healthz() -> dict[str, str]:
        """Liveness probe: the process is up. Does not check dependencies."""
        return {"status": "ok", "version": APP_VERSION}

    return app


app = create_app()
