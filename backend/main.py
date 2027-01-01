"""FastAPI application factory and executable entry point."""

from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend import __version__
from backend.api.routes import router
from backend.config import Settings
from backend.db import init_schema
from backend.errors import BackendError
from backend.schemas import ErrorResponse
from backend.services.indexing import IndexingService
from backend.services.model_registry import ModelRegistry


logger = logging.getLogger("audioquest.backend")


class RequestIdMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        request.state.request_id = request_id
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        logger.info("request method=%s path=%s status=%s request_id=%s", request.method, request.url.path, response.status_code, request_id)
        return response


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings.storage_root.mkdir(parents=True, exist_ok=True)
        settings.index_root.mkdir(parents=True, exist_ok=True)
        if settings.auto_create_schema:
            init_schema(settings)
        yield

    app = FastAPI(title=settings.app_name, version=__version__, description="AudioQuest product backend foundation; research inference remains separate and calibration-gated.", lifespan=lifespan)
    app.state.settings = settings
    app.state.model_registry = ModelRegistry(settings)
    app.state.indexing_service = IndexingService(settings)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Range", "X-Request-ID"],
        expose_headers=["Accept-Ranges", "Content-Range", "Content-Length", "X-Request-ID"],
    )
    app.add_middleware(RequestIdMiddleware)
    app.include_router(router, prefix=settings.api_prefix)

    @app.exception_handler(BackendError)
    async def backend_error_handler(request: Request, exc: BackendError):
        return JSONResponse(status_code=exc.status_code, content=ErrorResponse(code=exc.code, message=exc.message, request_id=getattr(request.state, "request_id", None), details=exc.details).model_dump())

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        return JSONResponse(status_code=422, content=ErrorResponse(code="validation_error", message="Request validation failed.", request_id=getattr(request.state, "request_id", None), details=exc.errors()).model_dump())

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, exc: StarletteHTTPException):
        return JSONResponse(status_code=exc.status_code, content=ErrorResponse(code="http_error", message=str(exc.detail), request_id=getattr(request.state, "request_id", None)).model_dump())

    return app


app = create_app()
