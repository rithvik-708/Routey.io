"""FastAPI application factory.

    uvicorn routy.main:app --port 8000
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __version__
from .api.routes import admin, chat, health, intel, jobs, models, tenancy
from .config.settings import Settings, get_settings
from .core.exceptions import GatewayError, error_type_for
from .core.logging import configure_logging
from .core.middleware import BodySizeLimitMiddleware, RequestIdMiddleware
from .gateway import Gateway

log = logging.getLogger(__name__)


def _validation_error(exc: RequestValidationError) -> GatewayError:
    errors = exc.errors()
    first = errors[0] if errors else {}
    loc = [str(p) for p in first.get("loc", ()) if p != "body"]
    param = ".".join(loc) or None
    if first.get("type") == "extra_forbidden":
        unknown = sorted({".".join(str(p) for p in e.get("loc", ()) if p != "body")
                          for e in errors if e.get("type") == "extra_forbidden"})
        return GatewayError(400, f"Unrecognized request argument(s): {', '.join(unknown)}. Routy rejects "
                                 "parameters it does not know instead of silently ignoring them; Routy-specific "
                                 "options go in the 'routy' object.", code="unsupported_parameter", param=unknown[0])
    if first.get("type") == "json_invalid":
        return GatewayError(400, "Request body is not valid JSON.", code="invalid_json")
    msg = first.get("msg", "Invalid request")
    return GatewayError(400, f"Invalid value for '{param}': {msg}" if param else msg, code="invalid_request",
                        param=param)


def create_app(settings: Settings | None = None, gateway: Gateway | None = None, **gateway_kwargs: Any) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.json_logs)
    gw = gateway or Gateway(settings, **gateway_kwargs)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await gw.startup()
        try:
            yield
        finally:
            await gw.shutdown()

    app = FastAPI(title="Routy Gateway", version=__version__, lifespan=lifespan,
                  description="OpenAI-compatible multi-provider LLM inference gateway.")
    app.state.gateway = gw

    @app.exception_handler(GatewayError)
    async def _gateway_error(_req: Request, exc: GatewayError):
        return JSONResponse(exc.to_body(), status_code=exc.status_code, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _validation(_req: Request, exc: RequestValidationError):
        err = _validation_error(exc)
        return JSONResponse(err.to_body(), status_code=err.status_code)

    @app.exception_handler(StarletteHTTPException)
    async def _http(_req: Request, exc: StarletteHTTPException):
        err = GatewayError(exc.status_code, str(exc.detail), code=None, error_type=error_type_for(exc.status_code))
        return JSONResponse(err.to_body(), status_code=exc.status_code, headers=getattr(exc, "headers", None))

    @app.exception_handler(Exception)
    async def _unhandled(_req: Request, exc: Exception):
        log.exception("unhandled error", exc_info=exc)
        err = GatewayError(500, "Internal gateway error.", code="internal_error")
        return JSONResponse(err.to_body(), status_code=500)

    app.include_router(chat.router)
    app.include_router(models.router)
    app.include_router(health.router)
    app.include_router(admin.router)
    app.include_router(tenancy.platform)
    app.include_router(tenancy.org_admin)
    app.include_router(intel.v1)
    app.include_router(intel.admin)
    app.include_router(jobs.platform)
    app.include_router(jobs.admin)

    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST", "PATCH"],
                           allow_headers=["Authorization", "Content-Type"], expose_headers=["x-request-id"])
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_request_bytes)
    app.add_middleware(RequestIdMiddleware)  # outermost: every response gets x-request-id
    return app


def __getattr__(name: str):
    # Lazily build the module-level app so importing routy.main (e.g. in tests) needs no env.
    if name == "app":
        return create_app()
    raise AttributeError(name)
