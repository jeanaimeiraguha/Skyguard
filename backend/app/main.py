"""Application entry point.

Run locally with::

    uvicorn app.main:app --reload --port 8000
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.api.router import api_router
from app.core.config import settings
from app.core import rate_limit
from app.db import bootstrap
from app.services.drone_link import manager as link_manager
from app.ws.routes import router as ws_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
)
log = logging.getLogger("skyguard")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if settings.environment != "test":
        created = bootstrap.run()
        if created:
            log.info("Seeded %d account(s) on first run", len(created))
    log.info(
        "%s starting in %s mode (database: %s)",
        settings.app_name,
        settings.environment,
        "sqlite" if settings.is_sqlite else "postgresql",
    )
    # The watchdog is what turns a missing heartbeat into a visible Offline
    # warning, so it runs for the whole life of the process.
    await link_manager.start_watchdog()
    try:
        yield
    finally:
        await link_manager.stop_watchdog()
        await link_manager.disconnect_all()
        log.info("Shutting down")


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description=(
        "Offline-capable drone detection and command dashboard for defence and "
        "emergency forces. Observation and reporting only: no weapon, targeting "
        "or strike capability."
    ),
    lifespan=lifespan,
    docs_url="/api/docs",
    redoc_url=None,
    openapi_url="/api/openapi.json",
)

# Host header validation blocks DNS-rebinding against an operator's browser.
app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["localhost", "127.0.0.1", "testserver", "backend", "*.local"]
    if settings.environment != "prod"
    else ["localhost", "127.0.0.1", "backend"],
)

# Credentials are sent in the Authorization header, not cookies, so CSRF is not
# reachable through the browser's ambient authority. The origin list is still
# explicit (never "*") so a hostile page cannot read responses.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
    max_age=600,
)


@app.middleware("http")
async def global_rate_limit(request: Request, call_next):
    """A coarse per-client ceiling on top of the stricter per-route limits.

    Health and readiness probes are exempt: a container orchestrator polling
    them must never be throttled into reporting the service as unhealthy.
    """
    if request.url.path in ("/health", f"{settings.api_prefix}/health",
                            f"{settings.api_prefix}/ready"):
        return await call_next(request)
    if not rate_limit.DEFAULT_ENABLED:
        return await call_next(request)
    probe = Response()
    try:
        rate_limit.check(
            request, probe, limit=rate_limit.DEFAULT_LIMIT, scope="default"
        )
    except HTTPException as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail},
            headers=exc.headers or {},
        )
    response = await call_next(request)
    for header, value in probe.headers.items():
        response.headers.setdefault(header, value)
    return response


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault(
        "Permissions-Policy", "geolocation=(), microphone=(), camera=(self)"
    )
    # The API returns JSON only; a strict CSP means an injected string cannot be
    # executed if a browser is ever pointed straight at a response body.
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'none'; frame-ancestors 'none'; base-uri 'none'",
    )
    return response


@app.exception_handler(RequestValidationError)
async def validation_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    """Readable field errors, with submitted values stripped out of the response."""
    problems = [
        {
            "field": ".".join(str(p) for p in err.get("loc", []) if p != "body") or "body",
            "problem": err.get("msg", "is invalid"),
        }
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": "Some of the details sent were not valid.", "problems": problems},
    )


app.include_router(api_router, prefix=settings.api_prefix)
app.include_router(ws_router)


@app.get("/", include_in_schema=False)
def root() -> dict:
    return {
        "app": settings.app_name,
        "docs": "/api/docs",
        "api": settings.api_prefix,
        "scope": "observation and reporting only; no weapon or targeting capability",
    }
