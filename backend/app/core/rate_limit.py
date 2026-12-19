"""Per-client rate limiting, expressed as a FastAPI dependency.

Two pitfalls this module exists to avoid, both of which silently turn a request
body into a query parameter under ``from __future__ import annotations``:

* slowapi's ``@limiter.limit`` decorator keeps the endpoint's signature via
  ``functools.wraps`` but not its ``__globals__``, so FastAPI cannot resolve the
  route's string annotations.
* A *class instance* used as a dependency has no ``__globals__`` either, so
  FastAPI cannot resolve ``__call__``'s annotations.

A closure returned by a factory has both, which is why that is the shape used
here (and by ``app.api.deps.require``).

Keyed on the socket address. ``X-Forwarded-For`` is deliberately NOT trusted: in
this on-premises deployment nothing proxies the API, so an attacker could
otherwise forge the header and sidestep the limit entirely.
"""
from __future__ import annotations

from collections.abc import Callable

from fastapi import HTTPException, status
from limits import parse
from limits.storage import MemoryStorage
from limits.strategies import MovingWindowRateLimiter
from starlette.requests import Request
from starlette.responses import Response

from app.core.config import settings

_storage = MemoryStorage()
_strategy = MovingWindowRateLimiter(_storage)


def client_key(request: Request) -> str:
    if request.client and request.client.host:
        return request.client.host
    return "anonymous"


def reset() -> None:
    """Drop every counter. Used by tests; never called by the application."""
    _storage.reset()


def check(request: Request, response: Response, *, limit: str, scope: str) -> None:
    """Count one hit against ``scope`` for this client; raise 429 when over."""
    item = parse(limit)
    identifiers = (scope, client_key(request))
    allowed = _strategy.hit(item, *identifiers)
    window_reset, remaining = _strategy.get_window_stats(item, *identifiers)

    response.headers["X-RateLimit-Limit"] = str(item.amount)
    response.headers["X-RateLimit-Remaining"] = str(max(remaining, 0))
    response.headers["X-RateLimit-Reset"] = str(int(window_reset))

    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Too many requests. Please wait a moment and try again (limit: {item}).",
            headers={"Retry-After": str(max(int(window_reset), 1))},
        )


def rate_limit(limit: str, scope: str, *, enabled: bool | None = None) -> Callable[..., None]:
    """Build a dependency enforcing ``limit`` per client for one named bucket.

    Usage::

        @router.post("/login", dependencies=[Depends(login_rate_limit)])
    """
    # Tests and the offline demo must not fail because of a leftover counter.
    active = (settings.environment != "test") if enabled is None else enabled

    def _dependency(request: Request, response: Response) -> None:
        if not active:
            return
        check(request, response, limit=limit, scope=scope)

    return _dependency


# Shared instances, so each bucket's limit is declared in exactly one place.
login_rate_limit = rate_limit(settings.rate_limit_login, "login")
refresh_rate_limit = rate_limit("30/minute", "refresh")
password_change_rate_limit = rate_limit("5/minute", "password-change")

DEFAULT_LIMIT = settings.rate_limit_default
DEFAULT_ENABLED = settings.environment != "test"
