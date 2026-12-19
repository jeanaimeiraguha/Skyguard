"""The live WebSocket feed the dashboard subscribes to.

Authentication happens before the socket is accepted: the access token is passed
as a query parameter, because a browser cannot set an Authorization header on a
WebSocket handshake. The token is the same short-lived access token used
everywhere else, and the session must still be live.

Every connected dashboard receives the same messages from the same hub, which is
what makes two operators genuinely see one shared state rather than two
independently polled approximations.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect, status

from app.core.permissions import Permission, has_permission, permissions_for
from app.core.security import ACCESS_TOKEN_TYPE, TokenError, decode_token
from app.db.session import SessionLocal
from app.models.identity import User
from app.services import auth as auth_service
from app.ws.hub import hub

log = logging.getLogger(__name__)

router = APIRouter()

ALL_TOPICS = {"telemetry", "alerts", "detections", "drones", "missions", "demo"}

#: How often a ping is sent when nothing else is happening, so a dropped
#: connection is noticed rather than sitting open forever.
KEEPALIVE_SECONDS = 20.0


def _authenticate(token: str) -> User | None:
    try:
        payload = decode_token(token, expected_type=ACCESS_TOKEN_TYPE)
    except TokenError:
        return None
    try:
        user_id = int(payload["sub"])
    except (KeyError, TypeError, ValueError):
        return None

    with SessionLocal() as db:
        user = db.get(User, user_id)
        if user is None or not user.is_active:
            return None
        if not auth_service.session_is_live(
            db, session_id=payload.get("sid") or "", user_id=user.id
        ):
            return None
        db.expunge(user)
        return user


@router.websocket("/ws/live")
async def live_feed(
    websocket: WebSocket,
    token: str = Query(..., description="A valid access token"),
    topics: str = Query("telemetry,alerts,detections,drones,missions"),
) -> None:
    user = _authenticate(token)
    if user is None:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Sign-in required")
        return

    # Even a Viewer may watch; a Viewer simply cannot act. Subscribing to a topic
    # the role cannot read is refused rather than silently narrowed.
    requested = {t.strip() for t in topics.split(",") if t.strip()} & ALL_TOPICS
    if not requested:
        requested = {"telemetry", "drones"}
    if not has_permission(user.role, Permission.DRONE_READ):
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Not permitted")
        return

    await websocket.accept()
    await websocket.send_json(
        {
            "topic": "connection",
            "event": "connected",
            "user": {"id": user.id, "email": user.email, "role": str(user.role)},
            "permissions": permissions_for(user.role),
            "topics": sorted(requested),
        }
    )

    async def pump() -> None:
        async for message in hub.subscribe(requested, label=f"{user.email}"):
            await websocket.send_json(message)

    async def keepalive() -> None:
        while True:
            await asyncio.sleep(KEEPALIVE_SECONDS)
            await websocket.send_json({"topic": "connection", "event": "ping"})

    async def drain_client() -> None:
        """Read and discard anything the client sends.

        The feed is one-way by design - commands go through the authenticated
        REST routes where they are permission-checked, confirmed and audited.
        Reading here exists so a client disconnect is detected promptly.
        """
        while True:
            await websocket.receive_text()

    tasks = [
        asyncio.create_task(pump()),
        asyncio.create_task(keepalive()),
        asyncio.create_task(drain_client()),
    ]
    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        for task in done:
            with contextlib.suppress(WebSocketDisconnect, asyncio.CancelledError):
                task.result()
    except WebSocketDisconnect:  # pragma: no cover - normal client close
        pass
    except Exception:  # pragma: no cover - defensive
        log.exception("Live feed for %s failed", user.email)
    finally:
        for task in tasks:
            task.cancel()
        with contextlib.suppress(RuntimeError):
            await websocket.close()
