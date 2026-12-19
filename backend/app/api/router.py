"""Assembles every versioned API route under one router."""
from __future__ import annotations

from fastapi import APIRouter

from app.api.routes import (
    alerts,
    audit_log,
    auth,
    drones,
    health,
    missions,
    replay,
    users,
    video,
)

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(auth.router)
api_router.include_router(users.router)
api_router.include_router(drones.router)
api_router.include_router(missions.router)
api_router.include_router(alerts.router)
api_router.include_router(video.router)
api_router.include_router(replay.router)
api_router.include_router(audit_log.router)
