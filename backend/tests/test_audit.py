"""The audit log: what gets recorded, and that it cannot be rewritten."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, text
from sqlalchemy.exc import DatabaseError
from sqlalchemy.orm import Session

from app.db.session import engine
from app.models.audit import AuditLog
from app.models.enums import AuditAction, Role
from app.models.identity import User
from tests.conftest import API, PASSWORDS, auth_headers


# --------------------------------------------------------------------------
# Immutability
# --------------------------------------------------------------------------
def test_the_api_exposes_no_way_to_write_to_the_audit_log(client: TestClient) -> None:
    from app.main import app

    audit_routes = [
        (sorted(m for m in (r.methods or []) if m != "HEAD"), r.path)
        for r in app.routes
        if "/audit" in getattr(r, "path", "")
    ]
    assert audit_routes, "expected at least one audit route to exist"
    for methods, path in audit_routes:
        assert methods == ["GET"], f"{path} exposes {methods}; audit must be read-only"


def test_updating_an_audit_row_is_refused_by_the_database(
    client: TestClient, db: Session, users: dict[Role, User]
) -> None:
    auth_headers(client, users[Role.ADMIN])  # generates a LOGIN_SUCCESS row
    row_id = db.scalar(select(AuditLog.id).order_by(AuditLog.id.desc()))
    assert row_id is not None

    with engine.connect() as conn:
        with pytest.raises(DatabaseError) as caught:
            conn.execute(
                text("UPDATE audit_logs SET summary = :s WHERE id = :i"),
                {"s": "tampered", "i": row_id},
            )
            conn.commit()
    assert "append-only" in str(caught.value)

    db.expire_all()
    assert db.get(AuditLog, row_id).summary != "tampered"


def test_deleting_an_audit_row_is_refused_by_the_database(
    client: TestClient, db: Session, users: dict[Role, User]
) -> None:
    auth_headers(client, users[Role.ADMIN])
    row_id = db.scalar(select(AuditLog.id).order_by(AuditLog.id.desc()))

    with engine.connect() as conn:
        with pytest.raises(DatabaseError) as caught:
            conn.execute(text("DELETE FROM audit_logs WHERE id = :i"), {"i": row_id})
            conn.commit()
    assert "append-only" in str(caught.value)

    db.expire_all()
    assert db.get(AuditLog, row_id) is not None


# --------------------------------------------------------------------------
# What gets recorded
# --------------------------------------------------------------------------
def test_successful_login_is_recorded_with_who_and_from_where(
    client: TestClient, db: Session, users: dict[Role, User]
) -> None:
    auth_headers(client, users[Role.COMMANDER])
    entry = db.scalar(
        select(AuditLog)
        .where(AuditLog.action == AuditAction.LOGIN_SUCCESS)
        .order_by(AuditLog.id.desc())
    )
    assert entry is not None
    assert entry.actor_user_id == users[Role.COMMANDER].id
    assert entry.actor_role == "COMMANDER"
    assert entry.success is True
    assert entry.ip_address is not None
    assert entry.created_at is not None


def test_failed_login_is_recorded_without_leaking_the_password(
    client: TestClient, db: Session, users: dict[Role, User]
) -> None:
    secret = "ThisIsTheWrongPassword!99"
    client.post(
        f"{API}/auth/login", json={"email": users[Role.VIEWER].email, "password": secret}
    )
    entry = db.scalar(
        select(AuditLog)
        .where(AuditLog.action == AuditAction.LOGIN_FAILURE)
        .order_by(AuditLog.id.desc())
    )
    assert entry is not None
    assert entry.success is False
    assert secret not in entry.summary
    assert secret not in str(entry.detail)


def test_login_failure_for_an_unknown_address_is_still_recorded(
    client: TestClient, db: Session
) -> None:
    client.post(
        f"{API}/auth/login", json={"email": "ghost@skyguard.local", "password": "Whatever!123"}
    )
    entry = db.scalar(
        select(AuditLog)
        .where(AuditLog.action == AuditAction.LOGIN_FAILURE)
        .order_by(AuditLog.id.desc())
    )
    assert entry is not None
    assert entry.actor_user_id is None
    assert entry.actor_email == "ghost@skyguard.local"


def test_logout_and_user_creation_are_recorded(
    client: TestClient, db: Session, users: dict[Role, User]
) -> None:
    headers = auth_headers(client, users[Role.ADMIN])
    client.post(
        f"{API}/users",
        headers=headers,
        json={
            "email": "audited@skyguard.local",
            "full_name": "Audited Person",
            "password": "Zx7!LogKeeper2026",
            "role": "VIEWER",
        },
    )
    client.post(f"{API}/auth/logout", headers=headers)

    recorded = set(db.scalars(select(AuditLog.action)))
    assert AuditAction.USER_CREATED in recorded
    assert AuditAction.LOGOUT in recorded


def test_a_password_containing_the_users_own_name_is_refused(
    client: TestClient, users: dict[Role, User]
) -> None:
    """Guessable passwords are rejected at creation, not just at login."""
    response = client.post(
        f"{API}/users",
        headers=auth_headers(client, users[Role.ADMIN]),
        json={
            "email": "audited@skyguard.local",
            "full_name": "Audited Person",
            "password": "AuditedPass!2026",
            "role": "VIEWER",
        },
    )
    assert response.status_code == 400
    assert "name" in response.json()["detail"].lower()


# --------------------------------------------------------------------------
# Reading it back
# --------------------------------------------------------------------------
def test_audit_search_filters_by_action(
    client: TestClient, users: dict[Role, User]
) -> None:
    headers = auth_headers(client, users[Role.ADMIN])
    client.post(
        f"{API}/auth/login", json={"email": users[Role.VIEWER].email, "password": "Wrong!1234"}
    )

    response = client.get(f"{API}/audit", headers=headers, params={"action": "LOGIN_FAILURE"})
    assert response.status_code == 200
    body = response.json()
    assert body["total"] >= 1
    assert all(item["action"] == "LOGIN_FAILURE" for item in body["items"])


def test_audit_search_filters_by_success_flag(
    client: TestClient, users: dict[Role, User]
) -> None:
    headers = auth_headers(client, users[Role.ADMIN])
    client.post(
        f"{API}/auth/login", json={"email": users[Role.VIEWER].email, "password": "Wrong!1234"}
    )
    response = client.get(f"{API}/audit", headers=headers, params={"success": "false"})
    assert response.status_code == 200
    assert all(item["success"] is False for item in response.json()["items"])


def test_audit_entries_come_back_newest_first(
    client: TestClient, users: dict[Role, User]
) -> None:
    headers = auth_headers(client, users[Role.ADMIN])
    items = client.get(f"{API}/audit", headers=headers).json()["items"]
    ids = [item["id"] for item in items]
    assert ids == sorted(ids, reverse=True)


def test_audit_actions_endpoint_lists_every_action(
    client: TestClient, users: dict[Role, User]
) -> None:
    headers = auth_headers(client, users[Role.ADMIN])
    listed = client.get(f"{API}/audit/actions", headers=headers).json()
    assert set(listed) == {str(a) for a in AuditAction}
