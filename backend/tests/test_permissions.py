"""Role-based access control.

The invariant that matters most for this project: an Operator or a Viewer can
never send a flight command. It is asserted here at the matrix level, and once
the drone command routes exist (Phase 5) the same roles are asserted against the
live route in tests/test_drone_commands.py.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.permissions import (
    FORBIDDEN,
    ROLE_PERMISSIONS,
    Permission,
    has_permission,
    permissions_for,
)
from app.models.audit import AuditLog
from app.models.enums import AuditAction, Role
from app.models.identity import User
from tests.conftest import API, PASSWORDS


# --------------------------------------------------------------------------
# The matrix itself
# --------------------------------------------------------------------------
@pytest.mark.parametrize("role", [Role.OPERATOR, Role.VIEWER])
def test_operators_and_viewers_can_never_send_flight_commands(role: Role) -> None:
    assert not has_permission(role, Permission.DRONE_COMMAND)
    assert not has_permission(role, Permission.MISSION_CONTROL)


@pytest.mark.parametrize("role", [Role.ADMIN, Role.COMMANDER])
def test_admin_and_commander_may_send_flight_commands(role: Role) -> None:
    assert has_permission(role, Permission.DRONE_COMMAND)


def test_forbidden_sets_are_respected(role: Role = Role.OPERATOR) -> None:
    for checked_role, banned in FORBIDDEN.items():
        overlap = ROLE_PERMISSIONS[checked_role] & banned
        assert not overlap, f"{checked_role} must never hold {overlap}"


def test_only_admin_manages_users_and_drone_registry() -> None:
    for permission in (Permission.USER_MANAGE, Permission.DRONE_REGISTER):
        holders = {r for r in Role if has_permission(r, permission)}
        assert holders == {Role.ADMIN}, f"{permission} should be Admin-only, got {holders}"


def test_every_role_can_at_least_watch() -> None:
    for role in Role:
        for permission in (
            Permission.DRONE_READ,
            Permission.MISSION_READ,
            Permission.ALERT_READ,
            Permission.DETECTION_READ,
        ):
            assert has_permission(role, permission), f"{role} cannot {permission}"


def test_privileges_are_strictly_nested() -> None:
    """Viewer ⊂ Operator ⊂ Commander ⊂ Admin, so no role is a surprise sideways grant."""
    assert ROLE_PERMISSIONS[Role.VIEWER] < ROLE_PERMISSIONS[Role.OPERATOR]
    assert ROLE_PERMISSIONS[Role.OPERATOR] < ROLE_PERMISSIONS[Role.COMMANDER]
    assert ROLE_PERMISSIONS[Role.COMMANDER] < ROLE_PERMISSIONS[Role.ADMIN]


def test_admin_holds_every_declared_permission() -> None:
    assert ROLE_PERMISSIONS[Role.ADMIN] == frozenset(Permission)


# --------------------------------------------------------------------------
# Enforcement on live routes
# --------------------------------------------------------------------------
@pytest.mark.parametrize("role", [Role.COMMANDER, Role.OPERATOR, Role.VIEWER])
def test_non_admins_cannot_list_or_create_users(
    client: TestClient, as_role, role: Role
) -> None:
    headers = as_role(role)
    assert client.get(f"{API}/users", headers=headers).status_code == 403
    created = client.post(
        f"{API}/users",
        headers=headers,
        json={
            "email": "sneaky@skyguard.local",
            "full_name": "Sneaky",
            "password": "Sneaky!Pass2026",
            "role": "ADMIN",
        },
    )
    assert created.status_code == 403


def test_admin_can_list_and_create_users(client: TestClient, as_role) -> None:
    headers = as_role(Role.ADMIN)
    listing = client.get(f"{API}/users", headers=headers)
    assert listing.status_code == 200
    assert listing.json()["total"] >= 1

    created = client.post(
        f"{API}/users",
        headers=headers,
        json={
            "email": "New.Operator@Skyguard.Local",
            "full_name": "New Operator",
            "password": "FreshStart!2026",
            "role": "OPERATOR",
        },
    )
    assert created.status_code == 201, created.text
    assert created.json()["email"] == "new.operator@skyguard.local"


@pytest.mark.parametrize("role", [Role.OPERATOR, Role.VIEWER])
def test_operators_and_viewers_cannot_read_the_audit_log(
    client: TestClient, as_role, role: Role
) -> None:
    assert client.get(f"{API}/audit", headers=as_role(role)).status_code == 403


@pytest.mark.parametrize("role", [Role.ADMIN, Role.COMMANDER])
def test_admin_and_commander_can_read_the_audit_log(
    client: TestClient, as_role, role: Role
) -> None:
    assert client.get(f"{API}/audit", headers=as_role(role)).status_code == 200


def test_a_refused_request_is_written_to_the_audit_log(
    client: TestClient, db: Session, as_role, users: dict[Role, User]
) -> None:
    assert client.get(f"{API}/users", headers=as_role(Role.VIEWER)).status_code == 403

    entry = db.scalar(
        select(AuditLog)
        .where(AuditLog.action == AuditAction.PERMISSION_DENIED)
        .order_by(AuditLog.id.desc())
    )
    assert entry is not None
    assert entry.success is False
    assert entry.actor_email == users[Role.VIEWER].email
    assert entry.actor_role == "VIEWER"
    assert entry.detail is not None
    assert entry.detail["path"].endswith("/users")
    assert "user:manage" in entry.detail["missing"]


def test_denial_message_names_the_role_and_the_missing_permission(
    client: TestClient, as_role
) -> None:
    response = client.get(f"{API}/users", headers=as_role(Role.OPERATOR))
    detail = response.json()["detail"]
    assert "Operator" in detail
    assert "user:manage" in detail


def test_permissions_endpoint_matches_the_matrix(client: TestClient, as_role) -> None:
    for role in Role:
        body = client.get(f"{API}/auth/me", headers=as_role(role)).json()
        assert body["permissions"] == permissions_for(role)


def test_protected_routes_reject_anonymous_callers(client: TestClient) -> None:
    for method, path in (
        ("get", f"{API}/users"),
        ("post", f"{API}/users"),
        ("get", f"{API}/audit"),
        ("get", f"{API}/auth/me"),
        ("post", f"{API}/auth/logout"),
    ):
        kwargs = {"json": {}} if method == "post" else {}
        response = getattr(client, method)(path, **kwargs)
        assert response.status_code == 401, f"{method.upper()} {path} was not protected"


def test_admin_cannot_demote_or_disable_their_own_account(
    client: TestClient, as_role, users: dict[Role, User]
) -> None:
    headers = as_role(Role.ADMIN)
    admin_id = users[Role.ADMIN].id

    demote = client.patch(f"{API}/users/{admin_id}", headers=headers, json={"role": "VIEWER"})
    assert demote.status_code == 409
    assert "your own role" in demote.json()["detail"].lower()

    disable = client.patch(
        f"{API}/users/{admin_id}", headers=headers, json={"is_active": False}
    )
    assert disable.status_code == 409


def test_deactivating_a_user_ends_their_session_at_once(
    client: TestClient, as_role, users: dict[Role, User]
) -> None:
    victim = users[Role.VIEWER]
    victim_headers = {
        "Authorization": "Bearer "
        + client.post(
            f"{API}/auth/login",
            json={"email": victim.email, "password": PASSWORDS[Role.VIEWER]},
        ).json()["access_token"]
    }
    assert client.get(f"{API}/auth/me", headers=victim_headers).status_code == 200

    disabled = client.patch(
        f"{API}/users/{victim.id}", headers=as_role(Role.ADMIN), json={"is_active": False}
    )
    assert disabled.status_code == 200

    assert client.get(f"{API}/auth/me", headers=victim_headers).status_code in (401, 403)
