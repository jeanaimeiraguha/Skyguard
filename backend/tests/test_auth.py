"""Sign-in, token rotation and session lifecycle."""
from __future__ import annotations

from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.security import utcnow
from app.models.enums import AuditAction, Role
from app.models.audit import AuditLog
from app.models.identity import RefreshToken, User
from tests.conftest import API, PASSWORDS, auth_headers, login, make_user


def test_login_returns_a_usable_token_pair(client: TestClient, users: dict[Role, User]) -> None:
    body = login(client, users[Role.COMMANDER].email, PASSWORDS[Role.COMMANDER])
    assert body["token_type"] == "bearer"
    assert body["access_token"] and body["refresh_token"]
    assert body["access_token"] != body["refresh_token"]

    me = client.get(
        f"{API}/auth/me", headers={"Authorization": f"Bearer {body['access_token']}"}
    )
    assert me.status_code == 200
    assert me.json()["user"]["role"] == "COMMANDER"
    assert "drone:command" in me.json()["permissions"]


def test_wrong_password_and_unknown_email_are_indistinguishable(
    client: TestClient, users: dict[Role, User]
) -> None:
    wrong = client.post(
        f"{API}/auth/login",
        json={"email": users[Role.VIEWER].email, "password": "NotTheRightOne!99"},
    )
    unknown = client.post(
        f"{API}/auth/login",
        json={"email": "nobody@test.local", "password": "NotTheRightOne!99"},
    )
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json()["detail"] == unknown.json()["detail"]


def test_account_locks_after_repeated_failures(
    client: TestClient, db: Session, users: dict[Role, User]
) -> None:
    email = users[Role.OPERATOR].email
    for _ in range(5):
        assert (
            client.post(
                f"{API}/auth/login", json={"email": email, "password": "WrongWrong!123"}
            ).status_code
            == 401
        )

    locked = client.post(
        f"{API}/auth/login", json={"email": email, "password": PASSWORDS[Role.OPERATOR]}
    )
    assert locked.status_code == 423
    assert "locked" in locked.json()["detail"].lower()

    db.expire_all()
    user = db.scalar(select(User).where(User.email == email))
    assert user is not None and user.locked_until is not None
    assert user.locked_until > utcnow()


def test_deactivated_account_cannot_sign_in(client: TestClient, db: Session) -> None:
    user = make_user(db, Role.VIEWER, email="gone@test.local", is_active=False)
    response = client.post(
        f"{API}/auth/login", json={"email": user.email, "password": PASSWORDS[Role.VIEWER]}
    )
    assert response.status_code == 403
    assert "deactivated" in response.json()["detail"].lower()


def test_refresh_rotates_the_token(client: TestClient, users: dict[Role, User]) -> None:
    first = login(client, users[Role.VIEWER].email, PASSWORDS[Role.VIEWER])
    second = client.post(
        f"{API}/auth/refresh", json={"refresh_token": first["refresh_token"]}
    )
    assert second.status_code == 200
    assert second.json()["refresh_token"] != first["refresh_token"]


def test_replaying_a_spent_refresh_token_kills_the_session(
    client: TestClient, db: Session, users: dict[Role, User]
) -> None:
    first = login(client, users[Role.VIEWER].email, PASSWORDS[Role.VIEWER])
    rotated = client.post(f"{API}/auth/refresh", json={"refresh_token": first["refresh_token"]})
    assert rotated.status_code == 200

    replay = client.post(f"{API}/auth/refresh", json={"refresh_token": first["refresh_token"]})
    assert replay.status_code == 401
    assert "security" in replay.json()["detail"].lower()

    # The successor token is revoked too, so the thief gains nothing.
    after = client.post(
        f"{API}/auth/refresh", json={"refresh_token": rotated.json()["refresh_token"]}
    )
    assert after.status_code == 401

    actions = set(db.scalars(select(AuditLog.action)))
    assert AuditAction.TOKEN_REUSE_DETECTED in actions


def test_expired_refresh_token_is_rejected(
    client: TestClient, db: Session, users: dict[Role, User]
) -> None:
    tokens = login(client, users[Role.VIEWER].email, PASSWORDS[Role.VIEWER])
    stored = db.scalars(select(RefreshToken)).all()[-1]
    stored.expires_at = utcnow() - timedelta(seconds=1)
    db.commit()

    response = client.post(f"{API}/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
    assert response.status_code == 401
    assert "expired" in response.json()["detail"].lower()


def test_logout_invalidates_the_access_token_immediately(
    client: TestClient, users: dict[Role, User]
) -> None:
    tokens = login(client, users[Role.COMMANDER].email, PASSWORDS[Role.COMMANDER])
    headers = {"Authorization": f"Bearer {tokens['access_token']}"}
    assert client.get(f"{API}/auth/me", headers=headers).status_code == 200

    assert client.post(f"{API}/auth/logout", headers=headers).status_code == 200

    after = client.get(f"{API}/auth/me", headers=headers)
    assert after.status_code == 401
    assert "session has ended" in after.json()["detail"].lower()


def test_a_refresh_token_cannot_be_used_as_an_access_token(
    client: TestClient, users: dict[Role, User]
) -> None:
    tokens = login(client, users[Role.ADMIN].email, PASSWORDS[Role.ADMIN])
    response = client.get(
        f"{API}/auth/me", headers={"Authorization": f"Bearer {tokens['refresh_token']}"}
    )
    assert response.status_code == 401
    assert "expected an access token" in response.json()["detail"]


@pytest.mark.parametrize(
    "token", ["", "not-a-jwt", "a.b.c", "Bearer", "x" * 40]
)
def test_malformed_tokens_are_rejected(client: TestClient, token: str) -> None:
    response = client.get(f"{API}/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 401


def test_missing_authorization_header_is_rejected(client: TestClient) -> None:
    assert client.get(f"{API}/auth/me").status_code == 401


def test_changing_own_password_ends_every_session(
    client: TestClient, users: dict[Role, User]
) -> None:
    headers = auth_headers(client, users[Role.OPERATOR])
    response = client.post(
        f"{API}/auth/change-password",
        headers=headers,
        json={
            "current_password": PASSWORDS[Role.OPERATOR],
            "new_password": "BrandNewPass!2026",
        },
    )
    assert response.status_code == 200
    assert client.get(f"{API}/auth/me", headers=headers).status_code == 401

    fresh = login(client, users[Role.OPERATOR].email, "BrandNewPass!2026")
    assert fresh["access_token"]


def test_change_password_rejects_a_weak_new_password(
    client: TestClient, users: dict[Role, User]
) -> None:
    headers = auth_headers(client, users[Role.OPERATOR])
    response = client.post(
        f"{API}/auth/change-password",
        headers=headers,
        json={"current_password": PASSWORDS[Role.OPERATOR], "new_password": "alllowercase1"},
    )
    assert response.status_code == 400
    assert "uppercase" in response.json()["detail"]


def test_change_password_requires_the_correct_current_password(
    client: TestClient, users: dict[Role, User]
) -> None:
    headers = auth_headers(client, users[Role.OPERATOR])
    response = client.post(
        f"{API}/auth/change-password",
        headers=headers,
        json={"current_password": "WrongCurrent!1", "new_password": "BrandNewPass!2026"},
    )
    assert response.status_code == 400
