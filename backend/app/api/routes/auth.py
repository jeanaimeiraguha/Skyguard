"""Sign in, refresh, sign out, and 'who am I'."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from app.api.deps import Principal, get_principal
from app.core.permissions import permissions_for
from app.core.rate_limit import (
    login_rate_limit,
    password_change_rate_limit,
    refresh_rate_limit,
)
from app.db.session import get_db
from app.schemas.auth import (
    ChangePasswordRequest,
    CurrentUser,
    LoginRequest,
    RefreshRequest,
    TokenPair,
)
from app.schemas.common import Message
from app.services import auth as auth_service
from app.services import users as user_service

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post(
    "/login",
    response_model=TokenPair,
    summary="Sign in and receive a token pair",
    dependencies=[Depends(login_rate_limit)],
)
def login(request: Request, payload: LoginRequest, db: Session = Depends(get_db)) -> TokenPair:
    try:
        _user, access, refresh, expires = auth_service.login(
            db, email=payload.email, password=payload.password, request=request
        )
    except auth_service.AuthError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.message) from exc
    return TokenPair(access_token=access, refresh_token=refresh, expires_at=expires)


@router.post(
    "/refresh",
    response_model=TokenPair,
    summary="Exchange a refresh token",
    dependencies=[Depends(refresh_rate_limit)],
)
def refresh(
    request: Request, payload: RefreshRequest, db: Session = Depends(get_db)
) -> TokenPair:
    try:
        _user, access, new_refresh, expires = auth_service.refresh(
            db, raw_token=payload.refresh_token, request=request
        )
    except auth_service.AuthError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.message) from exc
    return TokenPair(access_token=access, refresh_token=new_refresh, expires_at=expires)


@router.post("/logout", response_model=Message, summary="End the current session")
def logout(
    request: Request,
    principal: Principal = Depends(get_principal),
    db: Session = Depends(get_db),
) -> Message:
    auth_service.logout(
        db, user=principal.user, session_id=principal.session_id, request=request
    )
    return Message(detail="Signed out.")


@router.get("/me", summary="The signed-in user and their permissions")
def me(principal: Principal = Depends(get_principal)) -> dict:
    user = principal.user
    return {
        "user": CurrentUser.model_validate(user).model_dump(mode="json"),
        "permissions": permissions_for(user.role),
    }


@router.post(
    "/change-password",
    response_model=Message,
    status_code=status.HTTP_200_OK,
    summary="Change your own password (ends all your sessions)",
    dependencies=[Depends(password_change_rate_limit)],
)
def change_password(
    request: Request,
    payload: ChangePasswordRequest,
    principal: Principal = Depends(get_principal),
    db: Session = Depends(get_db),
) -> Message:
    try:
        user_service.change_own_password(
            db,
            user=principal.user,
            current_password=payload.current_password,
            new_password=payload.new_password,
            request=request,
        )
    except user_service.UserError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.message) from exc
    return Message(detail="Password changed. Please sign in again.")
