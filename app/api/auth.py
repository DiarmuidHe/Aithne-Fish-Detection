"""Signing in and out. Accounts themselves are managed with ``python -m app.manage``."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, Field, SecretStr
from sqlalchemy.orm import Session

from app.api.deps import AuthContext, current_user, require_user
from app.config import Settings, get_settings
from app.db.database import get_db
from app.db.models import User
from app.services import auth as service

router = APIRouter(prefix="/auth", tags=["auth"])


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=128)
    password: SecretStr = Field(min_length=1, max_length=service.MAX_PASSWORD_LENGTH)


class PasswordChange(BaseModel):
    current_password: SecretStr = Field(min_length=1, max_length=service.MAX_PASSWORD_LENGTH)
    new_password: SecretStr = Field(min_length=1, max_length=service.MAX_PASSWORD_LENGTH)


class UserRead(BaseModel):
    id: str
    username: str


class SessionRead(BaseModel):
    user: UserRead | None


def _signed_in(response: Response, db: Session, settings: Settings, user: User) -> SessionRead:
    response.set_cookie(
        service.cookie_name(settings), service.open_session(db, settings, user),
        max_age=int(settings.session_max_hours * 3600), path="/",
        httponly=True, secure=settings.cookie_secure, samesite="strict")
    return SessionRead(user=UserRead(id=str(user.id), username=user.username))


def _check(db: Session, settings: Settings, request: Request, username: str,
           password: SecretStr) -> User | None:
    try:
        return service.check_credentials(db, settings, username, password.get_secret_value(),
                                         request.client.host if request.client else None)
    except service.ThrottledError as exc:
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, str(exc),
                            headers={"Retry-After": str(exc.retry_after)}) from exc


@router.get("/me", response_model=SessionRead)
def me(auth: AuthContext | None = Depends(current_user)) -> SessionRead:
    """Who is signed in. Nobody is an answer here, not an error."""

    return SessionRead(user=UserRead(id=str(auth.user_id), username=auth.username)
                       if auth else None)


@router.post("/login", response_model=SessionRead)
def login(payload: LoginRequest, request: Request, response: Response,
          previous: AuthContext | None = Depends(current_user), db: Session = Depends(get_db),
          settings: Settings = Depends(get_settings)) -> SessionRead:
    user = _check(db, settings, request, payload.username, payload.password)
    if user is None:
        # One answer for every cause, so it cannot be used to find accounts.
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "The username or password is incorrect.")
    if previous is not None:
        service.revoke_session(db, previous.session_id)
    return _signed_in(response, db, settings, user)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(auth: AuthContext | None = Depends(current_user), db: Session = Depends(get_db),
           settings: Settings = Depends(get_settings)) -> Response:
    if auth is not None:
        service.revoke_session(db, auth.session_id)
    # Fish previews are cached privately; a shared computer should not keep them.
    response = Response(status_code=status.HTTP_204_NO_CONTENT,
                        headers={"Clear-Site-Data": '"cache"'})
    response.delete_cookie(service.cookie_name(settings), path="/", httponly=True,
                           secure=settings.cookie_secure, samesite="strict")
    return response


@router.post("/password", response_model=SessionRead)
def change_password(payload: PasswordChange, request: Request, response: Response,
                    auth: AuthContext = Depends(require_user), db: Session = Depends(get_db),
                    settings: Settings = Depends(get_settings)) -> SessionRead:
    """Change the password, sign out everywhere else, and carry on here."""

    user = _check(db, settings, request, auth.username, payload.current_password)
    if user is None:
        # Not a 401: the session is fine, and the client treats 401 as signed out.
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "The current password is incorrect.")
    try:
        service.set_password(db, user, payload.new_password.get_secret_value())
    except service.AccountError as exc:
        raise HTTPException(422, str(exc)) from exc
    return _signed_in(response, db, settings, user)
