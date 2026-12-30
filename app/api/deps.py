"""Who is asking, and a database session that only shows them their own rows."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db.database import get_db
from app.db.scoping import OWNER_KEY
from app.services.auth import DEVELOPER_ROLES, cookie_name, resolve_session


@dataclass(frozen=True)
class AuthContext:
    user_id: uuid.UUID
    username: str
    session_id: uuid.UUID
    role: str

    @property
    def is_developer(self) -> bool:
        return self.role in DEVELOPER_ROLES


def current_user(
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> AuthContext | None:
    """The signed-in account, or None."""

    try:
        found = resolve_session(db, request.cookies.get(cookie_name(settings)), settings)
    except OperationalError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                            "The database is unavailable. Try again shortly.") from exc
    if found is None:
        return None
    session, user = found
    return AuthContext(user_id=user.id, username=user.username, session_id=session.id,
                       role=user.role)


def require_user(auth: AuthContext | None = Depends(current_user)) -> AuthContext:
    if auth is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Sign in to continue.")
    return auth


def require_developer(auth: AuthContext = Depends(require_user)) -> AuthContext:
    """For development tools, which ordinary accounts may not use."""

    if not auth.is_developer:
        raise HTTPException(status.HTTP_403_FORBIDDEN,
                            "This needs a developer or administrator account.")
    return auth


def get_user_db(
    auth: AuthContext = Depends(require_user),
    db: Session = Depends(get_db),
) -> Session:
    """The session every feature endpoint must use. See :mod:`app.db.scoping`."""

    db.info[OWNER_KEY] = auth.user_id
    return db
