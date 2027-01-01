"""Passwords, session tokens and sign-in throttling.

A sign-in produces two halves: a signed JWT the browser holds in an HttpOnly cookie,
and an ``auth_sessions`` row. A request needs both. The signature lets a forged token
be refused without touching the database; the row lets a real one be revoked.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import re
import secrets
import threading
import unicodedata
import uuid
from datetime import UTC, datetime, timedelta

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from sqlalchemy import delete, func, select, update
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from app.config import Settings
from app.db.models import AuthSession, LoginAttempt, User, utc_now

ALGORITHM = "HS256"
ISSUER = "aithne"
AUDIENCE = "aithne-web"
MIN_SECRET_LENGTH = 32

ROLES = ("user", "developer", "admin")
DEVELOPER_ROLES = frozenset({"developer", "admin"})

USERNAME_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]{2,63}")
MIN_PASSWORD_LENGTH = 12
# Bounds the work an unauthenticated caller can ask of the hasher.
MAX_PASSWORD_LENGTH = 256

# How stale `last_seen_at` may get before a request writes it again.
TOUCH_SECONDS = 60

# Argon2id at the library's RFC 9106 low-memory profile (64 MiB, 3 passes).
_hasher = PasswordHasher()
# Each check holds 64 MiB, so an unbounded burst of sign-ins could exhaust memory.
_hash_slots = threading.BoundedSemaphore(4)
_ephemeral_secret = secrets.token_urlsafe(48)
_dummy_hash: str | None = None


class AccountError(ValueError):
    """A username or password that cannot be used; the message is for the operator."""


class ThrottledError(RuntimeError):
    def __init__(self, retry_after: int):
        super().__init__("Too many sign-in attempts. Wait a few minutes and try again.")
        self.retry_after = retry_after


def aware(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=UTC)


# --- Deployment checks --------------------------------------------------------


def production_problems(settings: Settings) -> list[str]:
    """Everything that makes this configuration unsafe to put on the internet."""

    if not settings.is_production:
        return []
    problems = []
    secret = settings.jwt_secret.get_secret_value() if settings.jwt_secret else ""
    if len(secret) < MIN_SECRET_LENGTH or len(set(secret)) < 10:
        problems.append(f"JWT_SECRET must be a random value of at least {MIN_SECRET_LENGTH} "
                        "characters (openssl rand -hex 32)")
    if not settings.cookie_secure:
        problems.append("SESSION_COOKIE_SECURE must not be false")
    if not settings.allowed_host_set or "*" in settings.allowed_host_set:
        problems.append("ALLOWED_HOSTS must list this site's hostnames")
    if settings.cvat_dev_mode:
        problems.append("CVAT_DEV_MODE is a development tool and must be off")
    if settings.on_lambda and settings.fishial_enabled:
        # Its work continues after the response, when Lambda has already stopped the process.
        problems.append("FISHIAL_ENABLED is not supported on Lambda")
    url = make_url(settings.database_url)
    if not url.drivername.startswith("postgresql"):
        problems.append("DATABASE_URL must be PostgreSQL")
    elif url.password in {None, "", "fish", "postgres", "password"}:
        problems.append("The database password is missing or a well-known default")
    return problems


def check_deployment(settings: Settings) -> None:
    problems = production_problems(settings)
    if problems:
        raise RuntimeError("Refusing to start in production: " + "; ".join(problems))


# --- Passwords ----------------------------------------------------------------


def normalise_username(value: str) -> str:
    return unicodedata.normalize("NFKC", value).strip().lower()


def valid_username(value: str) -> str:
    username = normalise_username(value)
    if not USERNAME_PATTERN.fullmatch(username):
        raise AccountError("Use 3 to 64 letters, digits, dots, dashes or underscores for the "
                           "username, starting with a letter or digit.")
    return username


def check_password_strength(password: str, username: str) -> None:
    if len(password) < MIN_PASSWORD_LENGTH:
        raise AccountError(f"Use at least {MIN_PASSWORD_LENGTH} characters for the password.")
    if len(password) > MAX_PASSWORD_LENGTH:
        raise AccountError(f"Use at most {MAX_PASSWORD_LENGTH} characters for the password.")
    if len(set(password)) < 5:
        raise AccountError("That password repeats too few characters to be safe.")
    if username in password.lower():
        raise AccountError("The password must not contain the username.")


def hash_password(password: str) -> str:
    with _hash_slots:
        return _hasher.hash(password)


def verify_password(password_hash: str | None, password: str) -> bool:
    """Check a password, taking as long for a missing account as for a real one."""

    global _dummy_hash
    if password_hash is None and _dummy_hash is None:
        _dummy_hash = hash_password(secrets.token_urlsafe(16))
    with _hash_slots:
        try:
            _hasher.verify(password_hash or _dummy_hash, password)
        except (VerificationError, InvalidHashError):
            return False
    return password_hash is not None


def set_password(db: Session, user: User, password: str) -> None:
    """Store a new password and end every session opened with the old one."""

    check_password_strength(password, user.username)
    user.password_hash = hash_password(password)
    user.password_changed_at = utc_now()
    revoke_all_sessions(db, user.id)
    db.commit()


def create_user(db: Session, username: str, password: str) -> User:
    username = valid_username(username)
    check_password_strength(password, username)
    if db.scalar(select(User.id).where(User.username == username)) is not None:
        raise AccountError(f"The account {username} already exists.")
    user = User(username=username, password_hash=hash_password(password),
                password_changed_at=utc_now())
    db.add(user)
    db.commit()
    return user


# --- Sign-in ------------------------------------------------------------------


def throttle_address(host: str | None) -> str:
    """The unit an address limit counts. One IPv6 customer holds a whole /64."""

    try:
        address = ipaddress.ip_address(host or "")
    except ValueError:
        return (host or "unknown")[:64]
    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped:
            return str(address.ipv4_mapped)
        return str(ipaddress.ip_network((address, 64), strict=False))
    return str(address)


def _account_key(settings: Settings, username: str) -> str:
    return hmac.new(signing_key(settings).encode(), username.encode(), hashlib.sha256).hexdigest()


def check_credentials(db: Session, settings: Settings, username: str, password: str,
                      client_host: str | None) -> User | None:
    """The account these credentials open, or None. Raises :class:`ThrottledError`.

    The attempt is recorded before the password is checked, so a burst of parallel
    guesses cannot all pass the limit while none has been counted yet.
    """

    username = normalise_username(username)
    account, address = _account_key(settings, username), throttle_address(client_host)
    now = utc_now()
    window_start = now - timedelta(seconds=settings.login_window_seconds)
    db.execute(delete(LoginAttempt).where(LoginAttempt.attempted_at < window_start))
    attempt = LoginAttempt(account_key=account, client_address=address, attempted_at=now)
    db.add(attempt)
    db.commit()

    same_account, same_address = (LoginAttempt.account_key == account,
                                  LoginAttempt.client_address == address)
    for conditions, limit in (
        ((same_account, same_address), settings.login_max_per_account_and_address),
        ((same_address,), settings.login_max_per_address),
        ((same_account,), settings.login_max_per_account),
    ):
        count, oldest = db.execute(
            select(func.count(), func.min(LoginAttempt.attempted_at)).where(*conditions)).one()
        if count > limit:
            # A refused attempt was never checked, so it must not extend the wait.
            db.delete(attempt)
            db.commit()
            remaining = settings.login_window_seconds - (now - aware(oldest)).total_seconds()
            raise ThrottledError(max(1, int(remaining)))

    user = db.scalar(select(User).where(User.username == username))
    usable = user is not None and user.is_active
    if not verify_password(user.password_hash if usable else None, password):
        return None
    db.execute(delete(LoginAttempt).where(same_account, same_address))
    if _hasher.check_needs_rehash(user.password_hash):
        user.password_hash = hash_password(password)
    db.commit()
    return user


# --- Sessions and tokens ------------------------------------------------------


def signing_key(settings: Settings) -> str:
    if settings.jwt_secret and settings.jwt_secret.get_secret_value():
        return settings.jwt_secret.get_secret_value()
    if settings.is_production:
        raise RuntimeError("JWT_SECRET is not set")
    return _ephemeral_secret


def cookie_name(settings: Settings) -> str:
    # __Host- makes the browser refuse the cookie unless it is Secure, host-only and
    # for the whole site, so a sibling subdomain cannot plant one.
    return "__Host-aithne_session" if settings.cookie_secure else "aithne_session"


def open_session(db: Session, settings: Settings, user: User) -> str:
    """Start a session and return the token for it."""

    now = utc_now()
    db.execute(delete(AuthSession).where(AuthSession.expires_at < now))
    session = AuthSession(user_id=user.id, created_at=now, last_seen_at=now,
                          expires_at=now + timedelta(hours=settings.session_max_hours))
    user.last_login_at = now
    db.add(session)
    db.commit()
    return jwt.encode(
        {"iss": ISSUER, "aud": AUDIENCE, "sub": str(user.id), "sid": str(session.id),
         "iat": now, "exp": session.expires_at},
        signing_key(settings), algorithm=ALGORITHM)


def read_token(token: str | None, settings: Settings) -> tuple[uuid.UUID, uuid.UUID] | None:
    """The (user, session) a token names, if its signature and dates hold."""

    if not token:
        return None
    try:
        claims = jwt.decode(token, signing_key(settings), algorithms=[ALGORITHM],
                            issuer=ISSUER, audience=AUDIENCE,
                            options={"require": ["exp", "iat", "iss", "aud", "sub", "sid"]})
        return uuid.UUID(claims["sub"]), uuid.UUID(claims["sid"])
    except (jwt.InvalidTokenError, ValueError, TypeError, AttributeError):
        return None


def _live_session(db: Session, session_id: uuid.UUID, settings: Settings):
    row = db.execute(select(AuthSession, User).join(User, User.id == AuthSession.user_id).where(
        AuthSession.id == session_id, AuthSession.revoked_at.is_(None),
        User.is_active.is_(True))).first()
    if row is None:
        return None
    now = utc_now()
    idle = (now - aware(row.AuthSession.last_seen_at)).total_seconds()
    if aware(row.AuthSession.expires_at) <= now or idle > settings.session_idle_minutes * 60:
        return None
    return row.AuthSession, row.User, idle


def session_is_live(db: Session, session_id: uuid.UUID, settings: Settings) -> bool:
    return _live_session(db, session_id, settings) is not None


def resolve_session(db: Session, token: str | None,
                    settings: Settings) -> tuple[AuthSession, User] | None:
    """The live session and account behind a token, or None. Marks it as in use."""

    identity = read_token(token, settings)
    found = _live_session(db, identity[1], settings) if identity else None
    if found is None or found[1].id != identity[0]:
        return None
    session, user, idle = found
    if idle > TOUCH_SECONDS:
        session.last_seen_at = utc_now()
        db.commit()
    return session, user


def revoke_session(db: Session, session_id: uuid.UUID) -> None:
    db.execute(update(AuthSession).where(
        AuthSession.id == session_id, AuthSession.revoked_at.is_(None)).values(revoked_at=utc_now()))
    db.commit()


def revoke_all_sessions(db: Session, user_id: uuid.UUID) -> None:
    db.execute(update(AuthSession).where(
        AuthSession.user_id == user_id, AuthSession.revoked_at.is_(None)).values(revoked_at=utc_now()))
