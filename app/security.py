"""Checks that must happen before a request body is read, and response hardening.

FastAPI reads and spools a form before it runs a route's dependencies, so an endpoint
that requires a user would still let a stranger fill the disk. Anything that can carry
a body is therefore refused here first. Plain ASGI, because buffering middleware would
break the live stream.
"""

from __future__ import annotations

from urllib.parse import urlsplit

from fastapi import HTTPException
from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import cookie_parser
from starlette.responses import JSONResponse

from app.config import get_settings
from app.services.auth import cookie_name, read_token

SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
# The only requests that may change something without a session.
PUBLIC_WRITES = frozenset({"/auth/login", "/auth/logout"})
JSON_BODY_LIMIT = 1024 * 1024

# Inline styles are allowed because the component library injects <style> elements.
# Scripts are not: only the built bundle runs.
def content_security_policy(bucket_origin: str | None = None) -> str:
    """``bucket_origin`` is our own S3 bucket, where files are shown from and sent to."""

    bucket = f" {bucket_origin}" if bucket_origin else ""
    return (
        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        f"img-src 'self' data: blob:{bucket}; media-src 'self' blob:{bucket}; "
        f"connect-src 'self'{bucket}; "
        "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
    )


# Swagger UI, which exists only outside production, loads from a CDN.
DOCS_POLICY = (
    "default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "img-src 'self' data: https://fastapi.tiangolo.com; frame-ancestors 'none'"
)


def _hostname(host: str) -> str:
    return (urlsplit(f"//{host}").hostname or "").lower()


def _same_origin(headers: Headers) -> bool:
    """Whether a browser says this write came from our own pages.

    SameSite cookies stop other sites, but "site" ignores the port and the subdomain,
    so another service on this host would still pass. Neither header present means the
    caller is not a browser, and has no ambient cookie to abuse.
    """

    origin = headers.get("origin")
    if origin is not None:
        return urlsplit(origin).netloc.lower() == headers.get("host", "").lower() != ""
    return headers.get("sec-fetch-site", "same-origin") in {"same-origin", "none"}


class SecurityMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        overrides = getattr(scope.get("app"), "dependency_overrides", {})
        settings = overrides.get(get_settings, get_settings)()
        path, headers = scope["path"], Headers(scope=scope)

        async def hardened_send(message):
            if message["type"] == "http.response.start":
                self._harden(MutableHeaders(scope=message), path, settings)
            await send(message)

        refusal, limit = self._refuse(scope["method"], path, headers, settings)
        if refusal is not None:
            await refusal(scope, receive, hardened_send)
            return

        received = 0

        async def limited_receive():
            # A chunked body declares no length, so it is counted as it arrives.
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise HTTPException(413, "The request is too large.")
            return message

        await self.app(scope, limited_receive, hardened_send)

    @staticmethod
    def _refuse(method, path, headers, settings):
        limit = JSON_BODY_LIMIT
        if (method == "POST" and path.rstrip("/") == "/videos"
                and settings.storage_backend == "local"):
            # The multipart framing and the other fields ride on top of the file.
            limit += settings.max_upload_bytes

        def no(status, detail):
            return JSONResponse({"detail": detail}, status, headers={"Connection": "close"}), limit

        allowed = settings.allowed_host_set
        try:
            if "*" not in allowed and _hostname(headers.get("host", "")) not in allowed:
                return no(400, "Unknown host.")
            if method not in SAFE_METHODS:
                if not _same_origin(headers):
                    return no(403, "Cross-site request refused.")
                if path not in PUBLIC_WRITES:
                    cookies = cookie_parser(headers.get("cookie", ""))
                    if read_token(cookies.get(cookie_name(settings)), settings) is None:
                        return no(401, "Sign in to continue.")
            if int(headers.get("content-length", 0)) > limit:
                return no(413, "The request is too large.")
        except ValueError:
            return no(400, "Malformed request headers.")
        return None, limit

    @staticmethod
    def _harden(headers: MutableHeaders, path: str, settings) -> None:
        headers["Content-Security-Policy"] = (
            DOCS_POLICY if path == "/docs" else content_security_policy(settings.s3_origin))
        headers["X-Content-Type-Options"] = "nosniff"
        headers["X-Frame-Options"] = "DENY"
        headers["Referrer-Policy"] = "same-origin"
        headers["Cross-Origin-Opener-Policy"] = "same-origin"
        headers["Cross-Origin-Resource-Policy"] = "same-origin"
        headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=(), payment=()"
        if settings.is_production:
            headers["Strict-Transport-Security"] = "max-age=31536000"
        if not path.startswith("/static/"):
            # Whatever an endpoint did not deliberately mark is somebody's data.
            headers.setdefault("Cache-Control", "no-store")
