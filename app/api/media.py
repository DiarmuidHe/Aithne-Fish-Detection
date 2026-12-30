"""Send a stored file to the browser, from this disk or as a short-lived S3 link."""

from __future__ import annotations

from pathlib import Path

from fastapi import status
from fastapi.responses import FileResponse, RedirectResponse, Response

from app.config import Settings
from app.services.storage import StorageError, is_remote, storage_for


def media_response(location: Path | str, settings: Settings, *, media_type: str, filename: str,
                   download: bool = False, cache_for_ever: bool = False) -> Response:
    """The caller must already have found the file through the account-scoped session."""

    if not is_remote(location):
        return FileResponse(
            location, media_type=media_type, filename=filename,
            content_disposition_type="attachment" if download else "inline",
            headers={"Cache-Control": "private, max-age=31536000, immutable"}
            if cache_for_ever else None,
        )
    storage = storage_for(settings)
    if storage is None:
        raise StorageError()
    link = storage.link(storage.key(str(location)), filename=filename, download=download)
    # A cached redirect must stop being used well before the link inside it expires.
    seconds = storage.link_seconds // 2
    return RedirectResponse(link, status.HTTP_307_TEMPORARY_REDIRECT, headers={
        "Cache-Control": f"private, max-age={seconds}" if cache_for_ever else "no-store"})
