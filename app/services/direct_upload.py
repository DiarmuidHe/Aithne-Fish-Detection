"""Uploads that go from the browser straight to S3, without passing through this server.

1. ``start`` signs a form for one key in ``incoming/``. The key contains the account's
   id, so nobody can finish, replace or even name another account's upload.
2. The browser sends the file. S3 itself refuses anything over the size limit.
3. ``finish`` checks what really arrived, copies it to ``videos/`` and registers it.

The form stays valid for a while after step 3, so the checked file is copied out of the
browser's reach, and only if it is still byte for byte the one that was checked.
"""

from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import Settings
from app.db.models import Video
from app.services.storage import INCOMING, VIDEOS, DirectUpload, S3Storage, storage_for
from app.services.video_service import (
    check_duration,
    checked_filename,
    extract_video_metadata,
    new_video,
)


def start(filename: str, size_bytes: int, owner_id: uuid.UUID,
          settings: Settings) -> tuple[uuid.UUID, DirectUpload]:
    storage = _storage(settings)
    _, extension = checked_filename(filename, settings)
    _check_size(size_bytes, settings)
    upload_id = uuid.uuid4()
    return upload_id, storage.direct_upload(_key(INCOMING, owner_id, upload_id, extension),
                                            settings.max_upload_bytes)


def finish(db: Session, upload_id: uuid.UUID, filename: str, owner_id: uuid.UUID,
           settings: Settings, camera_id: str | None = None) -> Video:
    storage = _storage(settings)
    original_filename, extension = checked_filename(filename, settings)
    incoming = _key(INCOMING, owner_id, upload_id, extension)
    final = _key(VIDEOS, owner_id, upload_id, extension)

    # A repeated request, for example after a dropped connection, gets the same video.
    if (existing := _registered(db, storage.location(final))) is not None:
        return existing

    found = storage.head(incoming)
    if found is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND,
                            "The upload did not arrive. Choose the file and try again.")
    try:
        _check_size(found.size_bytes, settings)
        metadata = extract_video_metadata(storage.link(incoming))
        if not metadata.width or not metadata.height:
            raise HTTPException(status.HTTP_400_BAD_REQUEST,
                                "This file could not be read as a video.")
        if not metadata.duration_seconds:
            raise HTTPException(status.HTTP_400_BAD_REQUEST,
                                "The length of this video could not be read. "
                                "Save it again as MP4 and upload that copy.")
        check_duration(metadata.duration_seconds, settings)
    except HTTPException:
        storage.delete(incoming)
        raise

    location = storage.copy(incoming, final, found.etag)
    video = new_video(settings, metadata, owner_id=owner_id, camera_id=camera_id,
                      original_filename=original_filename, storage_path=location,
                      size_bytes=found.size_bytes, content_sha256=None)
    db.add(video)
    try:
        db.commit()
    except IntegrityError:
        # Two copies of this request raced. The other one registered the same object.
        db.rollback()
        if (existing := _registered(db, location)) is not None:
            return existing
        raise
    db.refresh(video)
    storage.delete(incoming)
    return video


def _storage(settings: Settings) -> S3Storage:
    storage = storage_for(settings)
    if storage is None:
        raise HTTPException(status.HTTP_409_CONFLICT,
                            "This server takes uploads itself, not through S3.")
    return storage


def _key(folder: str, owner_id: uuid.UUID, upload_id: uuid.UUID, extension: str) -> str:
    return f"{folder}/{owner_id}/{upload_id}{extension}"


def _registered(db: Session, location: str) -> Video | None:
    return db.scalars(select(Video).where(Video.storage_path == location)).first()


def _check_size(size_bytes: int, settings: Settings) -> None:
    if size_bytes < 1:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "This file is empty.")
    if size_bytes > settings.max_upload_bytes:
        limit = settings.max_upload_bytes / 1024**3
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            f"This file is too large. The limit is {limit:.3g} GB.")
