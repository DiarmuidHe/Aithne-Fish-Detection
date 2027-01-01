"""Fish clips cut by the background Lambda function, because a long video takes too long.

API Gateway drops a request that has been silent for five minutes. A small marker file next
to the clips says that they are being cut, or that cutting failed. The clips themselves are
kept one by one, so a second attempt carries on where the first stopped.
"""

from __future__ import annotations

import json
import logging
import tempfile
import time
import uuid
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.db.models import FishTrack, Video
from app.services import annotation_parts, storage as media_storage
from app.services.track_clip import (
    TrackClipError,
    clip_key,
    existing_clip,
    generate_track_clips,
    stored_clips,
)

logger = logging.getLogger(__name__)

CUTTING, FAILED = "cutting", "failed"


class ClipStartError(TrackClipError):
    public_message = "The clips could not be started. Try again in a minute."


def state(video_id: uuid.UUID, stored: dict[str, int] | None) -> str | None:
    """From ``stored_clips``, which the caller has already asked for."""

    prefix = clip_key(video_id, f"{CUTTING}-")
    since = [int(key.removeprefix(prefix)) for key in stored or {} if key.startswith(prefix)]
    if since:
        late = max(since) < time.time() - annotation_parts.GIVE_UP_AFTER.total_seconds()
        return FAILED if late else CUTTING
    return FAILED if clip_key(video_id, FAILED) in (stored or {}) else None


def start(video: Video, tracks: list[FishTrack], settings: Settings, refresh: bool) -> str | None:
    """Cut the missing clips in the background. ``None`` means that none are missing."""

    stored = stored_clips(video.id, settings)
    if state(video.id, stored) == CUTTING:
        return CUTTING
    if not refresh and all(existing_clip(track, settings, stored) for track in tracks):
        return None

    from botocore.exceptions import BotoCoreError, ClientError

    _clear_markers(video.id, settings)
    _mark(video.id, f"{CUTTING}-{int(time.time())}", settings)
    try:
        annotation_parts._client(settings.aws_region).invoke(
            FunctionName=settings.annotation_function, InvocationType="Event",
            Payload=json.dumps({"task": "cut-clips", "video_id": str(video.id),
                                "track_ids": [str(track.id) for track in tracks],
                                "refresh": refresh}).encode())
    except (BotoCoreError, ClientError) as exc:
        logger.error("clips could not be started video_id=%s type=%s", video.id, type(exc).__name__)
        _clear_markers(video.id, settings)
        raise ClipStartError() from exc
    return CUTTING


def run(event: dict, settings: Settings, session_factory: sessionmaker) -> str:
    video_id = uuid.UUID(event["video_id"])
    wanted = [uuid.UUID(track_id) for track_id in event["track_ids"]]
    try:
        with session_factory() as db:
            video = db.get(Video, video_id)
            tracks = [] if video is None else _tracks(db, video_id, wanted)
            if tracks:
                generate_track_clips(db, video, tracks, settings, refresh=event["refresh"])
        _clear_markers(video_id, settings)
        result = "cut"
    except Exception:
        logger.exception("clips could not be cut video_id=%s", video_id)
        _clear_markers(video_id, settings)
        _mark(video_id, FAILED, settings)
        result = "failed"
    _remove_outdated(video_id, wanted, settings, session_factory)
    return result


def _tracks(db, video_id: uuid.UUID, wanted: list[uuid.UUID]) -> list[FishTrack]:
    return list(db.scalars(select(FishTrack)
                           .where(FishTrack.video_id == video_id, FishTrack.id.in_(wanted))
                           .order_by(FishTrack.first_frame, FishTrack.viame_track_id)))


def _remove_outdated(video_id, wanted, settings, session_factory) -> None:
    """The video may have been deleted or processed again while its clips were being cut."""

    with session_factory() as db:
        gone = set(wanted) - {track.id for track in _tracks(db, video_id, wanted)}
        deleted = db.get(Video, video_id) is None
    names = [f"{track_id}." for track_id in gone] + ([FAILED] if deleted else [])
    if names:
        prefixes = tuple(clip_key(video_id, name) for name in names)
        media_storage.storage_for(settings).delete(
            *(key for key in stored_clips(video_id, settings) if key.startswith(prefixes)))


def _mark(video_id: uuid.UUID, name: str, settings: Settings) -> None:
    with tempfile.TemporaryDirectory() as folder:
        empty = Path(folder) / "marker"
        empty.touch()
        media_storage.storage_for(settings).put_file(empty, clip_key(video_id, name))


def _clear_markers(video_id: uuid.UUID, settings: Settings) -> None:
    names = (clip_key(video_id, f"{CUTTING}-"), clip_key(video_id, FAILED))
    media_storage.storage_for(settings).delete(
        *(key for key in stored_clips(video_id, settings) if key.startswith(names)))
