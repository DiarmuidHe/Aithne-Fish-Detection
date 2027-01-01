"""Annotated videos drawn by several Lambda functions at once, then joined.

One function may run for 30 minutes, which a long video can need more than. So:

1. ``start`` marks the video with a run id and sends one event per part.
2. ``run_part`` draws its own frames and stores them in the bucket.
3. Whichever part finishes last joins them, without compressing again.

The video's row holds the state. An event may arrive twice, and a video may be reviewed,
reprocessed or deleted meanwhile, so every change to the row names the run it belongs to
and does nothing if that run is over.
"""

from __future__ import annotations

import json
import logging
import math
import subprocess
import tempfile
import uuid
from datetime import timedelta
from functools import lru_cache
from pathlib import Path

from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings
from app.db.models import Video, utc_now
from app.services import storage as media_storage, video_annotator
from app.services.video_annotator import (
    AnnotationWriteError,
    NoDetectionsForAnnotationError,
    SourceVideoMissingError,
    SourceVideoUnreadableError,
    VideoAnnotationError,
)

logger = logging.getLogger(__name__)

WORKING, JOINING, FAILED = "working", "joining", "failed"
# Longer than a part can wait for its turn (three hours, deploy/aws/tasks-events.json) and run.
GIVE_UP_AFTER = timedelta(hours=4)
COMPRESS_TIMEOUT_SECONDS = 25 * 60


class AnnotationStartError(VideoAnnotationError):
    public_message = "The annotated video could not be started. Try again in a minute."


@lru_cache(maxsize=2)
def _client(region: str):
    import boto3
    from botocore.config import Config

    return boto3.client("lambda", region_name=region,
                        config=Config(connect_timeout=5, read_timeout=10,
                                      retries={"max_attempts": 4, "mode": "standard"}))


def plan(video: Video, settings: Settings) -> list[tuple[int, int | None]]:
    """The first and last frame of each part. The last part always runs to the end."""

    frames = math.ceil((video.duration_seconds or 0) * (video.fps or 0))
    wanted = math.ceil((video.duration_seconds or 0) / settings.annotation_part_seconds)
    parts = max(1, min(wanted, settings.annotation_max_parts, frames))
    size = math.ceil(frames / parts)
    return [(index * size, (index + 1) * size if index < parts - 1 else None)
            for index in range(parts)]


def start(db: Session, video: Video, settings: Settings, include_species: bool) -> None:
    """Begin a run. ``video`` must be locked. Asking twice does not start it twice."""

    if video.annotation_state in {WORKING, JOINING}:
        return
    if not video_annotator._load_annotations_by_frame(db, video):
        raise NoDetectionsForAnnotationError()
    run_id = video.annotation_run_id = uuid.uuid4()
    video.annotation_state, video.annotation_error = WORKING, None
    video.annotation_seen_at = utc_now()
    parts = plan(video, settings)
    # Before sending: a part may begin before this function returns.
    db.commit()

    from botocore.exceptions import BotoCoreError, ClientError

    try:
        for number, (first, last) in enumerate(parts):
            _client(settings.aws_region).invoke(
                FunctionName=settings.annotation_function, InvocationType="Event",
                Payload=json.dumps({
                    "task": "annotate-part", "video_id": str(video.id), "run_id": str(run_id),
                    "part": number, "parts": len(parts), "first_frame": first,
                    "last_frame": last, "include_species": include_species,
                }).encode())
    except (BotoCoreError, ClientError) as exc:
        logger.error("annotation could not be started video_id=%s type=%s", video.id,
                     type(exc).__name__)
        error = AnnotationStartError()
        _move(db, video.id, run_id, WORKING, annotation_state=FAILED, annotation_error=str(error))
        raise error from exc


def run_part(event: dict, settings: Settings, session_factory: sessionmaker) -> str:
    """Draw one part, and join them all if it was the last one missing."""

    video_id, run_id = uuid.UUID(event["video_id"]), uuid.UUID(event["run_id"])
    folder = _folder(video_id, run_id)
    try:
        return _run_part(event, video_id, run_id, folder, settings, session_factory)
    except Exception as exc:
        logger.exception("annotation part failed video_id=%s part=%s", video_id, event["part"])
        message = str(exc if isinstance(exc, VideoAnnotationError) else AnnotationWriteError())
        with session_factory() as db:
            for state in (WORKING, JOINING):
                _move(db, video_id, run_id, state, annotation_state=FAILED,
                      annotation_error=message)
        _clear(folder, settings)
        return "failed"


def _run_part(event, video_id, run_id, folder, settings, session_factory) -> str:
    with session_factory() as db:
        if not _move(db, video_id, run_id, WORKING, annotation_seen_at=utc_now()):
            return "not needed"
        video = db.get(Video, video_id)
        boxes = video_annotator._load_annotations_by_frame(db, video)
        location = video.storage_path
    # No connection is held while drawing, which takes minutes.

    storage = media_storage.storage_for(settings)
    with tempfile.TemporaryDirectory(prefix="annotate-", ignore_cleanup_errors=True) as work:
        drawn = Path(work) / "part.mp4"
        try:
            with media_storage.local_copy(location, settings) as source:
                *_, frames = video_annotator._render_video(
                    cv2=video_annotator._load_cv2(), source_path=source, temp_path=drawn,
                    video=video, annotations_by_frame=boxes,
                    include_species=event["include_species"],
                    first_frame=event["first_frame"], last_frame=event["last_frame"])
        except media_storage.ObjectMissing as exc:
            raise SourceVideoMissingError() from exc
        if frames:
            video_annotator._make_browser_compatible(
                drawn, COMPRESS_TIMEOUT_SECONDS, settings.annotation_preset, settings.annotation_crf)
        else:
            drawn.write_bytes(b"")
        storage.put_file(drawn, f"{folder}{event['part']:03d}.mp4")

    with session_factory() as db:
        if not _move(db, video_id, run_id, WORKING, annotation_seen_at=utc_now()):
            # Cancelled, or already being joined by a copy of the same event.
            if not _is_current(db, video_id, run_id):
                _clear(folder, settings)
            return "not needed"
        # Every part looks after storing its own, so the last one sees them all. Only one
        # can make this change, however many look at the same moment.
        if (len(storage.list(folder)) < event["parts"]
                or not _move(db, video_id, run_id, WORKING, annotation_state=JOINING,
                             annotation_seen_at=utc_now())):
            return "drawn"
    _join(video_id, run_id, folder, settings, session_factory)
    return "joined"


def _join(video_id, run_id, folder, settings, session_factory) -> None:
    storage = media_storage.storage_for(settings)
    everything = f"{media_storage.ANNOTATED}/{video_id}/"
    with tempfile.TemporaryDirectory(prefix="annotate-", ignore_cleanup_errors=True) as work:
        paths = []
        for key, size in sorted(storage.list(folder).items()):
            if size:
                paths.append(Path(work) / Path(key).name)
                storage.fetch(key, paths[-1])
        if not paths:
            raise SourceVideoUnreadableError()
        finished = paths[0] if len(paths) == 1 else _concatenate(paths, Path(work) / "whole.mp4")
        # Listed before the run ends, so files of a run started after it are never touched.
        earlier = storage.list(everything)
        location = storage.put_file(finished, f"{everything}{uuid.uuid4()}.mp4")

    with session_factory() as db:
        if not _move(db, video_id, run_id, JOINING, annotation_state=None, annotation_run_id=None,
                     annotation_error=None, annotated_video_path=location, annotated_at=utc_now()):
            storage.delete(storage.key(location))
            _clear(folder, settings)
            return
    try:
        storage.delete(*earlier)
    except media_storage.StorageError:
        logger.warning("could not remove earlier annotated files video_id=%s", video_id)


def _concatenate(paths: list[Path], target: Path) -> Path:
    listing = target.with_suffix(".txt")
    listing.write_text("".join(f"file '{path.name}'\n" for path in paths), encoding="utf-8")
    try:
        subprocess.run(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
             "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(target)],
            check=True, capture_output=True, text=True, timeout=COMPRESS_TIMEOUT_SECONDS)
    except (OSError, subprocess.SubprocessError) as exc:
        raise AnnotationWriteError() from exc
    return target


def close_abandoned_annotations(session_factory: sessionmaker, settings: Settings) -> int:
    """Fail runs whose function disappeared, so they can be started again."""

    with session_factory() as db:
        closed = db.execute(
            update(Video)
            .where(Video.annotation_state.in_((WORKING, JOINING)),
                   Video.annotation_seen_at < utc_now() - GIVE_UP_AFTER)
            .values(annotation_state=FAILED,
                    annotation_error="Drawing stopped unexpectedly. Generate it again.")
            .execution_options(synchronize_session=False))
        db.commit()
        return closed.rowcount


def _move(db: Session, video_id: uuid.UUID, run_id: uuid.UUID, state: str, **values) -> bool:
    """Change the row if this run is still in ``state``. One statement, so it cannot race."""

    changed = db.execute(
        update(Video).where(Video.id == video_id, Video.annotation_run_id == run_id,
                            Video.annotation_state == state)
        .values(**values).execution_options(synchronize_session=False)).rowcount
    db.commit()
    return bool(changed)


def _is_current(db: Session, video_id: uuid.UUID, run_id: uuid.UUID) -> bool:
    found = db.scalar(select(Video.annotation_run_id).where(Video.id == video_id))
    return found == run_id


def _folder(video_id: uuid.UUID, run_id: uuid.UUID) -> str:
    return f"{media_storage.ANNOTATED}/{video_id}/parts-{run_id}/"


def _clear(folder: str, settings: Settings) -> None:
    try:
        storage = media_storage.storage_for(settings)
        storage.delete(*storage.list(folder))
    except media_storage.StorageError:
        logger.warning("could not remove unfinished annotated parts")
