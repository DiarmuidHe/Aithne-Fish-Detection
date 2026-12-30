"""Remove a video for good: its footage, everything cut from it, and its rows.

Files go before the commit, footage first. If one cannot be removed the rows stay, so
the video is still listed and can be deleted again, and nobody is told that footage is
gone while a copy remains.
"""

from __future__ import annotations

import logging
import shutil
import uuid
from pathlib import Path

from fastapi import HTTPException, status
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.config import Settings
from app.db.models import (
    CvatSync,
    FishDetection,
    FishTrack,
    JobStatus,
    ProcessingJob,
    ReviewedSpecies,
    ReviewRegion,
    Video,
)
from app.services import storage as media_storage
from app.services.track_clip import remove_video_clips
from app.services.video_service import processing_job_is_stale

logger = logging.getLogger(__name__)


def delete_video(db: Session, video_id: uuid.UUID, settings: Settings) -> None:
    """``db`` must be the account-scoped session: it decides whose video this can be."""

    # Jobs are locked before the video, the order the workers use, so the two cannot deadlock.
    jobs_query = (select(ProcessingJob).where(ProcessingJob.video_id == video_id)
                  .execution_options(populate_existing=True))
    locked = {job.id for job in db.scalars(jobs_query.with_for_update())}
    video = db.scalars(select(Video).where(Video.id == video_id).with_for_update()).first()
    if video is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Video not found")
    jobs = list(db.scalars(jobs_query))
    if any(job.id not in locked
           or (job.status == JobStatus.PROCESSING.value and not processing_job_is_stale(job, settings))
           for job in jobs):
        raise HTTPException(status.HTTP_409_CONFLICT,
                            "This video is being processed. Delete it when processing has finished.")

    _delete_rows(db, video_id)
    try:
        _delete_files(video, [job.id for job in jobs], settings)
    except (OSError, media_storage.StorageError) as exc:
        db.rollback()
        logger.error("video files could not be deleted video_id=%s type=%s", video_id,
                     type(exc).__name__)
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                            "The video's files could not be deleted. Try again in a minute.") from exc
    db.commit()
    logger.info("video deleted video_id=%s", video_id)


def _delete_rows(db: Session, video_id: uuid.UUID) -> None:
    # In bulk, because a long recording has far too many detections to load first.
    tracks = select(FishTrack.id).where(FishTrack.video_id == video_id)
    for statement in (
        delete(FishDetection).where(FishDetection.fish_track_id.in_(tracks)),
        delete(FishTrack).where(FishTrack.video_id == video_id),
        delete(ProcessingJob).where(ProcessingJob.video_id == video_id),
        delete(CvatSync).where(CvatSync.video_id == video_id),
        delete(ReviewRegion).where(ReviewRegion.video_id == video_id),
        delete(ReviewedSpecies).where(ReviewedSpecies.video_id == video_id),
        delete(Video).where(Video.id == video_id),
    ):
        db.execute(statement, execution_options={"synchronize_session": False})


def _delete_files(video: Video, job_ids: list[uuid.UUID], settings: Settings) -> None:
    _delete_file(video.storage_path, settings.upload_root, settings)
    if video.annotated_video_path:
        _delete_file(video.annotated_video_path, settings.output_root, settings)
    if storage := media_storage.storage_for(settings):
        prefixes = [f"{folder}/{video.id}/" for folder in
                    (media_storage.ANNOTATED, media_storage.CLIPS, media_storage.THUMBNAILS)]
        prefixes += [f"{media_storage.JOBS}/{job_id}/" for job_id in job_ids]
        for prefix in prefixes:
            storage.delete(*storage.list(prefix))
    remove_video_clips(video.id, settings)
    for job_id in job_ids:
        directory = settings.job_root / str(job_id)
        if directory.is_dir():
            shutil.rmtree(directory)


def _delete_file(location: str, root: Path, settings: Settings) -> None:
    if media_storage.is_remote(location):
        storage = media_storage.storage_for(settings)
        if storage is None:
            raise media_storage.StorageError()
        storage.delete(storage.key(location))
        return
    path = Path(location).expanduser().resolve()
    if not path.is_relative_to(root.expanduser().resolve()):
        # Never ours to remove: the app only writes inside its own folders.
        logger.warning("left a file outside the app's folders in place")
        return
    path.unlink(missing_ok=True)
