from __future__ import annotations

import logging
import threading
import time
import uuid
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select, update
from sqlalchemy.orm import Session, selectinload, sessionmaker

from app.config import Settings, get_settings
from app.db.database import SessionLocal, init_db
from app.db.models import (
    FishDetection,
    FishTrack,
    JobStatus,
    ProcessingJob,
    Video,
    VideoProcessingStatus,
    WorkerHeartbeat,
)
from app.services.fish_counter import accepted_tracks
from app.services.cvat_sync import sync_cvat_video
from app.services.detection_models import detection_models
from app.services.model_runner import ModelRunner
from app.services.processing_config import settings_for_processing_job
from app.services.storage import JOBS, is_remote, local_copy, publish
from app.services.track_clip import remove_video_clips
from app.services.track_thumbnail import generate_video_thumbnails
from app.services.video_service import file_sha256, processing_job_is_stale
from app.services.viame_parser import parse_viame_csv
from app.services.viame_runner import VIAMERunner, build_viame_runner

logger = logging.getLogger(__name__)


def utc_now() -> datetime:
    return datetime.now(UTC)


def claim_next_job(
    session_factory: sessionmaker = SessionLocal,
    worker_id: str | None = None,
    worker_mode: str | None = None,
) -> uuid.UUID | None:
    with session_factory() as db:
        statement = (
            select(ProcessingJob)
            .where(ProcessingJob.status == JobStatus.QUEUED.value)
            .order_by(ProcessingJob.created_at)
            .with_for_update(skip_locked=True)
            .limit(1)
        )
        if worker_mode is not None:
            statement = statement.where(ProcessingJob.worker_mode == worker_mode)
        job = db.scalars(statement).first()
        if job is None:
            return None

        _start_job(job, worker_id)
        db.commit()
        return job.id


def claim_job(
    job_id: uuid.UUID,
    worker_id: str,
    settings: Settings,
    session_factory: sessionmaker = SessionLocal,
) -> str:
    """Take one named job: "claimed", "busy", or the reason there is nothing to do.

    A job that stopped reporting progress belonged to a worker that died, and is taken
    over. One that has already ended is never run again.
    """

    with session_factory() as db:
        job = db.scalars(select(ProcessingJob).where(ProcessingJob.id == job_id)
                         .with_for_update()).first()
        if job is None or job.video is None:
            return "missing"
        if job.status not in {JobStatus.QUEUED.value, JobStatus.PROCESSING.value}:
            return job.status
        if job.status == JobStatus.PROCESSING.value and not processing_job_is_stale(job, settings):
            return "busy"
        _start_job(job, worker_id)
        db.commit()
        return "claimed"


def _start_job(job: ProcessingJob, worker_id: str | None) -> None:
    job.status = JobStatus.PROCESSING.value
    job.started_at = utc_now()
    job.heartbeat_at = job.started_at
    job.worker_id = worker_id
    job.error_message = None
    if job.video is not None:
        job.video.processing_status = VideoProcessingStatus.PROCESSING.value


def record_job_heartbeat(
    job_id: uuid.UUID, worker_id: str, session_factory: sessionmaker = SessionLocal
) -> None:
    """Report progress on a job this worker still holds; never take one back."""

    with session_factory() as db:
        db.execute(update(ProcessingJob).where(
            ProcessingJob.id == job_id, ProcessingJob.worker_id == worker_id,
            ProcessingJob.status == JobStatus.PROCESSING.value,
        ).values(heartbeat_at=utc_now()))
        db.commit()


def _lost_job(job: ProcessingJob, worker_id: str | None) -> bool:
    """Whether the job was closed, or handed to another worker, while this one ran."""

    return job.status != JobStatus.PROCESSING.value or (
        worker_id is not None and job.worker_id != worker_id)


def process_job(
    job_id: uuid.UUID,
    settings: Settings | None = None,
    runner: VIAMERunner | None = None,
    session_factory: sessionmaker = SessionLocal,
    worker_id: str | None = None,
) -> None:
    settings = settings or get_settings()

    with session_factory() as db:
        job = _get_job_for_update(db, job_id)
        video = job.video
        if job.worker_mode != settings.worker_mode:
            job.status = JobStatus.FAILED.value
            job.finished_at = utc_now()
            job.heartbeat_at = job.finished_at
            job.error_message = (
                f"Job requires a {job.worker_mode} worker, but this worker is {settings.worker_mode}"
            )
            video.processing_status = VideoProcessingStatus.FAILED.value
            db.commit()
            return
        configuration = job.configuration
        run_settings = settings_for_processing_job(settings, configuration)
        job.status = JobStatus.PROCESSING.value
        job.started_at = job.started_at or utc_now()
        job.heartbeat_at = utc_now()
        job.worker_id = worker_id or job.worker_id
        job.error_message = None
        video.processing_status = VideoProcessingStatus.PROCESSING.value
        db.commit()

        video_id = video.id
        location = video.storage_path
        fps = video.fps
        run_settings = run_settings.model_copy(
            update={"max_upload_duration_seconds": _duration_limit(video, settings)})

    logger.info("processing job started job_id=%s video_id=%s", job_id, video_id)
    files = ExitStack()
    try:
        detector_id = configuration.get("detector_id")
        model = None
        if detector_id and detector_id not in {"viame-deim", "viame-fusion"}:
            model = detection_models(settings).get(detector_id)
            if model is None or model.sha256 != run_settings.model_version:
                raise ValueError("The selected model version is no longer configured.")
            if reason := model.unavailable_reason(settings):
                raise ValueError(f"{model.label} is unavailable. {reason}")
            runner = runner or ModelRunner(run_settings, model)
        runner = runner or build_viame_runner(run_settings)
        video_path = files.enter_context(local_copy(location, settings))
        result = runner.run(
            video_path=video_path,
            job_id=job_id,
            pipeline_path=run_settings.viame_tracker_pipeline,
        )
        parsed = parse_viame_csv(
            result.output_csv_path,
            fps=fps,
            frame_number_offset=run_settings.viame_frame_number_offset,
        )
        review_required = model is not None and model.requires_review
        accepted = [] if review_required else accepted_tracks(parsed.tracks, run_settings.min_fish_confidence)

        published = [publish(path, f"{JOBS}/{job_id}/{path.name}", settings) for path in
                     (result.stdout_log_path, result.stderr_log_path, result.output_csv_path)]
        # An upload that went straight to S3 has not been read in full until now.
        digest = file_sha256(video_path) if is_remote(location) else None

        with session_factory() as db:
            job = _get_job_for_update(db, job_id)
            if _lost_job(job, worker_id):
                logger.warning(
                    "discarding results for inactive job job_id=%s status=%s",
                    job_id,
                    job.status,
                )
                return
            video = job.video
            _replace_video_results(db, video.id, run_settings)
            for parsed_track in parsed.tracks:
                track = FishTrack(
                    video_id=video.id,
                    processing_job_id=job.id,
                    review_state="needs-review" if review_required else "unreviewed",
                    viame_track_id=parsed_track.viame_track_id,
                    first_frame=parsed_track.first_frame,
                    last_frame=parsed_track.last_frame,
                    first_timestamp_seconds=parsed_track.first_timestamp_seconds,
                    last_timestamp_seconds=parsed_track.last_timestamp_seconds,
                    detection_count=parsed_track.detection_count,
                    mean_confidence=parsed_track.mean_confidence,
                    max_confidence=parsed_track.max_confidence,
                    species=parsed_track.species,
                    species_confidence=parsed_track.species_confidence,
                )
                db.add(track)
                db.flush()
                for observation in parsed_track.observations:
                    db.add(
                        FishDetection(
                            fish_track_id=track.id,
                            frame_number=observation.frame_number,
                            timestamp_seconds=observation.timestamp_seconds,
                            x1=observation.x1,
                            y1=observation.y1,
                            x2=observation.x2,
                            y2=observation.y2,
                            confidence=observation.confidence,
                            class_name=observation.class_name,
                            class_confidence=observation.class_confidence,
                        )
                    )

            video.processing_status = VideoProcessingStatus.COMPLETED.value
            video.viame_version = result.viame_version or run_settings.viame_version
            video.model_name = run_settings.model_name
            video.model_version = run_settings.model_version
            video.pipeline_name = str(result.pipeline_path)
            video.confidence_threshold = run_settings.min_fish_confidence
            job.status = JobStatus.COMPLETED.value
            job.finished_at = utc_now()
            job.heartbeat_at = job.finished_at
            job.stdout_log_path = published[0]
            job.stderr_log_path = published[1]
            job.output_csv_path = published[2]
            video.content_sha256 = video.content_sha256 or digest
            db.commit()

        if is_remote(location):
            _store_thumbnails(video_id, video_path, settings, session_factory)
        logger.info(
            "processing job completed job_id=%s video_id=%s duration_seconds=%.3f detections=%s tracks=%s accepted_tracks=%s skipped_rows=%s",
            job_id,
            video_id,
            result.duration_seconds,
            len(parsed.detections),
            len(parsed.tracks),
            len(accepted),
            len(parsed.skipped_rows),
        )
        if settings.cvat_dev_mode:
            # The processing result is committed. CVAT failures cannot turn a
            # completed VIAME job into a failed job.
            threading.Thread(
                target=sync_cvat_video,
                args=(video_id, settings, session_factory),
                name=f"cvat-sync-{video_id}",
                daemon=True,
            ).start()
    except Exception as exc:
        logger.exception("processing job failed job_id=%s video_id=%s", job_id, video_id)
        with session_factory() as db:
            # The video, and this job with it, may have been deleted in the meantime.
            job = db.get(ProcessingJob, job_id, with_for_update=True)
            if job is not None and not _lost_job(job, worker_id):
                job.status = JobStatus.FAILED.value
                job.finished_at = utc_now()
                job.heartbeat_at = job.finished_at
                job.error_message = _safe_error_message(exc, settings)
                if job.video is not None:
                    job.video.processing_status = VideoProcessingStatus.FAILED.value
                db.commit()
    finally:
        files.close()


def _store_thumbnails(video_id: uuid.UUID, source: Path, settings: Settings,
                      session_factory: sessionmaker) -> None:
    """Cut the fish previews while the footage is here, to save downloading it again.

    The results are already committed. Whatever goes wrong, the web server can still
    make the previews when somebody opens the video.
    """

    try:
        with session_factory() as db:
            generate_video_thumbnails(db, db.get(Video, video_id), settings, source=source)
    except Exception:
        logger.exception("fish previews were not stored video_id=%s", video_id)


@dataclass
class WorkerRuntimeState:
    current_job_id: uuid.UUID | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def set_current_job(self, job_id: uuid.UUID | None) -> None:
        with self.lock:
            self.current_job_id = job_id

    def snapshot(self) -> uuid.UUID | None:
        with self.lock:
            return self.current_job_id


def record_worker_heartbeat(
    worker_id: str,
    mode: str,
    current_job_id: uuid.UUID | None,
    session_factory: sessionmaker = SessionLocal,
) -> None:
    observed_at = utc_now()
    with session_factory() as db:
        heartbeat = db.get(WorkerHeartbeat, worker_id)
        if heartbeat is None:
            heartbeat = WorkerHeartbeat(
                worker_id=worker_id,
                mode=mode,
                started_at=observed_at,
                last_seen_at=observed_at,
            )
            db.add(heartbeat)
        heartbeat.mode = mode
        heartbeat.last_seen_at = observed_at
        heartbeat.current_job_id = current_job_id
        if current_job_id is not None:
            job = db.get(ProcessingJob, current_job_id)
            if job is not None and job.status == JobStatus.PROCESSING.value:
                job.heartbeat_at = observed_at
                job.worker_id = worker_id
        db.commit()


def run_heartbeat_loop(
    stop_event: threading.Event,
    state: WorkerRuntimeState,
    worker_id: str,
    settings: Settings,
    session_factory: sessionmaker = SessionLocal,
) -> None:
    while not stop_event.wait(settings.worker_heartbeat_seconds):
        try:
            record_worker_heartbeat(
                worker_id=worker_id,
                mode=settings.worker_mode,
                current_job_id=state.snapshot(),
                session_factory=session_factory,
            )
        except Exception:
            logger.exception("worker heartbeat update failed")


def run_worker_forever() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = get_settings()
    if settings.auto_create_tables:
        init_db()

    worker_id = str(uuid.uuid4())
    state = WorkerRuntimeState()
    stop_event = threading.Event()
    record_worker_heartbeat(worker_id, settings.worker_mode, None)
    heartbeat_thread = threading.Thread(
        target=run_heartbeat_loop,
        args=(stop_event, state, worker_id, settings),
        name="worker-heartbeat",
        daemon=True,
    )
    heartbeat_thread.start()

    logger.info(
        "worker started worker_id=%s mode=%s poll_seconds=%s",
        worker_id,
        settings.worker_mode,
        settings.worker_poll_seconds,
    )
    try:
        while True:
            job_id = claim_next_job(
                worker_id=worker_id,
                worker_mode=settings.worker_mode,
            )
            if job_id is None:
                time.sleep(settings.worker_poll_seconds)
                continue
            state.set_current_job(job_id)
            try:
                record_worker_heartbeat(worker_id, settings.worker_mode, job_id)
                process_job(job_id, settings=settings, worker_id=worker_id)
            finally:
                state.set_current_job(None)
                record_worker_heartbeat(worker_id, settings.worker_mode, None)
    finally:
        stop_event.set()
        heartbeat_thread.join(timeout=settings.worker_heartbeat_seconds + 1)


def _duration_limit(video: Video, settings: Settings) -> float:
    """How much footage to accept, for a video whose length was checked by its header.

    A header can be wrong. Live recordings, and videos kept from before there was a
    limit, are left alone: 0 means no limit.
    """

    limit = settings.max_upload_duration_seconds
    recorded = video.duration_seconds
    if not limit or video.is_live_recording or recorded is None or recorded > limit + 1:
        return 0
    return limit + 5


def _get_job_for_update(db: Session, job_id: uuid.UUID) -> ProcessingJob:
    job = db.scalars(
        select(ProcessingJob)
        .where(ProcessingJob.id == job_id)
        .options(selectinload(ProcessingJob.video))
        .with_for_update()
    ).first()
    if job is None:
        raise LookupError(f"Processing job not found: {job_id}")
    if job.video is None:
        raise LookupError(f"Processing job has no video: {job_id}")
    return job


def _replace_video_results(db: Session, video_id: uuid.UUID, settings: Settings) -> None:
    tracks = db.scalars(select(FishTrack).where(FishTrack.video_id == video_id)).all()
    for track in tracks:
        db.delete(track)
    db.flush()
    # Cached fish clips belong to the tracks that are going away with this run.
    remove_video_clips(video_id, settings)


def _safe_error_message(exc: Exception, settings: Settings) -> str:
    message = str(exc) or exc.__class__.__name__
    for path, replacement in (
        (settings.upload_root, "<upload>"),
        (settings.job_root, "<job>"),
        (settings.output_root, "<output>"),
        (settings.detection_model_root, "<models>"),
        (settings.viame_root, "<viame>"),
    ):
        path_text = str(path)
        if path_text:
            message = message.replace(path_text, replacement)
    return message[:1000]


if __name__ == "__main__":
    run_worker_forever()
