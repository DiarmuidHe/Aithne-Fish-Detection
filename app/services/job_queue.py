"""Tell Lambda, through SQS, that a job is waiting. Does nothing for a local worker.

The database row is the job; the message only names it. A message that arrives twice,
or late, is therefore harmless: the handler looks at the row before doing anything.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import UTC, datetime, timedelta
from functools import lru_cache

from sqlalchemy import and_, func, or_, select
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings
from app.db.models import JobStatus, ProcessingJob, VideoProcessingStatus

logger = logging.getLogger(__name__)


class JobDispatchError(RuntimeError):
    def __init__(self):
        super().__init__("The video could not be queued for processing. Try again in a minute.")


@lru_cache(maxsize=4)
def _client(region: str, endpoint: str):
    import boto3
    from botocore.config import Config

    return boto3.client("sqs", region_name=region, endpoint_url=endpoint or None,
                        config=Config(connect_timeout=5, read_timeout=10,
                                      retries={"max_attempts": 4, "mode": "standard"}))


def send_job(job_id: uuid.UUID, settings: Settings) -> None:
    from botocore.exceptions import BotoCoreError, ClientError

    try:
        _client(settings.aws_region, settings.aws_endpoint_url).send_message(
            QueueUrl=settings.sqs_queue_url, MessageBody=json.dumps({"job_id": str(job_id)}))
    except (BotoCoreError, ClientError) as exc:
        logger.error("job could not be queued job_id=%s type=%s", job_id, type(exc).__name__)
        raise JobDispatchError() from exc


def dispatch(db: Session, job: ProcessingJob, settings: Settings) -> None:
    """Announce a committed job, or close it so the video is not left waiting for ever."""

    if settings.job_queue_backend != "sqs":
        return
    try:
        send_job(job.id, settings)
    except JobDispatchError as exc:
        _close(job, str(exc))
        db.commit()
        raise


def close_abandoned_jobs(session_factory: sessionmaker, settings: Settings) -> int:
    """Fail jobs Lambda stopped reporting on or never started, so they can be retried."""

    now = datetime.now(UTC)
    silent = now - timedelta(seconds=max(600, 5 * settings.job_stale_after_seconds))
    waiting = now - timedelta(seconds=settings.sqs_job_give_up_seconds)
    last_sign = func.coalesce(ProcessingJob.heartbeat_at, ProcessingJob.started_at)
    with session_factory() as db:
        jobs = db.scalars(
            select(ProcessingJob).where(or_(
                and_(ProcessingJob.status == JobStatus.PROCESSING.value, last_sign < silent),
                and_(ProcessingJob.status == JobStatus.QUEUED.value,
                     ProcessingJob.created_at < waiting),
            )).with_for_update(skip_locked=True)
        ).all()
        for job in jobs:
            _close(job, "Processing stopped unexpectedly. Run it again."
                   if job.status == JobStatus.PROCESSING.value
                   else "No GPU became available in time. Run it again later.")
            logger.warning("closed an abandoned job job_id=%s", job.id)
        db.commit()
        return len(jobs)


def _close(job: ProcessingJob, message: str) -> None:
    job.status = JobStatus.FAILED.value
    job.finished_at = datetime.now(UTC)
    job.error_message = message
    if job.video is not None:
        job.video.processing_status = VideoProcessingStatus.FAILED.value
