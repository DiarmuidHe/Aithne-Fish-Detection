"""AWS Lambda entry point: one SQS message, one processing job.

The work itself is ``processing_worker.process_job``, the same as on a local worker.
This file adds what is different about Lambda:

* A message may arrive twice. The job row says whether there is anything left to do.
* The time limit does not stop the code on Lambda Managed Instances, so the model is
  given a deadline that ends before Lambda's.
* A message must not be deleted until its job has an ending. Raising keeps it queued.
* The environment is reused, so nothing may be left in /tmp or running in a thread. A
  busy leftover thread would also keep the GPU from ever scaling to zero.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import uuid
from pathlib import Path

logger = logging.getLogger(__name__)
logging.getLogger().setLevel(logging.INFO)

# Kept back from the time limit for saving results and cutting thumbnails.
SAVE_RESERVE_SECONDS = 240


def _load_database_url() -> None:
    """Read the database address and password from Parameter Store, once per environment.

    Before anything imports ``app.db``, which connects using the setting it finds. The
    password is kept out of the function's own configuration, which more people can see.
    """

    name = os.environ.get("DATABASE_URL_PARAMETER")
    if name and "DATABASE_URL" not in os.environ:
        import boto3

        found = boto3.client("ssm").get_parameter(Name=name, WithDecryption=True)
        os.environ["DATABASE_URL"] = found["Parameter"]["Value"]


_load_database_url()

from app.config import Settings, get_settings  # noqa: E402
from app.db.database import SessionLocal  # noqa: E402
from app.workers.processing_worker import claim_job, process_job, record_job_heartbeat  # noqa: E402


class JobStillRunning(RuntimeError):
    """Another copy of this message is being worked on. Ask for this one again later."""


def handler(event, context) -> dict:
    for record in event.get("Records", []):
        try:
            job_id = uuid.UUID(str(json.loads(record["body"])["job_id"]))
        except (KeyError, TypeError, ValueError):
            # It will never become readable, so retrying would only repeat this.
            logger.error("ignored a message that does not name a job message_id=%s",
                         record.get("messageId"))
            continue
        run_job(job_id, context.get_remaining_time_in_millis() / 1000)
    return {"ok": True}


def run_job(job_id: uuid.UUID, remaining_seconds: float, settings: Settings | None = None,
            session_factory=SessionLocal, **process_options) -> str:
    settings = settings or get_settings()
    # Unique per attempt, so an attempt that lost its job can be told from the current one.
    worker_id = f"lambda-{uuid.uuid4()}"
    claim = claim_job(job_id, worker_id, settings, session_factory)
    if claim == "busy":
        raise JobStillRunning(f"Job {job_id} is already being processed")
    if claim != "claimed":
        logger.info("nothing to do job_id=%s reason=%s", job_id, claim)
        return claim

    stop = threading.Event()

    def beat() -> None:
        while not stop.wait(settings.worker_heartbeat_seconds):
            try:
                record_job_heartbeat(job_id, worker_id, session_factory)
            except Exception:  # noqa: BLE001 - one missed beat must not end the job
                logger.warning("job heartbeat failed job_id=%s", job_id)

    heartbeat = threading.Thread(target=beat, name="job-heartbeat")
    heartbeat.start()
    try:
        with tempfile.TemporaryDirectory(prefix="job-", ignore_cleanup_errors=True) as work:
            root = Path(work)
            process_job(
                job_id, session_factory=session_factory, worker_id=worker_id,
                settings=settings.model_copy(update={
                    "job_root": root / "jobs", "output_root": root / "outputs",
                    "upload_root": root / "uploads",
                    "viame_timeout_seconds": max(
                        60, int(min(settings.viame_timeout_seconds,
                                    remaining_seconds - SAVE_RESERVE_SECONDS))),
                }),
                **process_options,
            )
    finally:
        stop.set()
        heartbeat.join(timeout=30)
    return "processed"
