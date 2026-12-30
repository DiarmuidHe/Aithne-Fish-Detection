"""Deleting a video removes its rows and files, only for its owner, never mid-processing."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from sqlalchemy import func, select

from app.db.models import (
    CvatSync, FishDetection, FishTrack, ProcessingJob, ReviewedSpecies, ReviewRegion, User, Video,
)
from app.services import storage
from app.services.auth import cookie_name, open_session
from app.services.track_clip import video_clip_directory
from app.workers.processing_worker import claim_next_job, process_job
from tests.test_aws import aws, keys, processed  # noqa: F401 - fixtures
from tests.test_library_api import complete, upload
from app.services.viame_runner import MockVIAMERunner

OWNED = (Video, FishTrack, FishDetection, ProcessingJob, CvatSync, ReviewRegion, ReviewedSpecies)


def counts(factory) -> dict[str, int]:
    with factory() as db:
        return {model.__name__: db.scalar(select(func.count()).select_from(model)) for model in OWNED}


def files(settings) -> set[Path]:
    return {path for root in (settings.upload_root, settings.job_root, settings.output_root)
            for path in root.rglob("*") if path.is_file()}


def test_a_deleted_video_leaves_no_rows_or_files(client, db_session_factory, test_settings):
    kept = complete(client, db_session_factory, test_settings, "kept.mp4")
    rows_before, files_before = counts(db_session_factory), files(test_settings)

    gone = complete(client, db_session_factory, test_settings, "gone.mp4")
    clips = video_clip_directory(UUID(gone), test_settings)
    clips.mkdir(parents=True)
    (clips / "x.mp4").write_bytes(b"clip")
    annotated = test_settings.output_root / "annotated.mp4"
    annotated.write_bytes(b"annotated")
    with db_session_factory() as db:
        db.get(Video, UUID(gone)).annotated_video_path = str(annotated)
        db.add_all([CvatSync(video_id=UUID(gone)),
                    ReviewRegion(video_id=UUID(gone), start_frame=0, end_frame=1,
                                 annotation_sha256="a"),
                    ReviewedSpecies(video_id=UUID(gone), cvat_track_id=1, species="Pollack")])
        db.commit()

    assert client.delete(f"/videos/{gone}").status_code == 204
    assert counts(db_session_factory) == rows_before
    assert files(test_settings) == files_before
    assert [row["id"] for row in client.get("/videos").json()] == [kept]
    assert client.delete(f"/videos/{gone}").status_code == 404


def test_another_accounts_video_cannot_be_deleted(client, db_session_factory, test_settings):
    video_id = upload(client)
    with db_session_factory() as db:
        other = User(id=uuid4(), username="other")
        db.add(other)
        db.commit()
        client.cookies.set(cookie_name(test_settings), open_session(db, test_settings, other))
    assert client.delete(f"/videos/{video_id}").status_code == 404
    assert client.post("/batch/delete", json={"video_ids": [video_id]}).json()["failed"] == 1
    assert counts(db_session_factory)["Video"] == 1 and files(test_settings)


def test_a_running_job_blocks_deletion_but_a_waiting_or_dead_one_does_not(
        client, db_session_factory, test_settings):
    waiting, running = upload(client), upload(client)
    client.post(f"/videos/{running}/process")
    job_id = claim_next_job(db_session_factory, "worker")
    client.post(f"/videos/{waiting}/process")

    result = client.post("/batch/delete", json={"video_ids": [waiting, running]}).json()
    assert [row["ok"] for row in result["results"]] == [True, False]
    assert "being processed" in result["results"][1]["error"]

    with db_session_factory() as db:
        db.get(ProcessingJob, job_id).heartbeat_at = datetime.now(UTC) - timedelta(days=1)
        db.commit()
    assert client.delete(f"/videos/{running}").status_code == 204


def test_a_worker_survives_its_video_being_deleted(client, db_session_factory, test_settings):
    video_id = upload(client)
    job_id = UUID(client.post(f"/videos/{video_id}/process").json()["id"])

    class Runner(MockVIAMERunner):
        def run(self, **options):
            result = super().run(**options)
            with db_session_factory() as db:
                db.get(ProcessingJob, job_id).heartbeat_at = datetime.now(UTC) - timedelta(days=1)
                db.commit()
            assert client.delete(f"/videos/{video_id}").status_code == 204
            return result

    process_job(job_id, settings=test_settings, session_factory=db_session_factory,
                runner=Runner(test_settings))
    assert not any(counts(db_session_factory).values())


def test_the_video_stays_listed_when_its_file_cannot_be_removed(
        client, db_session_factory, test_settings, monkeypatch):
    video_id = complete(client, db_session_factory, test_settings)
    before = counts(db_session_factory)

    def locked(*_, **__):
        raise PermissionError("in use")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", locked)
        response = client.delete(f"/videos/{video_id}")
    assert response.status_code == 503 and "in use" not in response.text
    assert counts(db_session_factory) == before
    assert client.delete(f"/videos/{video_id}").status_code == 204


def test_a_file_outside_the_upload_folder_is_left_alone(client, db_session_factory, tmp_path):
    video_id = upload(client)
    outside = tmp_path / "mine.mp4"
    outside.write_bytes(b"not the app's")
    with db_session_factory() as db:
        db.get(Video, UUID(video_id)).storage_path = str(outside)
        db.commit()
    assert client.delete(f"/videos/{video_id}").status_code == 204
    assert outside.exists()


def test_deleting_empties_the_bucket_too(aws, processed):  # noqa: F811
    aws.client.post(f"/videos/{processed}/fish-clips")
    assert {key.split("/")[0] for key in keys(aws)} >= {"videos", "clips", "thumbnails", "jobs"}
    assert aws.client.delete(f"/videos/{processed}").status_code == 204
    assert keys(aws) == set()


def test_a_bucket_that_refuses_keeps_the_video(aws, processed, monkeypatch):  # noqa: F811
    def refused(*_):
        raise storage.StorageError()

    before = keys(aws)
    monkeypatch.setattr(storage.S3Storage, "delete", refused)
    assert aws.client.delete(f"/videos/{processed}").status_code == 503
    assert keys(aws) == before
    assert aws.client.get(f"/videos/{processed}").status_code == 200
