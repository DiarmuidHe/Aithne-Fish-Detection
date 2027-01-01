"""S3 storage, direct uploads, the SQS queue and the Lambda handler, against a simulator."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit
from uuid import UUID, uuid4

import boto3
import pytest
from moto import mock_aws
from pydantic import ValidationError
from sqlalchemy import select

from app.config import Settings, get_settings
from app.db.models import FishTrack, ProcessingJob, User, Video, utc_now
from app.main import app
from app.services import job_queue, storage, video_service
from app.services.auth import cookie_name, open_session
from app.services.job_queue import close_abandoned_jobs
from app.services.video_service import VideoMetadata
from app.services.viame_runner import MockVIAMERunner
from app.workers import lambda_handler, model_inference
from app.workers.processing_worker import claim_job, process_job, record_job_heartbeat
from tests.conftest import TEST_USER_ID
from tests.test_track_clips import _write_test_video

BUCKET, REGION = "aithne-test-bucket", "eu-west-1"
ORIGIN = f"https://{BUCKET}.s3.{REGION}.amazonaws.com"


@pytest.fixture
def aws(client, test_settings, monkeypatch, tmp_path):
    """The app as it runs on AWS. Everything reaches a simulator inside this process."""

    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.setenv(name, "testing")
    # Never the developer's own account, whatever is configured on this machine.
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    # So a test can tell whether anything was left in the temporary folder.
    (tmp_path / "temporary").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "temporary"))
    storage._client.cache_clear()
    job_queue._client.cache_clear()
    with mock_aws():
        s3 = boto3.client("s3", region_name=REGION)
        s3.create_bucket(Bucket=BUCKET, CreateBucketConfiguration={"LocationConstraint": REGION})
        sqs = boto3.client("sqs", region_name=REGION)
        queue = sqs.create_queue(QueueName="jobs")["QueueUrl"]
        on_aws = Settings.model_validate(test_settings.model_dump() | {
            "storage_backend": "s3", "s3_bucket": BUCKET, "aws_region": REGION,
            "job_queue_backend": "sqs", "sqs_queue_url": queue, "deployment_mode": "gpu",
        })
        app.dependency_overrides[get_settings] = lambda: on_aws
        monkeypatch.setattr("app.services.track_clip._bucket_counts", None)
        metadata = SimpleNamespace(value=VideoMetadata(640, 360, 10.0, 4.0, "mpeg4"), asked=[])

        def probe(path):
            metadata.asked.append(path)
            return metadata.value

        # The host running the tests has no ffprobe; the image test uses the real one.
        monkeypatch.setattr("app.services.direct_upload.extract_video_metadata", probe)
        yield SimpleNamespace(client=client, settings=on_aws, s3=s3, sqs=sqs, queue=queue,
                              metadata=metadata)
    storage._client.cache_clear()
    job_queue._client.cache_clear()


def keys(aws) -> set[str]:
    return {row["Key"] for row in aws.s3.list_objects_v2(Bucket=BUCKET).get("Contents", [])}


def messages(aws) -> list[dict]:
    found = aws.sqs.receive_message(QueueUrl=aws.queue, MaxNumberOfMessages=10)
    return [json.loads(row["Body"]) for row in found.get("Messages", [])]


def sign_in(aws, db_session_factory, username) -> UUID:
    with db_session_factory() as db:
        user = User(id=uuid4(), username=username)
        db.add(user)
        db.commit()
        aws.client.cookies.set(cookie_name(aws.settings), open_session(db, aws.settings, user))
        return user.id


def send_file(aws, body: bytes = b"video bytes", filename="reef.mp4") -> str:
    """The two steps a browser takes before asking the server to look."""

    ticket = aws.client.post("/videos/uploads",
                             json={"filename": filename, "size_bytes": len(body)})
    assert ticket.status_code == 201, ticket.text
    aws.s3.put_object(Bucket=BUCKET, Key=ticket.json()["fields"]["key"], Body=body)
    return ticket.json()["upload_id"]


def complete(aws, upload_id, filename="reef.mp4", **extra):
    return aws.client.post(f"/videos/uploads/{upload_id}/complete",
                           json={"filename": filename, **extra})


@pytest.fixture
def processed(aws, db_session_factory, tmp_path):
    """A real video, uploaded and run through the Lambda code with sample detections."""

    source = tmp_path / "source.mp4"
    _write_test_video(source)
    video_id = complete(aws, send_file(aws, source.read_bytes())).json()["id"]
    job_id = aws.client.post(f"/videos/{video_id}/process").json()["id"]
    assert run(aws, db_session_factory, UUID(job_id)) == "processed"
    return video_id


def run(aws, db_session_factory, job_id: UUID, runner=None) -> str:
    # In the image the queue setting is unset, because Lambda reads the queue.
    in_lambda = aws.settings.model_copy(update={
        "job_queue_backend": "local", "viame_mock": False, "detection_models_enabled": True,
        "smartbay_round_3_checkpoint": Path(__file__),
    })
    return lambda_handler.run_job(
        job_id, 1800, settings=in_lambda, session_factory=db_session_factory,
        runner=runner or MockVIAMERunner(aws.settings))


# --- Settings and the page's security policy -----------------------------------


def test_files_stay_on_disk_unless_s3_is_chosen(test_settings, client):
    assert storage.storage_for(test_settings) is None
    assert test_settings.job_queue_backend == "local"
    options = client.get("/videos/upload-options").json()
    assert options["direct"] is False and options["max_duration_seconds"] == 600
    refused = client.post("/videos/uploads", json={"filename": "a.mp4", "size_bytes": 1})
    assert refused.status_code == 409
    assert "amazonaws" not in client.get("/health").headers["content-security-policy"]


@pytest.mark.parametrize("values", [
    {"storage_backend": "s3", "aws_region": REGION},
    {"storage_backend": "s3", "aws_region": REGION, "s3_bucket": "*"},
    {"storage_backend": "s3", "aws_region": REGION, "s3_bucket": "has.dots"},
    {"storage_backend": "s3", "aws_region": "eu-west-1; script-src *", "s3_bucket": BUCKET},
    {"storage_backend": "s3", "s3_bucket": BUCKET},
    {"storage_backend": "s3", "aws_region": REGION, "s3_bucket": BUCKET,
     "max_upload_bytes": 6 * 1024**3},
    {"job_queue_backend": "sqs", "sqs_queue_url": "https://queue"},
])
def test_incomplete_aws_settings_stop_the_app(values):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **values)


def test_the_page_may_reach_our_bucket_and_no_other(aws):
    policy = dict(part.strip().split(" ", 1) for part in
                  aws.client.get("/health").headers["content-security-policy"].split(";"))
    for name in ("img-src", "media-src", "connect-src"):
        assert ORIGIN in policy[name].split()
    assert "*" not in " ".join(policy.values())
    assert ORIGIN not in policy["script-src"] and ORIGIN not in policy["default-src"]


# --- Uploading straight to S3 ----------------------------------------------------


def test_an_upload_link_is_for_one_key_type_and_size(aws):
    import base64

    ticket = aws.client.post("/videos/uploads",
                             json={"filename": "Reef.MP4", "size_bytes": 5}).json()
    assert ticket["url"].rstrip("/") == ORIGIN
    key = f"incoming/{TEST_USER_ID}/{ticket['upload_id']}.mp4"
    assert ticket["fields"]["key"] == key
    policy = json.loads(base64.b64decode(ticket["fields"]["policy"]))
    assert {"key": key} in policy["conditions"] and {"bucket": BUCKET} in policy["conditions"]
    assert {"Content-Type": "video/mp4"} in policy["conditions"]
    assert ["content-length-range", 1, aws.settings.max_upload_bytes] in policy["conditions"]


def test_a_checked_upload_joins_the_library_once(aws, db_session_factory):
    upload_id = send_file(aws)
    first = complete(aws, upload_id, camera_id="Pier")
    assert first.status_code == 201
    video = first.json()
    assert (video["duration_seconds"], video["camera_id"], video["size_bytes"]) == (4.0, "Pier", 11)
    # Out of reach of the upload form, which has not expired yet.
    assert keys(aws) == {f"videos/{TEST_USER_ID}/{upload_id}.mp4"}
    assert BUCKET not in first.text
    assert complete(aws, upload_id).json()["id"] == video["id"]
    with db_session_factory() as db:
        assert len(db.scalars(select(Video)).all()) == 1


@pytest.mark.parametrize(("found", "message"), [
    (VideoMetadata(640, 360, 25.0, 754.0, "h264"),
     "This video is 12:34 long. The limit is 10:00."),
    (VideoMetadata(640, 360, 25.0, None, "h264"), "The length of this video could not be read."),
    (VideoMetadata(), "This file could not be read as a video."),
])
def test_unsuitable_uploads_are_refused_and_deleted(aws, found, message):
    aws.metadata.value = found
    response = complete(aws, send_file(aws))
    assert response.status_code == 400
    assert response.json()["detail"].startswith(message)
    assert keys(aws) == set()
    assert aws.client.get("/videos").json() == []


def test_size_and_type_are_checked_on_what_arrived(aws):
    assert aws.client.post("/videos/uploads",
                           json={"filename": "a.exe", "size_bytes": 1}).status_code == 400
    too_big = {"filename": "a.mp4", "size_bytes": aws.settings.max_upload_bytes + 1}
    assert aws.client.post("/videos/uploads", json=too_big).status_code == 413
    upload_id = send_file(aws, b"more than ten bytes")
    aws.settings.max_upload_bytes = 10
    assert complete(aws, upload_id).status_code == 413
    assert keys(aws) == set()
    assert complete(aws, uuid4()).status_code == 404


def test_the_server_does_not_also_accept_large_files_itself(aws):
    response = aws.client.post("/videos", files={"file": ("a.mp4", b"0" * (2 * 1024 * 1024))})
    assert response.status_code == 413


def test_nobody_can_finish_another_accounts_upload(aws, db_session_factory):
    upload_id = send_file(aws)
    sign_in(aws, db_session_factory, "bob")
    assert complete(aws, upload_id).status_code == 404
    assert keys(aws) == {f"incoming/{TEST_USER_ID}/{upload_id}.mp4"}


def test_a_link_is_probed_without_following_playlists(monkeypatch):
    seen = {}

    def fake_run(command, **options):
        seen["command"] = command
        return SimpleNamespace(returncode=1, stdout="")

    monkeypatch.setattr(video_service.subprocess, "run", fake_run)
    video_service.extract_video_metadata(f"{ORIGIN}/a.mp4?signature")
    formats = seen["command"][seen["command"].index("-format_whitelist") + 1].split(",")
    assert not {"hls", "dash", "concat"} & set(formats)
    assert "file" not in seen["command"][seen["command"].index("-protocol_whitelist") + 1]


# --- The limit where files stay on this server -----------------------------------


def test_a_long_local_upload_is_refused_but_a_live_recording_is_not(
    client, test_settings, db_session_factory, tmp_path, monkeypatch,
):
    monkeypatch.setattr(video_service, "extract_video_metadata",
                        lambda path: VideoMetadata(640, 360, 25.0, 3661.0, "h264"))
    response = client.post("/videos", files={"file": ("long.mp4", b"bytes", "video/mp4")})
    assert response.status_code == 400
    assert "1:01:01 long. The limit is 10:00" in response.json()["detail"]
    assert list(test_settings.upload_root.iterdir()) == []

    recording = tmp_path / "live.mp4"
    recording.write_bytes(b"bytes")
    with db_session_factory() as db:
        video = video_service.register_video_from_path(
            db, recording, "live.mp4", test_settings, owner_id=TEST_USER_ID)
        assert video.duration_seconds == 3661.0


def test_footage_longer_than_its_header_says_is_stopped(tmp_path, monkeypatch):
    source, output = tmp_path / "source.mp4", tmp_path / "tracks.csv"
    _write_test_video(source, frame_count=40)
    checkpoint = tmp_path / "weights"
    checkpoint.write_bytes(b"weights")
    monkeypatch.setattr(model_inference, "_load_detector",
                        lambda *_: lambda frame: ([], [], []))
    arguments = ["x", "rfdetr", "m", str(checkpoint), video_service.file_sha256(checkpoint),
                 str(source), str(output), "--fps", "10", "--score", ".4", "--high", ".4",
                 "--low", ".2", "--new", ".4", "--buffer", "30"]
    monkeypatch.setattr(sys, "argv", [*arguments, "--max-seconds", "2"])
    with pytest.raises(SystemExit) as stopped:
        model_inference.main()
    assert stopped.value.code == model_inference.TOO_LONG_EXIT_CODE
    output.unlink()
    monkeypatch.setattr(sys, "argv", [*arguments, "--max-seconds", "5"])
    model_inference.main()


# --- Queueing ---------------------------------------------------------------------


def test_processing_puts_the_job_on_the_queue(aws):
    video_id = complete(aws, send_file(aws)).json()["id"]
    job = aws.client.post(f"/videos/{video_id}/process")
    assert job.status_code == 202
    assert messages(aws) == [{"job_id": job.json()["id"]}]
    # Asking again returns the waiting job and does not queue a second run.
    assert aws.client.post(f"/videos/{video_id}/process").json()["id"] == job.json()["id"]
    assert messages(aws) == []


def test_aws_offers_only_the_model_in_the_image(aws):
    models = aws.client.get("/system/detection-models").json()
    assert [(row["id"], row["available"]) for row in models] == [("smartbay-round-3", True)]
    video_id = complete(aws, send_file(aws)).json()["id"]
    assert aws.client.post(f"/videos/{video_id}/process?model_id=sam3").status_code == 422
    aws.client.post(f"/videos/{video_id}/process")
    assert aws.client.get(f"/videos/{video_id}").json()["model_name"] == "SmartBay Round 3"
    status = aws.client.get("/system/status").json()
    assert status["ready"] is True and "Lambda" in status["worker"]["message"]


def test_a_queue_failure_is_shown_and_can_be_retried(aws):
    video_id = complete(aws, send_file(aws)).json()["id"]
    good, aws.settings.sqs_queue_url = aws.settings.sqs_queue_url, aws.queue + "-missing"
    response = aws.client.post(f"/videos/{video_id}/process")
    assert response.status_code == 503 and "could not be queued" in response.json()["detail"]
    assert aws.client.get(f"/videos/{video_id}").json()["processing_status"] == "failed"
    batch = aws.client.post("/batch/process", json={"video_ids": [video_id]}).json()
    assert "could not be queued" in batch["results"][0]["error"]
    aws.settings.sqs_queue_url = good
    assert aws.client.post(f"/videos/{video_id}/process").status_code == 202


def test_jobs_lambda_abandoned_are_closed(aws, db_session_factory):
    ids = []
    for _ in range(3):
        video_id = complete(aws, send_file(aws)).json()["id"]
        ids.append(UUID(aws.client.post(f"/videos/{video_id}/process").json()["id"]))
    with db_session_factory() as db:
        dead, waiting, recent = (db.get(ProcessingJob, job_id) for job_id in ids)
        dead.status, dead.heartbeat_at = "processing", utc_now() - timedelta(hours=1)
        waiting.created_at = utc_now() - timedelta(hours=7)
        db.commit()
        assert close_abandoned_jobs(db_session_factory, aws.settings) == 2
        for job in (dead, waiting, recent):
            db.refresh(job)
        assert (dead.status, waiting.status, recent.status) == ("failed", "failed", "queued")
        assert "stopped unexpectedly" in dead.error_message and "No GPU" in waiting.error_message
        assert dead.video.processing_status == "failed"


# --- The Lambda handler ------------------------------------------------------------


def test_a_job_runs_end_to_end_and_leaves_nothing_behind(
    aws, processed, db_session_factory, monkeypatch,
):
    video = aws.client.get(f"/videos/{processed}").json()
    assert video["processing_status"] == "completed"
    assert len(video["content_sha256"]) == 64
    assert aws.client.get(f"/videos/{processed}/tracks?accepted_only=false").json()
    job_id = video["latest_job"]["id"]
    assert f"jobs/{job_id}/viame_tracks.csv" in keys(aws)
    assert [key for key in keys(aws) if key.startswith(f"thumbnails/{processed}/")]
    assert os.listdir(tempfile.gettempdir()) == []
    # The same message again, after the job has ended.
    before = aws.client.get(f"/videos/{processed}/tracks?accepted_only=false").json()
    assert run(aws, db_session_factory, UUID(job_id)) == "completed"
    assert aws.client.get(f"/videos/{processed}/tracks?accepted_only=false").json() == before


def test_a_duplicate_waits_while_the_first_copy_runs(aws, db_session_factory):
    video_id = complete(aws, send_file(aws)).json()["id"]
    job_id = UUID(aws.client.post(f"/videos/{video_id}/process").json()["id"])
    assert claim_job(job_id, "first", aws.settings, db_session_factory) == "claimed"
    with pytest.raises(lambda_handler.JobStillRunning):
        run(aws, db_session_factory, job_id)
    # The first copy's environment died without a word: the next one takes over.
    with db_session_factory() as db:
        db.get(ProcessingJob, job_id).heartbeat_at = utc_now() - timedelta(minutes=10)
        db.commit()
    assert claim_job(job_id, "second", aws.settings, db_session_factory) == "claimed"
    record_job_heartbeat(job_id, "first", db_session_factory)
    with db_session_factory() as db:
        assert db.get(ProcessingJob, job_id).worker_id == "second"


def test_results_from_a_worker_that_lost_the_job_are_dropped(aws, db_session_factory):
    video_id = complete(aws, send_file(aws)).json()["id"]
    job_id = UUID(aws.client.post(f"/videos/{video_id}/process").json()["id"])

    class Overtaken(MockVIAMERunner):
        def run(self, **options):
            with db_session_factory() as db:
                db.get(ProcessingJob, job_id).worker_id = "somebody-else"
                db.commit()
            return super().run(**options)

    run(aws, db_session_factory, job_id, Overtaken(aws.settings))
    with db_session_factory() as db:
        assert db.get(ProcessingJob, job_id).status == "processing"
        assert db.scalars(select(FishTrack)).all() == []


def test_a_failure_is_recorded_without_naming_the_bucket(aws, db_session_factory):
    video_id = complete(aws, send_file(aws)).json()["id"]
    job_id = UUID(aws.client.post(f"/videos/{video_id}/process").json()["id"])
    aws.s3.delete_object(Bucket=BUCKET, Key=next(iter(keys(aws))))
    assert run(aws, db_session_factory, job_id) == "processed"
    job = aws.client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "failed" and job["error_message"] == "The file is not in storage."
    assert os.listdir(tempfile.gettempdir()) == []


def test_the_handler_reads_messages_and_survives_nonsense(monkeypatch):
    seen = []
    monkeypatch.setattr(lambda_handler, "run_job", lambda *args: seen.append(args))
    context = SimpleNamespace(get_remaining_time_in_millis=lambda: 1_800_000)
    job_id = uuid4()
    bodies = ["not json", "[]", '{"job_id": 7}', json.dumps({"job_id": str(job_id)})]
    lambda_handler.handler({"Records": [{"messageId": "1", "body": body} for body in bodies]},
                           context)
    assert seen == [(job_id, 1800.0)]
    assert run_missing(monkeypatch) == "missing"


def run_missing(monkeypatch) -> str:
    monkeypatch.undo()
    monkeypatch.setattr(lambda_handler, "claim_job", lambda *_: "missing")
    return lambda_handler.run_job(uuid4(), 100, settings=Settings(_env_file=None))


def test_the_database_password_comes_from_parameter_store():
    """In its own process: it must happen before the database module is imported."""

    code = """
import boto3
from moto import mock_aws
with mock_aws():
    boto3.client("ssm").put_parameter(Name="/aithne/db", Type="SecureString",
                                      Value="postgresql+psycopg://u:from-ssm@db/x")
    import app.workers.lambda_handler
    from app.db.database import engine
    assert engine.url.password == "from-ssm"
"""
    env = {key: value for key, value in os.environ.items() if key != "DATABASE_URL"} | {
        "DATABASE_URL_PARAMETER": "/aithne/db", "AWS_DEFAULT_REGION": REGION,
        "AWS_ACCESS_KEY_ID": "testing", "AWS_SECRET_ACCESS_KEY": "testing",
        "FISHIAL_PREPROCESS": "none"}
    env.pop("AWS_PROFILE", None)
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


# --- Showing files ------------------------------------------------------------------


def signed(response) -> tuple[str, dict]:
    assert response.status_code == 307, response.text
    link = urlsplit(response.headers["location"])
    assert f"{link.scheme}://{link.netloc}" == ORIGIN
    return link.path.lstrip("/"), parse_qs(link.query)


def test_media_is_served_by_short_lived_links_to_its_owner_only(
    aws, processed, db_session_factory,
):
    get = lambda path: aws.client.get(path, follow_redirects=False)  # noqa: E731
    key, query = signed(get(f"/videos/{processed}/source-video"))
    assert key.startswith(f"videos/{TEST_USER_ID}/") and query["X-Amz-Expires"] == ["900"]

    thumbnails = aws.client.get(f"/videos/{processed}/thumbnails").json()
    key, _ = signed(get(thumbnails[0]["url"]))
    assert key in keys(aws)

    clips = aws.client.post(f"/videos/{processed}/fish-clips").json()
    assert clips and all(clip["cached"] is False for clip in clips)
    listed = aws.client.get(f"/videos/{processed}/fish-clips").json()
    assert [clip["size_bytes"] for clip in listed] == [clip["size_bytes"] for clip in clips]
    key, query = signed(get(clips[0]["url"] + "?download=true"))
    assert key in keys(aws)
    assert query["response-content-disposition"][0].startswith("attachment")
    assert aws.client.get("/videos").json()[0]["clip_count"] == len(clips)

    annotated = aws.client.post(f"/videos/{processed}/annotate")
    assert annotated.status_code == 200, annotated.text
    first, _ = signed(get(annotated.json()["url"]))
    aws.client.post(f"/videos/{processed}/annotate")
    second, _ = signed(get(annotated.json()["url"]))
    assert second in keys(aws) and first not in keys(aws)
    # Rendered on this server, but kept only in the bucket.
    assert not list(aws.settings.output_root.rglob("*.mp4"))
    assert not list(aws.settings.output_root.rglob("*.jpg"))

    sign_in(aws, db_session_factory, "bob")
    for path in (f"/videos/{processed}/source-video", f"/videos/{processed}/annotated-video",
                 f"/videos/{processed}/thumbnails", thumbnails[0]["url"], clips[0]["url"]):
        response = get(path)
        assert response.status_code == 404 and "location" not in response.headers


def test_a_new_run_removes_the_old_runs_images(aws, processed, db_session_factory):
    aws.client.post(f"/videos/{processed}/fish-clips")
    old = {key for key in keys(aws) if key.startswith(("clips/", "thumbnails/"))}
    job_id = aws.client.post(f"/videos/{processed}/process").json()["id"]
    run(aws, db_session_factory, UUID(job_id))
    left = {key for key in keys(aws) if key.startswith(("clips/", "thumbnails/"))}
    assert left & old <= {f"thumbnails/{processed}/complete.json"}


def test_previews_are_not_recut_on_every_visit(aws, processed, monkeypatch):
    aws.s3.delete_object(Bucket=BUCKET, Key=next(
        key for key in keys(aws) if key.startswith("thumbnails/") and key.endswith(".jpg")))

    def downloaded(*_):
        raise AssertionError("the whole video was downloaded again")

    monkeypatch.setattr(storage.S3Storage, "fetch", downloaded)
    assert aws.client.get(f"/videos/{processed}/thumbnails").status_code == 200


def test_one_fish_can_be_read_back_from_a_stored_video(aws, processed, db_session_factory):
    import cv2

    from app.services.species_request import footage_for_track

    with db_session_factory() as db:
        reader = footage_for_track(db, db.scalars(select(FishTrack)).first(), aws.settings).reader(cv2)
    assert [number for number, _ in reader.read([0, 3])] == [0, 3]
    reader.close()
    assert os.listdir(tempfile.gettempdir()) == []


def test_videos_from_before_s3_are_still_served_from_disk(aws, db_session_factory, test_settings):
    test_settings.upload_root.mkdir(parents=True, exist_ok=True)
    path = test_settings.upload_root / "old.mp4"
    path.write_bytes(b"old bytes")
    with db_session_factory() as db:
        video = Video(original_filename="old.mp4", storage_path=str(path), model_name="m",
                      pipeline_name="p", confidence_threshold=0.5, processing_status="completed")
        db.add(video)
        db.commit()
        video_id = video.id
    assert aws.client.get(f"/videos/{video_id}/source-video").content == b"old bytes"


def test_a_location_in_another_bucket_is_never_signed(aws, db_session_factory):
    with db_session_factory() as db:
        video = Video(original_filename="x.mp4", storage_path="s3://someone-else/x.mp4",
                      model_name="m", pipeline_name="p", confidence_threshold=0.5)
        db.add(video)
        db.commit()
        video_id = video.id
    response = aws.client.get(f"/videos/{video_id}/source-video", follow_redirects=False)
    assert response.status_code == 503 and "someone-else" not in response.text


def test_the_local_worker_still_runs_without_aws(client, test_settings, db_session_factory):
    video_id = client.post("/videos", files={"file": ("a.mp4", b"bytes", "video/mp4")}).json()["id"]
    job_id = client.post(f"/videos/{video_id}/process").json()["id"]
    process_job(UUID(job_id), settings=test_settings, session_factory=db_session_factory)
    assert client.get(f"/jobs/{job_id}").json()["status"] == "completed"


# --- The files in deploy/aws ---


def _aws_file(name: str) -> dict:
    return json.loads((Path("deploy/aws") / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name, service, operation, member", [
    ("bucket-cors.json", "s3", "PutBucketCors", "CORSConfiguration"),
    ("bucket-lifecycle.json", "s3", "PutBucketLifecycleConfiguration", "LifecycleConfiguration"),
    ("queue.json", "sqs", "CreateQueue", "Attributes"),
    ("dead-letter-queue.json", "sqs", "CreateQueue", "Attributes"),
    ("capacity-provider.json", "lambda", "CreateCapacityProvider", None),
    ("function.json", "lambda", "CreateFunction", None),
    ("function-scaling.json", "lambda", "PutFunctionScalingConfig", None),
    ("queue-trigger.json", "lambda", "CreateEventSourceMapping", None),
    ("bucket-cors-trial.json", "s3", "PutBucketCors", "CORSConfiguration"),
    ("website-function.json", "lambda", "CreateFunction", None),
    ("tasks-function.json", "lambda", "CreateFunction", None),
    ("tasks-events.json", "lambda", "PutFunctionEventInvokeConfig", None),
])
def test_aws_files_match_the_api_they_are_sent_to(name, service, operation, member):
    from botocore.session import get_session
    from botocore.validate import ParamValidator

    model = get_session().get_service_model(service).operation_model(operation).input_shape
    shape = model.members[member] if member else model
    report = ParamValidator().validate(_aws_file(name), shape)
    assert not report.has_errors(), report.generate_report()


def test_aws_limits_agree_with_each_other_and_cap_the_gpu():
    function, queue = _aws_file("function.json"), _aws_file("queue.json")
    scaling = _aws_file("function-scaling.json")
    provider = function["CapacityProviderConfig"]["LambdaManagedInstancesCapacityProviderConfig"]
    # AWS asks for six times the time limit, so a slow GPU start does not lose a job.
    assert int(queue["VisibilityTimeout"]) >= 6 * function["Timeout"]
    assert json.loads(queue["RedrivePolicy"])["maxReceiveCount"] == "5"
    assert scaling["FunctionScalingConfig"] == {
        "MinExecutionEnvironments": 0, "MaxExecutionEnvironments": 1}
    assert provider["PerExecutionEnvironmentMaxConcurrency"] == 1
    assert _aws_file("capacity-provider.json")["CapacityProviderScalingConfig"]["MaxVCpuCount"] == 12
    assert scaling["Qualifier"] == "$LATEST.PUBLISHED"
    assert _aws_file("queue-trigger.json")["FunctionName"].endswith(":$LATEST.PUBLISHED")


def test_aws_files_are_filled_in_completely_and_grant_nothing_wide(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("fill", "deploy/aws/fill.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    values = {"ACCOUNT_ID": "123456789012", "REGION": "eu-west-1", "BUCKET_NAME": "a-bucket",
              "SITE_DOMAIN": "fish.example.org", "SUBNET_ID_1": "subnet-1a", "SUBNET_ID_2": "subnet-2b",
              "LAMBDA_SECURITY_GROUP_ID": "sg-3c", "IMAGE_TAG": "v1",
              "TRIAL_DOMAIN": "new.example.org", "PRIVATE_SUBNET_ID_1": "subnet-3c",
              "PRIVATE_SUBNET_ID_2": "subnet-4d", "WEB_SECURITY_GROUP_ID": "sg-5e",
              "WEBSITE_IMAGE_TAG": "v1"}
    paths = tool.templates()
    assert len(paths) == 20
    for path in paths:
        text = tool.fill(path.read_text(encoding="utf-8"), values)
        json.loads(text)
        assert not tool.FIND.search(text)
        if path.parent.name == "policies":
            for statement in json.loads(text)["Statement"]:
                actions = statement["Action"]
                assert not any("*" in action for action in
                               ([actions] if isinstance(actions, str) else actions))
                assert statement.get("Resource") != "*"
    with pytest.raises(ValueError, match="REGION"):
        tool.fill("REGION", values | {"REGION": ""})
