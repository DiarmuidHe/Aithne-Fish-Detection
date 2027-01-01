"""The website running on Lambda: start-up, visitors' addresses, and annotation in parts."""

from __future__ import annotations

import asyncio
import json
import shutil
import time
import uuid
from datetime import timedelta
from itertools import pairwise
from types import SimpleNamespace
from uuid import UUID

import boto3
import cv2
import httpx
import numpy as np
import pytest
from botocore.exceptions import EndpointConnectionError
from sqlalchemy import select

from app import lambda_app, lambda_start, main
from app.config import Settings, get_settings
from app.db.models import FishTrack, Video, utc_now
from app.main import app
from app.services import annotation_parts, background_clips, storage, video_annotator
from app.services.auth import production_problems
from tests.test_aws import BUCKET, aws, keys, processed, sign_in  # noqa: F401


@pytest.fixture
def parts(aws, processed, db_session_factory, monkeypatch):  # noqa: F811
    """A processed four-second video whose annotated copy is drawn in two parts."""

    settings = Settings.model_validate(aws.settings.model_dump() | {
        "annotation_function": "aithne-tasks", "annotation_part_seconds": 10})
    # The video row says what ffprobe was told to say; make that two parts of 20 frames.
    with db_session_factory() as db:
        video = db.get(Video, UUID(processed))
        video.fps, video.duration_seconds = 10.0, 15.0
        db.commit()
    app.dependency_overrides[get_settings] = lambda: settings
    sent = []
    monkeypatch.setattr(annotation_parts, "_client", lambda region: SimpleNamespace(
        invoke=lambda **call: sent.append(call)))
    # This computer may have no ffmpeg; the image test joins for real.
    monkeypatch.setattr(video_annotator, "_make_browser_compatible", lambda *_: None)
    monkeypatch.setattr(annotation_parts, "_concatenate",
                        lambda paths, target: shutil.copy(paths[0], target))

    def annotate():
        response = aws.client.post(f"/videos/{processed}/annotate")
        assert response.status_code == 202, response.text
        return [json.loads(call["Payload"]) for call in sent]

    return SimpleNamespace(
        id=processed, sent=sent, annotate=annotate, settings=settings, client=aws.client, aws=aws,
        video=lambda: aws.client.get(f"/videos/{processed}").json(),
        run=lambda event: annotation_parts.run_part(event, settings, db_session_factory))


def annotated(parts) -> set[str]:
    return {key for key in keys(parts.aws) if key.startswith("annotated/")}


def test_an_annotated_video_is_drawn_in_parts_and_joined_once(parts):
    first, second = parts.annotate()
    assert parts.sent[0]["InvocationType"] == "Event"
    assert (first["first_frame"], first["last_frame"]) == (0, 75)
    assert (second["first_frame"], second["last_frame"]) == (75, None)
    assert parts.video()["annotation_state"] == "working"
    # Asking again while it is being drawn does not start it twice.
    assert len(parts.annotate()) == 2

    assert parts.run(second) == "drawn"
    assert parts.run(second) == "drawn", "a repeated event must not count as another part"
    assert parts.video()["annotated_at"] is None
    assert parts.run(first) == "joined"

    video = parts.video()
    assert video["annotated_at"] and video["annotation_state"] is None
    assert len(annotated(parts)) == 1, "the parts must not be left in the bucket"
    assert parts.run(first) == "not needed"
    link = parts.client.get(f"/videos/{parts.id}/annotated-video", follow_redirects=False)
    assert link.status_code == 307


def test_a_second_user_can_neither_start_nor_see_it(parts, db_session_factory):
    sign_in(parts.aws, db_session_factory, "stranger")
    assert parts.client.post(f"/videos/{parts.id}/annotate").status_code == 404
    assert parts.sent == []


def test_a_review_during_drawing_cancels_it(parts, db_session_factory):
    first, second = parts.annotate()
    parts.run(first)
    with db_session_factory() as db:
        track = db.scalars(select(FishTrack)).first().id
    assert parts.client.patch(f"/tracks/{track}/review",
                              json={"review_state": "accepted"}).status_code == 200
    assert parts.run(second) == "not needed"
    video = parts.video()
    assert video["annotated_at"] is None and video["annotation_state"] is None


def test_work_finished_after_the_video_was_deleted_leaves_no_files(parts, monkeypatch):
    first, second = parts.annotate()
    real = video_annotator._render_video

    def deleted_meanwhile(**options):
        assert parts.client.delete(f"/videos/{parts.id}").status_code == 204
        return real(**options)

    monkeypatch.setattr(video_annotator, "_render_video", deleted_meanwhile)
    assert parts.run(first) == "not needed"
    assert parts.run(second) == "not needed"
    assert annotated(parts) == set()


def test_a_failed_part_is_reported_and_can_be_retried(parts, monkeypatch):
    first, second = parts.annotate()
    parts.run(first)
    with monkeypatch.context() as broken:
        broken.setattr(video_annotator, "_render_video",
                       lambda **_: (_ for _ in ()).throw(RuntimeError(f"s3://{BUCKET}/secret")))
        assert parts.run(second) == "failed"
    video = parts.video()
    assert video["annotation_state"] == "failed" and BUCKET not in video["annotation_error"]
    assert annotated(parts) == set()
    parts.sent.clear()
    for event in parts.annotate():
        parts.run(event)
    assert parts.video()["annotated_at"] and parts.video()["annotation_error"] is None


def test_a_function_that_cannot_be_reached_is_reported(parts, monkeypatch):
    def refuse(**_):
        raise EndpointConnectionError(endpoint_url="https://lambda")

    monkeypatch.setattr(annotation_parts, "_client", lambda region: SimpleNamespace(invoke=refuse))
    response = parts.client.post(f"/videos/{parts.id}/annotate")
    assert response.status_code == 409 and "could not be started" in response.json()["detail"]
    assert parts.video()["annotation_state"] == "failed"


def clips(parts, method="post"):
    response = getattr(parts.client, method)(f"/videos/{parts.id}/fish-clips")
    assert response.status_code == 200, response.text
    return response.json(), response.headers.get("x-clips-state")


def cut(parts, db_session_factory):
    event = json.loads(parts.sent[-1]["Payload"])
    assert event["task"] == "cut-clips"
    return background_clips.run(event, parts.settings, db_session_factory)


def test_fish_clips_are_cut_in_the_background(parts, db_session_factory):
    assert clips(parts) == ([], "cutting")
    assert clips(parts) == ([], "cutting") and len(parts.sent) == 1, "asking twice starts it once"
    assert cut(parts, db_session_factory) == "cut"
    found, state = clips(parts, "get")
    assert len(found) == 2 and state is None
    assert clips(parts)[1] is None and len(parts.sent) == 1, "nothing is left to cut"


def test_clips_that_fail_are_reported_and_can_be_retried(parts, db_session_factory, monkeypatch):
    clips(parts)
    with monkeypatch.context() as broken:
        broken.setattr(background_clips, "generate_track_clips",
                       lambda *_, **__: (_ for _ in ()).throw(RuntimeError()))
        assert cut(parts, db_session_factory) == "failed"
    assert clips(parts, "get") == ([], "failed")
    assert clips(parts) == ([], "cutting")
    assert cut(parts, db_session_factory) == "cut"
    assert clips(parts, "get")[1] is None


def test_clips_cut_after_the_video_was_deleted_are_removed(parts, db_session_factory, monkeypatch):
    clips(parts)
    real = background_clips.generate_track_clips

    def deleted_at_the_end(*arguments, **options):
        done = real(*arguments, **options)
        before = {key: parts.aws.s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()
                  for key in keys(parts.aws) if key.startswith("clips/")}
        assert before and parts.client.delete(f"/videos/{parts.id}").status_code == 204
        for key, body in before.items():
            parts.aws.s3.put_object(Bucket=BUCKET, Key=key, Body=body)
        return done

    monkeypatch.setattr(background_clips, "generate_track_clips", deleted_at_the_end)
    cut(parts, db_session_factory)
    assert not [key for key in keys(parts.aws) if key.startswith("clips/")]


def test_clips_whose_function_vanished_can_be_started_again(parts):
    clips(parts)
    stored = {f"clips/{parts.id}/cutting-{int(time.time()) - 5 * 3600}": 0}
    assert background_clips.state(UUID(parts.id), stored) == "failed"


def test_a_run_whose_function_vanished_is_closed(parts, db_session_factory):
    parts.annotate()
    assert annotation_parts.close_abandoned_annotations(db_session_factory, parts.settings) == 0
    with db_session_factory() as db:
        db.get(Video, UUID(parts.id)).annotation_seen_at = utc_now() - timedelta(hours=5)
        db.commit()
    assert annotation_parts.close_abandoned_annotations(db_session_factory, parts.settings) == 1
    assert parts.video()["annotation_state"] == "failed"


def test_batch_annotation_says_it_was_started(parts):
    result = parts.client.post("/batch/annotate", json={"video_ids": [parts.id]}).json()
    assert result["results"][0]["ok"] and result["results"][0]["status"] == "started"


@pytest.mark.parametrize("seconds, fps, expected", [
    (600, 30, 4), (149, 30, 1), (None, None, 1), (36000, 30, 8), (1, 1, 1),
])
def test_parts_cover_every_frame_once(test_settings, seconds, fps, expected):
    found = annotation_parts.plan(Video(duration_seconds=seconds, fps=fps), test_settings)
    assert len(found) == expected
    assert found[0][0] == 0 and found[-1][1] is None
    assert all(end == start for (_, end), (start, _) in pairwise(found))


def test_parts_hold_exactly_their_own_frames(tmp_path):
    """A white bar moves 16 pixels every frame, so a skipped or repeated frame shows."""

    source = tmp_path / "numbered.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 64))
    for number in range(40):
        frame = np.zeros((64, 640, 3), np.uint8)
        frame[:, number * 16:number * 16 + 16] = 255
        writer.write(frame)
    writer.release()
    seen = []
    for index, (first, last) in enumerate([(0, 15), (15, 30), (30, None), (45, None)]):
        target = tmp_path / f"{index}.mp4"
        *_, count = video_annotator._render_video(
            cv2=cv2, source_path=source, temp_path=target, video=Video(fps=10),
            annotations_by_frame={}, include_species=False, first_frame=first, last_frame=last)
        assert count == [15, 15, 10, 0][index]
        capture = cv2.VideoCapture(str(target))
        while count and (frame := capture.read())[0]:
            columns = frame[1].mean(axis=(0, 2)).reshape(40, 16).mean(axis=1)
            seen.append(int(columns.argmax()))
        capture.release()
    assert seen == list(range(40))


def through_gateway(headers: list[tuple[str, str]]) -> str:
    async def whoami(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": scope["client"][0].encode()})

    async def ask():
        transport = httpx.ASGITransport(lambda_app.GatewayVisitor(whoami))
        async with httpx.AsyncClient(transport=transport, base_url="http://site") as client:
            return (await client.get("/", headers=headers)).text

    return asyncio.run(ask())


def test_the_visitors_address_comes_from_the_gateway_only():
    real = json.dumps({"identity": {"sourceIp": "203.0.113.9"}})
    forged = json.dumps({"identity": {"sourceIp": "10.0.0.1"}})
    assert through_gateway([("X-Forwarded-For", "10.0.0.1"),
                            ("x-amzn-request-context", real)]) == "203.0.113.9"
    assert through_gateway([("x-amzn-request-context", forged),
                            ("x-amzn-request-context", real)]) == "203.0.113.9"
    for broken in ("", "{}", "[]", "nonsense"):
        assert through_gateway([("x-amzn-request-context", broken)]) == "unknown"


def test_secrets_come_from_parameter_store(aws, monkeypatch):  # noqa: F811
    import os

    monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-west-1")
    store = boto3.client("ssm")
    for name in ("DATABASE_URL", "JWT_SECRET"):
        # Registers the name with monkeypatch, so what is loaded is removed afterwards.
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
        monkeypatch.setenv(f"{name}_PARAMETER", f"/aithne/{name.lower()}")
    store.put_parameter(Name="/aithne/database_url", Value="postgres", Type="SecureString")
    with pytest.raises(RuntimeError, match="/aithne/jwt_secret"):
        lambda_start.load_secrets()
    store.put_parameter(Name="/aithne/jwt_secret", Value="signing", Type="SecureString")
    lambda_start.load_secrets()
    assert (os.environ["DATABASE_URL"], os.environ["JWT_SECRET"]) == ("postgres", "signing")


def test_fishial_is_refused_on_lambda(test_settings):
    on = Settings.model_validate(test_settings.model_dump() | {
        "environment": "production", "on_lambda": True, "fishial_enabled": True,
        "fishial_client_id": "id", "fishial_client_secret": "secret"})
    assert any("FISHIAL" in problem for problem in production_problems(on))


def test_abandoned_jobs_are_checked_by_requests_at_most_once_a_minute(
        client, test_settings, monkeypatch):
    checked = []
    monkeypatch.setattr(main, "_close_abandoned", checked.append)
    monkeypatch.setattr(main, "_last_check", -1000.0)
    client.get("/videos")
    assert checked == [], "the server has its own loop"
    on = test_settings.model_copy(update={"on_lambda": True})
    app.dependency_overrides[get_settings] = lambda: on
    for _ in range(3):
        assert client.get("/videos").status_code == 200
    assert len(checked) == 1


def test_accounts_are_managed_without_showing_the_password(aws, monkeypatch):  # noqa: F811
    monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-west-1")
    boto3.client("ssm").put_parameter(Name="/aithne/new", Value="a long password", Type="SecureString")
    asked = []

    def fake(arguments):
        import sys

        asked.append((arguments, sys.stdin.readline()))
        print("Created ann.")

    monkeypatch.setattr("app.manage.main", fake)
    event = {"task": "manage", "arguments": ["create-user", "ann"], "password_parameter": "/aithne/new"}
    assert lambda_app.run_task(event) == "Created ann."
    assert asked == [(["create-user", "ann", "--password-stdin"], "a long password")]


def test_an_unknown_task_is_refused():
    with pytest.raises(ValueError):
        lambda_app.run_task({"task": str(uuid.uuid4())})
    assert storage.ANNOTATED == "annotated"


def test_the_functions_settings_are_ones_the_app_knows():
    """A misspelled name in the setup files would be ignored without a word."""

    from app.services.annotation_parts import COMPRESS_TIMEOUT_SECONDS, GIVE_UP_AFTER
    from tests.test_aws import _aws_file

    known = {name.upper() for name in Settings.model_fields}
    # boto3's, the adapter's, and app.lambda_start's own.
    other = {"LAMBDA_ROLE", "DATABASE_URL_PARAMETER", "JWT_SECRET_PARAMETER"}
    for name in ("website-function.json", "tasks-function.json"):
        variables = _aws_file(name)["Environment"]["Variables"]
        assert {key for key in variables
                if not key.startswith(("AWS_LWA_", "AWS_ENDPOINT_URL_"))} <= known | other
    timeout = _aws_file("tasks-function.json")["Timeout"]
    waiting = _aws_file("tasks-events.json")["MaximumEventAgeInSeconds"]
    assert COMPRESS_TIMEOUT_SECONDS < timeout
    assert waiting + timeout < GIVE_UP_AFTER.total_seconds()
