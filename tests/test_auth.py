"""Sign-in, sessions, and one account never reaching another's footage."""

from __future__ import annotations

import asyncio
import io
import uuid
from datetime import timedelta

import jwt
import pytest
from fastapi.routing import APIRoute
from pydantic import SecretStr
from sqlalchemy import select

from app import manage
from app.api import live as live_api
from app.config import Settings
from app.db.database import Base
from app.db.models import (
    AuthSession,
    CvatSync,
    FishDetection,
    FishTrack,
    LiveFishDetection,
    LiveFishTrack,
    LiveMonitorSession,
    LoginAttempt,
    ProcessingJob,
    ReviewedSpecies,
    ReviewRegion,
    User,
    Video,
    utc_now,
)
from app.db.scoping import OWNER_KEY, UNSCOPED, owner_conditions
from app.main import app
from app.services import auth, live_recording

PASSWORD = "correct horse battery"
OTHER_PASSWORD = "a different long phrase"


@pytest.fixture(scope="module")
def password_hash() -> str:
    return auth.hash_password(PASSWORD)


@pytest.fixture
def alice(db_session_factory, password_hash) -> uuid.UUID:
    return add_user(db_session_factory, "alice", password_hash)


@pytest.fixture
def bob(db_session_factory, password_hash) -> uuid.UUID:
    return add_user(db_session_factory, "bob", password_hash)


def add_user(factory, username, password_hash) -> uuid.UUID:
    with factory() as db:
        user = User(username=username, password_hash=password_hash)
        db.add(user)
        db.commit()
        return user.id


def login(client, username="alice", password=PASSWORD, **headers):
    return client.post("/auth/login", json={"username": username, "password": password},
                       headers=headers)


def upload(client, name="reef.mp4"):
    return client.post("/videos", files={"file": (name, io.BytesIO(b"not really a video"))})


def add_footage(factory, owner_id) -> dict[str, uuid.UUID]:
    """One of everything an account can own."""

    now = utc_now()
    box = {"x1": 1, "y1": 1, "x2": 9, "y2": 9}
    with factory() as db:
        session = LiveMonitorSession(owner_id=owner_id, source_url="https://camera.example/",
                                     source_key="coral-city", status="stopped")
        video = Video(owner_id=owner_id, original_filename="secret.mp4",
                      storage_path=f"/nowhere/{uuid.uuid4()}.mp4", camera_id="secret-camera",
                      processing_status="completed", model_name="m", pipeline_name="p",
                      confidence_threshold=.5, fps=10, width=10, height=10, duration_seconds=5)
        db.add_all([session, video])
        db.flush()
        job = ProcessingJob(video_id=video.id, status="completed")
        track = FishTrack(video_id=video.id, viame_track_id="1", first_frame=0, last_frame=1,
                          first_timestamp_seconds=0, last_timestamp_seconds=.1, detection_count=1,
                          mean_confidence=.9, max_confidence=.9, species="Secretus fishus")
        live_track = LiveFishTrack(session_id=session.id, first_seen_at=now, last_seen_at=now, **box)
        region = ReviewRegion(video_id=video.id, start_frame=0, end_frame=1, annotation_sha256="x")
        db.add_all([job, track, live_track, region, CvatSync(video_id=video.id, task_id=1),
                    ReviewedSpecies(video_id=video.id, cvat_track_id=1, species="Secretus fishus")])
        db.flush()
        db.add_all([
            FishDetection(fish_track_id=track.id, frame_number=0, confidence=.9, **box),
            LiveFishDetection(track_id=live_track.id, observed_at=now, frame_number=0,
                              confidence=.9, **box)])
        db.commit()
        return {"video_id": video.id, "job_id": job.id, "track_id": track.id,
                "session_id": session.id, "live_track_id": live_track.id, "region_id": region.id}


# --- Nothing works without signing in ------------------------------------------

PUBLIC = {"/health", "/auth/login", "/auth/logout", "/auth/me", "/static/app/{asset_path:path}",
          "/{client_route:path}"}


def api_routes():
    """Every route, however deeply FastAPI nests an included router."""

    def walk(routes, prefix=""):
        for route in routes:
            if isinstance(route, APIRoute):
                yield prefix + route.path, sorted(route.methods)
            elif hasattr(route, "original_router"):
                yield from walk(route.original_router.routes,
                                prefix + getattr(route.include_context, "prefix", ""))
    return list(walk(app.routes))


def test_every_route_but_the_public_ones_requires_a_session(anonymous):
    routes = api_routes()
    assert len(routes) > 50
    for path, methods in routes:
        if path in PUBLIC:
            continue
        url = path.replace("{action}", "process").replace("{kind}", "summary")
        while "{" in url:
            start, end = url.index("{"), url.index("}")
            url = url[:start] + str(uuid.uuid4()) + url[end + 1:]
        for method in methods:
            response = anonymous.request(method, url)
            assert response.status_code == 401, f"{method} {path} gave {response.status_code}"
            assert response.json() == {"detail": "Sign in to continue."}


def test_the_public_pages_carry_no_data(anonymous, alice, db_session_factory):
    add_footage(db_session_factory, alice)
    for path in ("/", "/library", "/login", "/health", "/auth/me"):
        response = anonymous.get(path)
        assert response.status_code == 200
        assert "secret" not in response.text.lower()
    assert anonymous.get("/auth/me").json() == {"user": None}


def test_an_anonymous_upload_is_refused_before_its_body_is_read(anonymous):
    """FastAPI spools a form to disk before it checks who sent it, so this cannot wait."""

    sent = []

    async def receive():
        raise AssertionError("the body was read")

    async def send(message):
        sent.append(message)

    asyncio.run(app({
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
        "scheme": "http", "path": "/videos", "raw_path": b"/videos", "query_string": b"",
        "root_path": "", "client": ("192.0.2.1", 1), "server": ("testserver", 80),
        "headers": [(b"host", b"testserver"), (b"content-length", b"1000000"),
                    (b"content-type", b"multipart/form-data; boundary=b")]}, receive, send))
    assert sent[0]["status"] == 401


# --- Signing in ----------------------------------------------------------------


def test_signing_in_sets_a_locked_down_cookie(anonymous, alice):
    response = login(anonymous, " ALICE ")
    assert response.status_code == 200
    assert response.json() == {"user": {"id": str(alice), "username": "alice"}}
    cookie = response.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie and "path=/" in cookie
    assert "domain" not in cookie
    assert PASSWORD not in response.text and "eyJ" not in response.text
    assert anonymous.get("/videos").status_code == 200


def test_the_password_is_stored_as_argon2id(password_hash):
    assert password_hash.startswith("$argon2id$")


def test_every_failed_sign_in_reads_the_same(anonymous, alice, db_session_factory):
    add_user(db_session_factory, "no-password", None)
    with db_session_factory() as db:
        db.add(User(username="disabled", is_active=False,
                    password_hash=db.get(User, alice).password_hash))
        db.commit()
    answers = [login(anonymous, name, password) for name, password in (
        ("alice", "wrong"), ("nobody", PASSWORD), ("no-password", PASSWORD), ("disabled", PASSWORD))]
    assert {(answer.status_code, answer.text) for answer in answers} == {
        (401, '{"detail":"The username or password is incorrect."}')}


def test_repeated_guesses_are_throttled_even_with_the_right_password(
        anonymous, alice, bob, test_settings, db_session_factory):
    for _ in range(test_settings.login_max_per_account_and_address):
        assert login(anonymous, password="wrong").status_code == 401
    blocked = login(anonymous)
    assert blocked.status_code == 429
    assert 0 < int(blocked.headers["retry-after"]) <= test_settings.login_window_seconds
    # Another account at the same address is not locked out with it.
    assert login(anonymous, "bob").status_code == 200

    with db_session_factory() as db:
        for attempt in db.scalars(select(LoginAttempt)):
            attempt.attempted_at -= timedelta(seconds=test_settings.login_window_seconds + 1)
        db.commit()
    assert login(anonymous).status_code == 200


def test_one_address_cannot_try_many_accounts(anonymous, test_settings, monkeypatch):
    monkeypatch.setattr(auth, "verify_password", lambda *_: False)
    codes = [login(anonymous, f"user{n}").status_code
             for n in range(test_settings.login_max_per_address + 1)]
    assert codes[:-1] == [401] * test_settings.login_max_per_address and codes[-1] == 429


def test_a_successful_sign_in_clears_earlier_mistakes(anonymous, alice, db_session_factory):
    login(anonymous, password="wrong")
    login(anonymous)
    with db_session_factory() as db:
        assert db.scalars(select(LoginAttempt)).all() == []


def test_ipv6_addresses_are_counted_by_network():
    assert auth.throttle_address("2001:db8:1:2:aaaa::1") == auth.throttle_address("2001:db8:1:2:bbbb::9")
    assert auth.throttle_address("::ffff:192.0.2.1") == auth.throttle_address("192.0.2.1")


# --- Sessions ------------------------------------------------------------------


def test_signing_out_ends_the_session_not_just_the_cookie(anonymous, alice, test_settings):
    login(anonymous)
    name = auth.cookie_name(test_settings)
    stolen = anonymous.cookies[name]
    response = anonymous.post("/auth/logout")
    assert response.status_code == 204 and "clear-site-data" in response.headers
    assert name not in anonymous.cookies
    anonymous.cookies.set(name, stolen)
    assert anonymous.get("/videos").status_code == 401


@pytest.mark.parametrize("change", [
    {"expires_at": timedelta(seconds=-1)}, {"last_seen_at": timedelta(hours=-3)}])
def test_a_session_ends_when_it_expires_or_goes_idle(client, db_session_factory, change):
    assert client.get("/videos").status_code == 200
    with db_session_factory() as db:
        session = db.scalars(select(AuthSession)).one()
        for name, delta in change.items():
            setattr(session, name, utc_now() + delta)
        db.commit()
    assert client.get("/videos").status_code == 401


def test_disabling_an_account_ends_its_sessions(anonymous, alice, db_session_factory):
    login(anonymous)
    with db_session_factory() as db:
        db.get(User, alice).is_active = False
        db.commit()
    assert anonymous.get("/videos").status_code == 401


def test_forged_and_altered_tokens_are_refused(client, test_settings):
    name = auth.cookie_name(test_settings)
    good = client.cookies[name]
    key = auth.signing_key(test_settings)
    claims = jwt.decode(good, key, algorithms=["HS256"], audience=auth.AUDIENCE)
    without_exp = {key_: value for key_, value in claims.items() if key_ != "exp"}
    forged = {
        "wrong key": jwt.encode(claims, "x" * 48, algorithm="HS256"),
        "unsigned": jwt.encode(claims, None, algorithm="none"),
        "other algorithm": jwt.encode(claims, "k" * 64, algorithm="HS512"),
        "expired": jwt.encode(claims | {"exp": 1}, key, algorithm="HS256"),
        "no expiry": jwt.encode(without_exp, key, algorithm="HS256"),
        "other audience": jwt.encode(claims | {"aud": "elsewhere"}, key, algorithm="HS256"),
        "another user": jwt.encode(claims | {"sub": str(uuid.uuid4())}, key, algorithm="HS256"),
        "unknown session": jwt.encode(claims | {"sid": str(uuid.uuid4())}, key, algorithm="HS256"),
        "malformed id": jwt.encode(claims | {"sid": "1 OR 1=1"}, key, algorithm="HS256"),
        "garbage": "not.a.token",
    }
    for label, token in forged.items():
        client.cookies.clear()
        client.cookies.set(name, token)
        assert client.get("/videos").status_code == 401, label
    client.cookies.clear()
    client.cookies.set(name, good)
    assert client.get("/videos").status_code == 200


def test_changing_the_password_signs_out_everywhere_else(anonymous, alice, test_settings):
    name = auth.cookie_name(test_settings)
    login(anonymous)
    elsewhere = anonymous.cookies[name]
    anonymous.cookies.clear()
    login(anonymous)

    def change(current, new):
        return anonymous.post("/auth/password",
                              json={"current_password": current, "new_password": new})

    assert change("wrong", OTHER_PASSWORD).status_code == 400
    assert change(PASSWORD, "short").status_code == 422
    assert change(PASSWORD, "alice-alice-alice").status_code == 422
    assert change(PASSWORD, OTHER_PASSWORD).status_code == 200
    assert anonymous.get("/videos").status_code == 200

    anonymous.cookies.clear()
    anonymous.cookies.set(name, elsewhere)
    assert anonymous.get("/videos").status_code == 401
    anonymous.cookies.clear()
    assert login(anonymous).status_code == 401
    assert login(anonymous, password=OTHER_PASSWORD).status_code == 200


# --- Requests and responses ----------------------------------------------------


def test_writes_from_other_origins_are_refused(client):
    for headers in ({"Origin": "https://evil.example"}, {"Origin": "null"},
                    # Same host, other port: same-site to a cookie, but not our page.
                    {"Origin": "http://testserver:8080"},
                    {"Sec-Fetch-Site": "cross-site"}, {"Sec-Fetch-Site": "same-site"}):
        response = client.post("/batch/process", json={}, headers=headers)
        assert response.status_code == 403, headers
    assert client.post("/batch/process", json={},
                       headers={"Origin": "http://testserver"}).status_code == 422


def test_oversized_bodies_are_refused(client, test_settings):
    test_settings.max_upload_bytes = 1024
    assert client.post("/batch/process", content=b"x" * (2 * 1024 * 1024)).status_code == 413

    def chunks():  # Declares no Content-Length.
        for _ in range(40):
            yield b"x" * 65536

    assert client.post("/batch/process", content=chunks(),
                       headers={"Content-Type": "application/json"}).status_code == 413
    assert client.post("/batch/process", headers={"Content-Length": "abc"}).status_code == 400


def test_unknown_hosts_are_refused(anonymous, test_settings):
    test_settings.allowed_hosts = "fish.example,localhost"
    assert anonymous.get("/health").status_code == 400
    assert anonymous.get("/health", headers={"Host": "fish.example:443"}).status_code == 200


def test_responses_are_hardened_and_private_ones_are_not_cached(client):
    response = client.get("/videos")
    assert "script-src 'self';" in response.headers["content-security-policy"]
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["cache-control"] == "no-store"
    assert "strict-transport-security" not in response.headers


def production(**changes) -> Settings:
    return Settings(_env_file=None, **{
        "environment": "production", "jwt_secret": "0123456789abcdef" * 4,
        "allowed_hosts": "fish.example",
        "database_url": "postgresql+psycopg://fish:a-long-random-one@db/fish"} | changes)


def test_production_refuses_unsafe_configuration():
    assert auth.production_problems(production()) == []
    assert auth.cookie_name(production()).startswith("__Host-")
    for change in ({"jwt_secret": None}, {"jwt_secret": "short"}, {"jwt_secret": "a" * 64},
                   {"allowed_hosts": "*"}, {"allowed_hosts": ""}, {"session_cookie_secure": False},
                   {"cvat_dev_mode": True}, {"database_url": "sqlite://"},
                   {"database_url": "postgresql+psycopg://fish:fish@db/fish"}):
        with pytest.raises(RuntimeError, match="Refusing to start"):
            auth.check_deployment(production(**change))
    with pytest.raises(ValueError):
        production(environment="prod")


def test_production_serves_no_api_documentation(client, test_settings):
    test_settings.environment = "production"
    test_settings.session_cookie_secure = False
    for path in ("/docs", "/openapi.json", "/redoc"):
        assert "swagger" not in client.get(path).text.lower()
    assert client.get("/docs").status_code == 404
    assert "strict-transport-security" in client.get("/health").headers


# --- One account, one library --------------------------------------------------


def test_every_model_is_either_scoped_or_deliberately_not():
    mapped = {mapper.class_ for mapper in Base.registry.mappers}
    scoped = set(owner_conditions(uuid.uuid4()))
    assert scoped | UNSCOPED == mapped and not scoped & UNSCOPED


def test_a_scoped_session_sees_only_its_owners_rows(db_session_factory, alice, bob):
    ours, theirs = add_footage(db_session_factory, alice), add_footage(db_session_factory, bob)
    for owner, footage, other in ((alice, ours, theirs), (bob, theirs, ours)):
        with db_session_factory() as db:
            db.info[OWNER_KEY] = owner
            for model in owner_conditions(owner):
                assert len(db.scalars(select(model)).all()) == 1, model
            assert db.get(Video, footage["video_id"]) is not None
            assert db.get(Video, other["video_id"]) is None
            assert db.get(FishTrack, other["track_id"], with_for_update=True) is None


def test_another_accounts_records_look_like_they_do_not_exist(
        anonymous, alice, bob, db_session_factory, test_settings):
    ids = add_footage(db_session_factory, bob)
    test_settings.cvat_dev_mode = True
    test_settings.cvat_username, test_settings.cvat_password = "u", SecretStr("p")
    # An admin gets the tools, but still not other people's footage.
    assert manage.main(["set-role", "alice", "admin"], db_session_factory) == 0
    login(anonymous)
    bodies = {
        "/tracks/{track_id}/review": {"review_state": "accepted"},
        "/tracks/{track_id}/species": {"species": "Gadus morhua"},
        "/live/tracks/{track_id}/species": {"species": "Gadus morhua"},
        "/cvat/videos/{video_id}/tracks/{track_id}/species": {"species": "unknown"},
        "/cvat/videos/{video_id}/review-regions": {"start_frame": 0, "end_frame": 1,
                                                   "review_minutes": 1},
    }
    checked = 0
    for path, methods in api_routes():
        if path in PUBLIC or not any(f"{{{name}}}" in path for name in ids):
            continue
        url = path.replace("{kind}", "summary")
        values = ids | ({"track_id": ids["live_track_id"]} if path.startswith("/live/") else {})
        if path.startswith("/cvat/"):
            values = values | {"track_id": 1}
        for name, value in values.items():
            url = url.replace(f"{{{name}}}", str(value))
        params = {"start_frame": 0, "end_frame": 1} if path.endswith("/tracks") else None
        for method in methods:
            response = anonymous.request(method, url, params=params, json=bodies.get(path))
            assert response.status_code == 404, f"{method} {path}: {response.status_code}"
            assert "secret" not in response.text.lower()
            checked += 1
    assert checked > 30

    with db_session_factory() as db:
        assert db.get(FishTrack, ids["track_id"]).review_state == "unreviewed"
        assert db.get(FishTrack, ids["track_id"]).manual_species is None


def test_lists_totals_and_exports_leave_other_accounts_out(
        anonymous, alice, bob, db_session_factory):
    theirs = add_footage(db_session_factory, bob)
    login(anonymous)
    listed = anonymous.get("/videos")
    assert listed.json() == [] and listed.headers["x-total-count"] == "0"
    assert anonymous.get("/videos/facets").json()["total"] == 0
    assert anonymous.get("/analytics/videos").json() == []
    assert anonymous.get("/species/search", params={"q": "secretus"}).json() == []
    assert anonymous.get("/live/latest", params={"source": "coral-city"}).json()["session"] is None
    assert anonymous.get("/system/status").json()["queue"] == {
        "queued": 0, "processing": 0, "failed": 0}
    assert "secret" not in anonymous.get("/exports/batch.csv").text
    video_id = str(theirs["video_id"])
    assert anonymous.get("/exports/batch.csv", params={"video_ids": video_id}).status_code == 404
    batch = anonymous.post("/batch/process", json={"video_ids": [video_id]}).json()
    assert batch["succeeded"] == 0
    assert anonymous.post("/tracks/review", json={
        "track_ids": [str(theirs["track_id"])], "review_state": "accepted"}).status_code == 404

    # The owner still sees all of it.
    login(anonymous, "bob")
    assert [row["id"] for row in anonymous.get("/videos").json()] == [video_id]
    assert "secret.mp4" in anonymous.get("/exports/batch.csv").text


def test_an_upload_belongs_to_whoever_made_it(anonymous, alice, bob, db_session_factory):
    login(anonymous)
    created = upload(anonymous)
    assert created.status_code == 201
    with db_session_factory() as db:
        assert db.scalars(select(Video)).one().owner_id == alice
    login(anonymous, "bob")
    assert anonymous.get(f"/videos/{created.json()['id']}").status_code == 404


def test_a_live_session_and_its_recording_belong_to_whoever_started_it(
        anonymous, alice, bob, db_session_factory, test_settings, tmp_path):
    test_settings.live_monitor_enabled, test_settings.viame_mock = True, False
    login(anonymous)
    started = anonymous.post("/live/start", json={"source": "coral-city"})
    assert started.status_code == 202

    login(anonymous, "bob")
    # The worker is shared, so bob is told it is busy, but not with what or whose.
    for camera in ("coral-city", "smartbay-cam1"):
        busy = anonymous.post("/live/start", json={"source": camera})
        assert busy.status_code == 409 and busy.json()["detail"] == live_api.WORKER_BUSY
    assert all(source["active_session_id"] is None
               for source in anonymous.get("/live/sources").json()["sources"])

    recording = tmp_path / "recording.mp4"
    recording.write_bytes(b"footage")
    with db_session_factory() as db:
        session = db.get(LiveMonitorSession, uuid.UUID(started.json()["id"]))
        assert session.owner_id == alice
        video = live_recording.register_live_recording_as_video(
            db, session, live_recording.AssembledRecording(
                path=recording, frames=4, width=10, height=10, fps=4.0, parts=(),
                truncated=False), test_settings)
        assert video.owner_id == alice


# --- Administration ------------------------------------------------------------


def test_accounts_are_managed_from_the_command_line(
        anonymous, db_session_factory, monkeypatch, capsys):
    def run(*args, password=None):
        monkeypatch.setattr("sys.stdin", io.StringIO(f"{password}\n"))
        code = manage.main([*args, *(["--password-stdin"] if password else [])], db_session_factory)
        captured = capsys.readouterr()
        assert password is None or password not in captured.out + captured.err
        return code

    assert run("create-user", "Carol", password=PASSWORD) == 0
    assert login(anonymous, "carol").status_code == 200
    assert run("create-user", "carol", password=PASSWORD) == 1
    assert run("create-user", "x", password=PASSWORD) == 1
    assert run("create-user", "dave", password="short") == 1
    assert run("set-password", "carol", password=OTHER_PASSWORD) == 0
    assert anonymous.get("/videos").status_code == 401
    assert run("rename-user", "carol", "caroline") == 0
    assert login(anonymous, "caroline", OTHER_PASSWORD).status_code == 200
    assert run("disable-user", "caroline") == 0
    assert anonymous.get("/videos").status_code == 401
    assert login(anonymous, "caroline", OTHER_PASSWORD).status_code == 401
    assert run("list-users") == 0
