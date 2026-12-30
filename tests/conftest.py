from __future__ import annotations

import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings, get_settings
from app.db import models  # noqa: F401
from app.db.database import Base, get_db
from app.db.models import LiveMonitorSession, User, Video
from app.main import app
from app.services.auth import cookie_name, open_session

TEST_USER_ID = uuid.UUID("00000000-0000-4000-8000-000000000001")


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        database_url="sqlite://",
        upload_root=tmp_path / "uploads",
        job_root=tmp_path / "jobs",
        output_root=tmp_path / "outputs",
        live_scratch_root=tmp_path / "scratch",
        # Off by default so no test can reach a photo service by accident; the
        # reference tests turn it on with a transport of their own.
        species_reference_enabled=False,
        species_reference_root=tmp_path / "species-reference",
        frontend_dist=tmp_path / "frontend-dist",
        viame_mock=True,
        fishial_enabled=False,
        fishial_client_id=None,
        fishial_client_secret=None,
        viame_sample_csv=Path("tests/fixtures/sample_viame_output.csv"),
        min_fish_confidence=0.60,
        auto_create_tables=False,
    )


@pytest.fixture
def db_session_factory():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
    with factory() as db:
        db.add(User(id=TEST_USER_ID, username="tester"))
        db.commit()

    # Most tests are not about ownership and add rows directly. Those belong to the
    # account `client` is signed in as; test_auth.py checks the app sets it itself.
    @event.listens_for(factory, "before_flush")
    def default_owner(session, *_):
        for row in session.new:
            if isinstance(row, (Video, LiveMonitorSession)) and row.owner_id is None:
                row.owner_id = TEST_USER_ID

    try:
        yield factory
    finally:
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


@pytest.fixture
def anonymous(db_session_factory, test_settings: Settings):
    def override_get_db():
        db = db_session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_settings] = lambda: test_settings
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture
def client(anonymous, db_session_factory, test_settings: Settings):
    """A client signed in as the test account."""

    with db_session_factory() as db:
        token = open_session(db, test_settings, db.get(User, TEST_USER_ID))
    anonymous.cookies.set(cookie_name(test_settings), token)
    return anonymous


@pytest.fixture
def developer(client, db_session_factory):
    """`client`, once its account has been made a developer."""

    with db_session_factory() as db:
        db.get(User, TEST_USER_ID).role = "developer"
        db.commit()
    return client
