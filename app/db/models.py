from __future__ import annotations

import enum
import json
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.database import Base
from app.db.types import GUID


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class VideoProcessingStatus(str, enum.Enum):
    UPLOADED = "uploaded"
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class JobStatus(str, enum.Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class User(Base):
    """An account. Every upload and live session belongs to exactly one."""

    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True, default=uuid.uuid4)
    # Stored normalised (see app.services.auth.normalise_username), so uniqueness
    # is case-insensitive on every database.
    username: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    # Argon2id. NULL means no password has been set, and such an account cannot
    # sign in at all until an administrator sets one.
    password_hash: Mapped[str | None] = mapped_column(String(255), nullable=True)
    is_active: Mapped[bool] = mapped_column(
        Boolean, default=True, server_default=text("true"), nullable=False
    )
    # One of app.services.auth.ROLES. It opens tools, never other people's footage.
    role: Mapped[str] = mapped_column(
        String(16), default="user", server_default="user", nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    password_changed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class AuthSession(Base):
    """The server's half of a sign-in. A token is only good while its row is.

    A bare JWT cannot be taken back before it expires. Keeping the row lets signing
    out, changing a password or disabling an account end a session at once.
    """

    __tablename__ = "auth_sessions"

    id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        GUID(), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    last_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class LoginAttempt(Base):
    """One unsuccessful (or still undecided) password check, for throttling.

    In the database rather than in memory so the limit holds across API processes
    and restarts. The account is a keyed hash because people do type passwords into
    the username box.
    """

    __tablename__ = "login_attempts"

    id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True, default=uuid.uuid4)
    account_key: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    client_address: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    attempted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False, index=True
    )


class Video(Base):
    __tablename__ = "videos"

    id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True, default=uuid.uuid4)
    # RESTRICT: removing an account must never silently take its footage with it.
    owner_id: Mapped[uuid.UUID] = mapped_column(
        GUID(), ForeignKey("users.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    original_filename: Mapped[str] = mapped_column(String(512), nullable=False)
    storage_path: Mapped[str] = mapped_column(String(1024), nullable=False, unique=True)
    camera_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    processing_status: Mapped[str] = mapped_column(
        String(32), default=VideoProcessingStatus.UPLOADED.value, nullable=False, index=True
    )
    fps: Mapped[float | None] = mapped_column(Float, nullable=True)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    codec: Mapped[str | None] = mapped_column(String(128), nullable=True)
    size_bytes: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    content_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    viame_version: Mapped[str | None] = mapped_column(String(128), nullable=True)
    model_name: Mapped[str] = mapped_column(String(256), nullable=False)
    model_version: Mapped[str | None] = mapped_column(String(128), nullable=True)
    pipeline_name: Mapped[str] = mapped_column(String(512), nullable=False)
    confidence_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    annotated_video_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    annotated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # An annotated video being drawn in parts by app.services.annotation_parts. The run id
    # tells parts of the current run from those of one that was cancelled.
    annotation_run_id: Mapped[uuid.UUID | None] = mapped_column(GUID(), nullable=True)
    annotation_state: Mapped[str | None] = mapped_column(String(16), nullable=True)
    annotation_seen_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    annotation_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    # A completed live session is registered here as an ordinary video so the
    # existing annotation, review and export paths work on camera footage unchanged.
    is_live_recording: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default=text("false"), nullable=False
    )
    source_session_id: Mapped[uuid.UUID | None] = mapped_column(
        GUID(),
        ForeignKey("live_monitor_sessions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    jobs: Mapped[list["ProcessingJob"]] = relationship(
        back_populates="video", cascade="all, delete-orphan"
    )
    tracks: Mapped[list["FishTrack"]] = relationship(
        back_populates="video", cascade="all, delete-orphan"
    )

    def discard_annotation(self) -> None:
        """Forget the annotated video, and any being drawn: the results have changed."""

        self.annotated_video_path = None
        self.annotated_at = None
        self.annotation_run_id = None
        self.annotation_state = None
        self.annotation_error = None

    @property
    def latest_job(self) -> "ProcessingJob | None":
        if not self.jobs:
            return None
        return max(self.jobs, key=lambda job: (job.created_at, str(job.id)))


class CvatSync(Base):
    """Development-only mirror of a video and its initial VIAME suggestions."""

    __tablename__ = "cvat_syncs"

    video_id: Mapped[uuid.UUID] = mapped_column(
        GUID(), ForeignKey("videos.id", ondelete="CASCADE"), primary_key=True
    )
    task_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="queued")
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    imported_job_id: Mapped[uuid.UUID | None] = mapped_column(GUID(), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    video: Mapped[Video] = relationship()


class ReviewRegion(Base):
    """A person's explicit certification of a bounded part of a CVAT video."""

    __tablename__ = "review_regions"

    id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True, default=uuid.uuid4)
    video_id: Mapped[uuid.UUID] = mapped_column(
        GUID(), ForeignKey("videos.id", ondelete="CASCADE"), nullable=False, index=True
    )
    start_frame: Mapped[int] = mapped_column(Integer, nullable=False)
    end_frame: Mapped[int] = mapped_column(Integer, nullable=False)
    boxes_complete: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    ids_complete: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    species_complete: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    annotation_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    review_minutes: Mapped[float | None] = mapped_column(Float, nullable=True)
    completed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    __table_args__ = (
        CheckConstraint("start_frame >= 0 AND end_frame >= start_frame", name="ck_review_region_frames"),
        UniqueConstraint("video_id", "start_frame", "end_frame", name="uq_review_region_bounds"),
    )


class ReviewedSpecies(Base):
    """Human species decision keyed to the corrected CVAT track identity."""

    __tablename__ = "reviewed_species"

    video_id: Mapped[uuid.UUID] = mapped_column(
        GUID(), ForeignKey("videos.id", ondelete="CASCADE"), primary_key=True
    )
    cvat_track_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    species: Mapped[str] = mapped_column(String(256), nullable=False)
    reviewed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)


class ProcessingJob(Base):
    __tablename__ = "processing_jobs"

    id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True, default=uuid.uuid4)
    video_id: Mapped[uuid.UUID] = mapped_column(
        GUID(), ForeignKey("videos.id", ondelete="CASCADE"), nullable=False, index=True
    )
    status: Mapped[str] = mapped_column(
        String(32), default=JobStatus.QUEUED.value, nullable=False, index=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    stdout_log_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    stderr_log_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    output_csv_path: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    worker_mode: Mapped[str] = mapped_column(String(16), nullable=False, default="mock", index=True)
    worker_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    configuration_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")

    video: Mapped[Video] = relationship(back_populates="jobs")

    __table_args__ = (
        Index("ix_processing_jobs_status_created", "status", "created_at"),
        Index(
            "uq_processing_jobs_one_active_per_video",
            "video_id",
            unique=True,
            postgresql_where=text("status IN ('queued', 'processing')"),
            sqlite_where=text("status IN ('queued', 'processing')"),
        ),
    )

    @property
    def configuration(self) -> dict[str, Any]:
        try:
            value = json.loads(self.configuration_json)
        except (TypeError, json.JSONDecodeError):
            return {}
        return value if isinstance(value, dict) else {}


class WorkerHeartbeat(Base):
    __tablename__ = "worker_heartbeats"

    worker_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    mode: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    last_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False, index=True
    )
    current_job_id: Mapped[uuid.UUID | None] = mapped_column(GUID(), nullable=True)


class FishTrack(Base):
    __tablename__ = "fish_tracks"

    id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True, default=uuid.uuid4)
    video_id: Mapped[uuid.UUID] = mapped_column(
        GUID(), ForeignKey("videos.id", ondelete="CASCADE"), nullable=False, index=True
    )
    viame_track_id: Mapped[str] = mapped_column(String(128), nullable=False)
    processing_job_id: Mapped[uuid.UUID | None] = mapped_column(
        GUID(), ForeignKey("processing_jobs.id"), nullable=True, index=True
    )
    review_state: Mapped[str] = mapped_column(
        String(32), default="unreviewed", server_default="unreviewed", nullable=False
    )
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    first_frame: Mapped[int] = mapped_column(Integer, nullable=False)
    last_frame: Mapped[int] = mapped_column(Integer, nullable=False)
    first_timestamp_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    last_timestamp_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    detection_count: Mapped[int] = mapped_column(Integer, nullable=False)
    mean_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    max_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    species: Mapped[str | None] = mapped_column(String(256), nullable=True)
    species_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Operator-requested Fishial identification, kept apart from the detector's own
    # ``species`` so a classifier's answer never overwrites what VIAME reported.
    # "none" means nobody has asked; the remaining states match a live track's.
    fishial_state: Mapped[str] = mapped_column(
        String(16), default="none", server_default="none", nullable=False
    )
    fishial_species: Mapped[str | None] = mapped_column(String(256), nullable=True)
    fishial_species_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    fishial_frames_used: Mapped[int] = mapped_column(
        Integer, default=0, server_default="0", nullable=False
    )
    fishial_votes_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    fishial_requested_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    fishial_completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    fishial_quality_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    # What a person decided this fish is, kept apart from both machines for the
    # same reason they are kept apart from each other: three different sources of
    # a name, and a reviewer needs to know which one they are reading. A human
    # answer outranks both when the dashboard has to show one name, and clearing
    # it restores the machine's without having destroyed anything.
    manual_species: Mapped[str | None] = mapped_column(String(256), nullable=True)
    manual_species_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    video: Mapped[Video] = relationship(back_populates="tracks")
    detections: Mapped[list["FishDetection"]] = relationship(
        back_populates="fish_track",
        cascade="all, delete-orphan",
        order_by="FishDetection.frame_number",
    )

    @property
    def fishial_votes(self) -> dict[str, Any]:
        try:
            value = json.loads(self.fishial_votes_json)
        except (TypeError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}

    __table_args__ = (
        CheckConstraint(
            "review_state IN ('unreviewed', 'reviewed', 'accepted', 'rejected', 'needs-review')",
            name="ck_fish_tracks_review_state",
        ),
        CheckConstraint(
            "fishial_state IN ('none','submitted','identified','review_required','error')",
            name="ck_fish_tracks_fishial_state",
        ),
        UniqueConstraint("video_id", "viame_track_id", name="uq_fish_track_video_viame_id"),
        Index("ix_fish_tracks_video_confidence", "video_id", "max_confidence"),
    )


class FishDetection(Base):
    __tablename__ = "fish_detections"

    id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True, default=uuid.uuid4)
    fish_track_id: Mapped[uuid.UUID] = mapped_column(
        GUID(), ForeignKey("fish_tracks.id", ondelete="CASCADE"), nullable=False, index=True
    )
    frame_number: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    timestamp_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    x1: Mapped[float] = mapped_column(Float, nullable=False)
    y1: Mapped[float] = mapped_column(Float, nullable=False)
    x2: Mapped[float] = mapped_column(Float, nullable=False)
    y2: Mapped[float] = mapped_column(Float, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    class_name: Mapped[str | None] = mapped_column(String(256), nullable=True)
    class_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)

    fish_track: Mapped[FishTrack] = relationship(back_populates="detections")

    __table_args__ = (Index("ix_fish_detections_track_frame", "fish_track_id", "frame_number"),)


LIVE_OPEN_STATUSES = ("queued", "starting", "running", "reconnecting", "stopping")


class LiveMonitorSession(Base):
    __tablename__ = "live_monitor_sessions"

    id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True, default=uuid.uuid4)
    # The recording a session becomes inherits this.
    owner_id: Mapped[uuid.UUID] = mapped_column(
        GUID(), ForeignKey("users.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    source_url: Mapped[str] = mapped_column(Text, nullable=False)
    source_key: Mapped[str] = mapped_column(String(64), default="coral-city", nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="queued", nullable=False)
    stop_requested: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    stopped_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_frame_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    worker_id: Mapped[str | None] = mapped_column(String(128))
    error_message: Mapped[str | None] = mapped_column(Text)
    snapshot_path: Mapped[str | None] = mapped_column(String(1024))
    frames_processed: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    dropped_segments: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    reconnect_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    species_id_enabled: Mapped[bool] = mapped_column(Boolean, default=False, server_default=text("false"), nullable=False)
    species_id_fish_target: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    species_id_frames_per_fish: Mapped[int] = mapped_column(Integer, default=5, server_default="5", nullable=False)
    species_id_fish_enrolled: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    species_id_api_calls: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    # Calls an operator asked for on one chosen fish. Counted apart from the
    # automatic budget so a manual request can never starve the session's own.
    species_id_manual_api_calls: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    species_id_candidate_pool_size: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    species_id_calls_saved: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    # Frozen at session start so a later edit to the camera registry cannot
    # retroactively reinterpret a completed session's regional filtering.
    species_id_region: Mapped[str | None] = mapped_column(String(64))

    __table_args__ = (
        Index("uq_live_monitor_open_source", "source_key", unique=True,
              postgresql_where=text("status IN ('queued','starting','running','reconnecting','stopping')"),
              sqlite_where=text("status IN ('queued','starting','running','reconnecting','stopping')")),
    )


class LiveFishTrack(Base):
    __tablename__ = "live_fish_tracks"

    id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True, default=uuid.uuid4)
    session_id: Mapped[uuid.UUID] = mapped_column(
        GUID(), ForeignKey("live_monitor_sessions.id", ondelete="CASCADE"), index=True)
    status: Mapped[str] = mapped_column(String(32), default="active", nullable=False)
    first_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    finalized_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finalization_reason: Mapped[str | None] = mapped_column(String(32))
    detection_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    max_confidence: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    mean_confidence: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    species: Mapped[str | None] = mapped_column(String(256))
    x1: Mapped[float] = mapped_column(Float, nullable=False)
    y1: Mapped[float] = mapped_column(Float, nullable=False)
    x2: Mapped[float] = mapped_column(Float, nullable=False)
    y2: Mapped[float] = mapped_column(Float, nullable=False)
    crop_path: Mapped[str | None] = mapped_column(String(1024))
    clip_path: Mapped[str | None] = mapped_column(String(1024))
    media_error: Mapped[str | None] = mapped_column(Text)
    fishial_state: Mapped[str] = mapped_column(String(16), default="disabled", server_default="disabled", nullable=False)
    fishial_species: Mapped[str | None] = mapped_column(String(256))
    fishial_species_confidence: Mapped[float | None] = mapped_column(Float)
    fishial_frames_used: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    fishial_votes_json: Mapped[str | None] = mapped_column(Text)
    fishial_requested_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    fishial_completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    fishial_quality_score: Mapped[float | None] = mapped_column(Float)
    # The same operator-assigned name a library track carries; see FishTrack.
    manual_species: Mapped[str | None] = mapped_column(String(256))
    manual_species_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    __table_args__ = (
        Index("ix_live_tracks_session_status", "session_id", "status"),
        CheckConstraint(
            "fishial_state IN ('disabled','candidate','pending','ready','submitted',"
            "'identified','review_required','error')",
            name="ck_live_fish_tracks_fishial_state",
        ),
    )

    @property
    def fishial_votes(self) -> dict[str, Any]:
        try:
            value = json.loads(self.fishial_votes_json)
        except (TypeError, ValueError):
            return {}
        return value if isinstance(value, dict) else {}


class LiveFishDetection(Base):
    __tablename__ = "live_fish_detections"

    id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True, default=uuid.uuid4)
    track_id: Mapped[uuid.UUID] = mapped_column(
        GUID(), ForeignKey("live_fish_tracks.id", ondelete="CASCADE"), index=True)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    frame_number: Mapped[int] = mapped_column(Integer, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    x1: Mapped[float] = mapped_column(Float, nullable=False)
    y1: Mapped[float] = mapped_column(Float, nullable=False)
    x2: Mapped[float] = mapped_column(Float, nullable=False)
    y2: Mapped[float] = mapped_column(Float, nullable=False)
    species: Mapped[str | None] = mapped_column(String(256))
