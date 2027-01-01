from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.job import JobRead


class VideoRead(BaseModel):
    id: uuid.UUID
    original_filename: str
    storage_path: str
    camera_id: str | None
    created_at: datetime
    processing_status: str
    fps: float | None
    width: int | None
    height: int | None
    duration_seconds: float | None
    codec: str | None
    size_bytes: int | None
    content_sha256: str | None
    viame_version: str | None
    model_name: str
    model_version: str | None
    pipeline_name: str
    confidence_threshold: float
    annotated_at: datetime | None
    annotation_state: str | None
    annotation_error: str | None
    is_live_recording: bool
    source_session_id: uuid.UUID | None
    latest_job: JobRead | None

    model_config = ConfigDict(from_attributes=True)

    @field_validator("storage_path", mode="before")
    @classmethod
    def hide_storage_directory(cls, value: str) -> str:
        """Retain API compatibility without disclosing the server directory."""

        return Path(value).name


class VideoListRead(VideoRead):
    """A library row: the video, plus what its tracks say about outstanding review."""

    track_count: int
    accepted_track_count: int
    detection_count: int
    unreviewed_count: int
    flagged_count: int
    disputed_count: int
    review_status: str
    has_annotation: bool
    clip_count: int
    species: list[str]


class VideoFacets(BaseModel):
    """Filter menu contents and their counts, without loading the library."""

    cameras: list[str]
    species: list[str]
    status: dict[str, int]
    review_status: dict[str, int]
    total: int


class VideoSummary(BaseModel):
    video_id: uuid.UUID
    status: str
    fish_tracks: int
    total_detections: int
    mean_track_confidence: float | None
    first_fish_timestamp_seconds: float | None
    last_fish_timestamp_seconds: float | None
    pipeline_name: str
    confidence_threshold: float
    model_name: str
    model_version: str | None
    viame_version: str | None


class VideoAnnotationRead(BaseModel):
    video_id: uuid.UUID
    annotated_at: datetime
    filename: str
    media_type: str
    size_bytes: int
    fps: float
    width: int
    height: int
    frame_count: int
    url: str


class VideoAnnotationStarted(BaseModel):
    """The annotated video is being drawn in the background; the video says when it is done."""

    video_id: uuid.UUID
    annotation_state: str


class UploadOptions(BaseModel):
    """``direct`` means the browser sends the file to S3 instead of to POST /videos."""

    direct: bool
    max_bytes: int
    max_duration_seconds: float | None
    extensions: list[str]


class UploadStart(BaseModel):
    filename: str = Field(min_length=1, max_length=512)
    size_bytes: int = Field(ge=0)


class UploadTicket(BaseModel):
    upload_id: uuid.UUID
    url: str
    fields: dict[str, str]
    expires_in: int


class UploadComplete(BaseModel):
    filename: str = Field(min_length=1, max_length=512)
    camera_id: str | None = Field(default=None, max_length=128)
