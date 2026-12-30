"""Where videos and the images made from them are kept: this disk, or a private S3 bucket.

The database keeps one string per file. A plain path is a file on this server and an
``s3://bucket/key`` value is an object, so rows written before S3 was turned on keep
working after it. ``storage_for`` answers "where do new files go"; ``local_copy``
answers "give me this file to read", whichever kind it is.

Nothing here checks who is asking. Every caller must have loaded the video or track
through the account-scoped session (``app.db.scoping``) before asking for a link.
"""

from __future__ import annotations

import logging
import mimetypes
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.config import Settings

logger = logging.getLogger(__name__)

SCHEME = "s3://"
# The bucket's top-level folders. deploy/aws/ grants permissions by these names.
INCOMING = "incoming"  # browser uploads nobody has checked yet; expires after a day
VIDEOS = "videos"
CLIPS = "clips"
THUMBNAILS = "thumbnails"
ANNOTATED = "annotated"
JOBS = "jobs"


class StorageError(RuntimeError):
    """The message is safe to show to a user: it never holds a key, bucket or link."""

    def __init__(self, message: str = "The file could not be read from or written to storage."):
        super().__init__(message)


class ObjectMissing(StorageError):
    def __init__(self, message: str = "The file is not in storage."):
        super().__init__(message)


@dataclass(frozen=True)
class StoredObject:
    size_bytes: int
    etag: str
    content_type: str | None


@dataclass(frozen=True)
class DirectUpload:
    """What a browser needs to send one file straight to the bucket."""

    url: str
    fields: dict[str, str]
    expires_in: int


def is_remote(location: str | Path | None) -> bool:
    return str(location or "").startswith(SCHEME)


def content_type_for(name: str) -> str:
    # Spelled out because the Windows registry and slim images know different types.
    known = {".mp4": "video/mp4", ".mov": "video/quicktime", ".avi": "video/x-msvideo",
             ".mkv": "video/x-matroska", ".jpg": "image/jpeg", ".json": "application/json",
             ".csv": "text/csv", ".log": "text/plain"}
    return (known.get(Path(name).suffix.lower()) or mimetypes.guess_type(name)[0]
            or "application/octet-stream")


@lru_cache(maxsize=4)
def _client(region: str, endpoint: str):
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3", region_name=region, endpoint_url=endpoint,
        config=Config(
            signature_version="s3v4", connect_timeout=5, read_timeout=60,
            retries={"max_attempts": 4, "mode": "standard"},
            # The bucket is part of the hostname, so the page's security policy can
            # name this bucket alone. A test endpoint has no such hostname.
            s3={"addressing_style": "virtual" if endpoint.endswith(".amazonaws.com") else "path"},
        ),
    )


class S3Storage:
    def __init__(self, settings: Settings):
        self.bucket = settings.s3_bucket
        self.link_seconds = settings.s3_link_seconds
        self.upload_link_seconds = settings.s3_upload_link_seconds
        self.client = _client(settings.aws_region, settings.s3_endpoint)

    # --- Names ---

    def location(self, key: str) -> str:
        return f"{SCHEME}{self.bucket}/{key}"

    def key(self, location: str) -> str:
        """The key of a stored value, refusing any bucket but the configured one."""

        bucket, _, key = location.removeprefix(SCHEME).partition("/")
        if not is_remote(location) or bucket != self.bucket or not key:
            raise StorageError("The file's storage location is not valid for this server.")
        return key

    # --- Reading and writing ---

    def put_file(self, path: Path, key: str) -> str:
        with self._errors():
            self.client.upload_file(str(path), self.bucket, key,
                                    ExtraArgs={"ContentType": content_type_for(key)})
        return self.location(key)

    def put_bytes(self, key: str, body: bytes) -> None:
        with self._errors():
            self.client.put_object(Bucket=self.bucket, Key=key, Body=body,
                                   ContentType=content_type_for(key))

    def fetch(self, key: str, target: Path) -> None:
        with self._errors():
            self.client.download_file(self.bucket, key, str(target))

    def head(self, key: str) -> StoredObject | None:
        try:
            with self._errors():
                found = self.client.head_object(Bucket=self.bucket, Key=key)
        except ObjectMissing:
            return None
        return StoredObject(found["ContentLength"], found["ETag"], found.get("ContentType"))

    def copy(self, source: str, target: str, etag: str) -> str:
        """Copy inside the bucket, only if the source is still the object ``etag`` names."""

        with self._errors():
            self.client.copy_object(
                Bucket=self.bucket, Key=target, CopySourceIfMatch=etag,
                CopySource={"Bucket": self.bucket, "Key": source},
                ContentType=content_type_for(target), MetadataDirective="REPLACE",
            )
        return self.location(target)

    def delete(self, *keys: str) -> None:
        with self._errors():
            for start in range(0, len(keys), 1000):
                result = self.client.delete_objects(
                    Bucket=self.bucket,
                    Delete={"Objects": [{"Key": key} for key in keys[start:start + 1000]],
                            "Quiet": True})
                if result.get("Errors"):
                    logger.warning("S3 refused to delete %d objects: %s", len(result["Errors"]),
                                   result["Errors"][0].get("Code"))
                    raise StorageError()

    def list(self, prefix: str) -> dict[str, int]:
        """Every key under ``prefix`` with its size."""

        with self._errors():
            pages = self.client.get_paginator("list_objects_v2").paginate(
                Bucket=self.bucket, Prefix=prefix)
            return {entry["Key"]: entry["Size"]
                    for page in pages for entry in page.get("Contents", [])}

    # --- Short-lived links ---

    def link(self, key: str, *, filename: str | None = None, download: bool = False) -> str:
        params = {"Bucket": self.bucket, "Key": key}
        if filename:
            # Callers build this name from ids, never from what a user typed.
            kind = "attachment" if download else "inline"
            params["ResponseContentDisposition"] = f'{kind}; filename="{filename}"'
        return self.client.generate_presigned_url("get_object", Params=params,
                                                  ExpiresIn=self.link_seconds)

    def direct_upload(self, key: str, max_bytes: int) -> DirectUpload:
        """A signed form for exactly this key, type and size range.

        A form rather than a PUT link because only a form can make S3 itself refuse a
        file that is too large.
        """

        content_type = content_type_for(key)
        signed = self.client.generate_presigned_post(
            self.bucket, key, Fields={"Content-Type": content_type},
            Conditions=[{"Content-Type": content_type}, ["content-length-range", 1, max_bytes]],
            ExpiresIn=self.upload_link_seconds,
        )
        return DirectUpload(signed["url"], signed["fields"], self.upload_link_seconds)

    @contextmanager
    def _errors(self) -> Iterator[None]:
        """Log what AWS said, and raise something that can be shown to a user."""

        from boto3.exceptions import Boto3Error
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            yield
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in {"404", "NoSuchKey", "NotFound"}:
                raise ObjectMissing() from exc
            logger.error("S3 request failed: %s", code)
            raise StorageError() from exc
        except (Boto3Error, BotoCoreError) as exc:
            logger.error("S3 request failed: %s", type(exc).__name__)
            raise StorageError() from exc


def storage_for(settings: Settings) -> S3Storage | None:
    """The bucket new files go to, or ``None`` when they stay on this disk."""

    return S3Storage(settings) if settings.storage_backend == "s3" else None


@contextmanager
def local_copy(location: str | Path, settings: Settings) -> Iterator[Path]:
    """A file that can be opened: the original on disk, or a temporary download.

    The path may not exist when the original is a local file that has gone; callers
    already have their own message for that.
    """

    if not is_remote(location):
        yield Path(location)
        return
    storage = storage_for(settings)
    if storage is None:
        raise StorageError("This file is in S3, but this server is not set up to use S3.")
    key = storage.key(str(location))
    directory = Path(tempfile.mkdtemp(prefix="aithne-"))
    try:
        path = directory / Path(key).name
        storage.fetch(key, path)
        yield path
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def publish(path: Path, key: str, settings: Settings) -> str:
    """The value to store for a finished file, uploading it first when S3 is in use."""

    storage = storage_for(settings)
    return storage.put_file(path, key) if storage else str(path)
