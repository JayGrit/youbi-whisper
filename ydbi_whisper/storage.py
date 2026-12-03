from __future__ import annotations

import shutil
from dataclasses import dataclass
from contextvars import ContextVar
from pathlib import Path
from urllib.parse import urlparse

from minio import Minio
from minio.error import S3Error

from .config import (
    MINIO_ACCESS_KEY,
    MINIO_BUCKET,
    MINIO_ENDPOINT,
    MINIO_SECRET_KEY,
    MINIO_SECURE,
    MINIO_FULL_BASE_URL,
)


_write_bucket = ContextVar("write_bucket", default=MINIO_BUCKET)

@dataclass(frozen=True)
class ObjectRef:
    bucket: str
    object_name: str


def _endpoint_parts() -> tuple[str, bool]:
    parsed = urlparse(MINIO_ENDPOINT)
    if parsed.scheme:
        return parsed.netloc, parsed.scheme == "https"
    return MINIO_ENDPOINT, MINIO_SECURE


def _minio_client() -> Minio:
    endpoint, secure = _endpoint_parts()
    return Minio(endpoint, access_key=MINIO_ACCESS_KEY, secret_key=MINIO_SECRET_KEY, secure=secure)


def parse_object_ref(ref: str) -> ObjectRef | None:
    value = str(ref or "").strip()
    if not value:
        return None

    parsed = urlparse(value)
    endpoint = urlparse(MINIO_ENDPOINT)
    if parsed.scheme == endpoint.scheme and parsed.netloc == endpoint.netloc:
        bucket, separator, object_name = parsed.path.lstrip("/").partition("/")
        if separator and bucket in {MINIO_BUCKET, "newyouth", "youbi-assets", "podcast"} and object_name:
            return ObjectRef(bucket, object_name)

    return None


def download(ref: str | Path, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = str(ref)
    local = Path(source.removeprefix("local:"))
    if local.exists() and local.stat().st_size > 0:
        if local.resolve() != destination.resolve():
            shutil.copy2(local, destination)
        return destination

    object_info = parse_object_ref(source)
    if not object_info:
        raise FileNotFoundError(f"input does not exist locally or in minio: {source}")

    try:
        client = _minio_client()
        client.fget_object(object_info.bucket, object_info.object_name, str(destination))
        return destination
    except S3Error as exc:
        raise FileNotFoundError(
            f"input does not exist locally or in minio: {source}; tried "
            f"{MINIO_ENDPOINT.rstrip('/')}/{object_info.bucket}/{object_info.object_name}: {exc.code}"
        ) from exc


def upload(source: Path, object_name: str, content_type: str = "application/octet-stream") -> str:
    bucket = _write_bucket.get()
    if not source.exists() or source.stat().st_size == 0:
        raise FileNotFoundError(f"output does not exist or is empty: {source}")
    client = _minio_client()
    if not client.bucket_exists(bucket):
        client.make_bucket(bucket)
    client.fput_object(bucket, object_name, str(source), content_type=content_type)
    return f"{MINIO_FULL_BASE_URL.rstrip('/')}/{bucket}/{object_name.lstrip('/')}"
