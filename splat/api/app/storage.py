from abc import ABC, abstractmethod
from pathlib import Path
from typing import BinaryIO
import boto3
from botocore.client import Config

from app.config import Settings, get_settings


ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".dng", ".png"}


def sanitize_filename(filename: str) -> str:
    clean = Path(filename).name.strip()
    if not clean or clean in {".", ".."}:
        raise ValueError(f"Invalid filename: {filename!r}")
    return clean


class StorageBackend(ABC):
    @abstractmethod
    def create_presigned_put_url(self, key: str, expires_in: int = 3600) -> str: ...

    @abstractmethod
    def create_presigned_get_url(self, key: str, expires_in: int = 3600) -> str: ...

    @abstractmethod
    def put_fileobj(self, key: str, fileobj: BinaryIO) -> int: ...

    @abstractmethod
    def get_bytes(self, key: str) -> bytes: ...

    @abstractmethod
    def list_keys(self, prefix: str) -> list[str]: ...

    @abstractmethod
    def delete_prefix(self, prefix: str) -> int: ...


class S3Storage(StorageBackend):
    def __init__(self, settings: Settings) -> None:
        self.bucket = settings.s3_bucket
        cfg = Config(signature_version="s3v4", s3={"addressing_style": "path"})
        self.internal_client = boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint,
            aws_access_key_id=settings.s3_access_key,
            aws_secret_access_key=settings.s3_secret_key,
            region_name=settings.s3_region,
            config=cfg,
        )
        self.public_client = boto3.client(
            "s3",
            endpoint_url=settings.s3_public_endpoint,
            aws_access_key_id=settings.s3_access_key,
            aws_secret_access_key=settings.s3_secret_key,
            region_name=settings.s3_region,
            config=cfg,
        )
        self._bucket_ensured = False

    def _ensure_bucket(self) -> None:
        if self._bucket_ensured:
            return
        try:
            self.internal_client.head_bucket(Bucket=self.bucket)
        except Exception:
            try:
                self.internal_client.create_bucket(Bucket=self.bucket)
            except Exception:
                pass
        self._bucket_ensured = True

    def create_presigned_put_url(self, key: str, expires_in: int = 3600) -> str:
        self._ensure_bucket()
        return self.public_client.generate_presigned_url(
            "put_object",
            Params={"Bucket": self.bucket, "Key": key},
            ExpiresIn=expires_in,
        )

    def create_presigned_get_url(self, key: str, expires_in: int = 3600) -> str:
        return self.public_client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket, "Key": key},
            ExpiresIn=expires_in,
        )

    def put_fileobj(self, key: str, fileobj: BinaryIO) -> int:
        self._ensure_bucket()
        data = fileobj.read()
        self.internal_client.put_object(Bucket=self.bucket, Key=key, Body=data)
        return len(data)

    def get_bytes(self, key: str) -> bytes:
        resp = self.internal_client.get_object(Bucket=self.bucket, Key=key)
        return resp["Body"].read()

    def list_keys(self, prefix: str) -> list[str]:
        paginator = self.internal_client.get_paginator("list_objects_v2")
        keys: list[str] = []
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                keys.append(obj["Key"])
        return keys

    def delete_prefix(self, prefix: str) -> int:
        keys = self.list_keys(prefix)
        if not keys:
            return 0
        for i in range(0, len(keys), 1000):
            batch = [{"Key": k} for k in keys[i : i + 1000]]
            self.internal_client.delete_objects(
                Bucket=self.bucket, Delete={"Objects": batch}
            )
        return len(keys)


class LocalFileStorage(StorageBackend):
    """Filesystem storage backend used for local testing without MinIO."""

    def __init__(self, root_dir: str) -> None:
        self.root = Path(root_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        target = (self.root / key).resolve()
        if not str(target).startswith(str(self.root)):
            raise ValueError(f"Path traversal blocked: {key}")
        return target

    def create_presigned_put_url(self, key: str, expires_in: int = 3600) -> str:
        return f"local://put/{key}"

    def create_presigned_get_url(self, key: str, expires_in: int = 3600) -> str:
        return f"local://get/{key}"

    def put_fileobj(self, key: str, fileobj: BinaryIO) -> int:
        target = self._path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = fileobj.read()
        target.write_bytes(data)
        return len(data)

    def get_bytes(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def list_keys(self, prefix: str) -> list[str]:
        base = self._path(prefix)
        if not base.exists():
            return []
        if base.is_file():
            return [prefix]
        return [
            p.relative_to(self.root).as_posix()
            for p in base.rglob("*")
            if p.is_file()
        ]

    def delete_prefix(self, prefix: str) -> int:
        keys = self.list_keys(prefix)
        for key in keys:
            p = self._path(key)
            if p.exists():
                p.unlink()
        return len(keys)


_storage_instance: StorageBackend | None = None


def get_storage() -> StorageBackend:
    global _storage_instance
    if _storage_instance is None:
        settings = get_settings()
        if settings.storage_backend == "local":
            _storage_instance = LocalFileStorage(settings.local_storage_dir)
        else:
            _storage_instance = S3Storage(settings)
    return _storage_instance
