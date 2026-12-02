"""Uploads to Cloudflare R2 (S3-compatible)."""

import os
import shutil
from pathlib import Path
from typing import Any, Protocol


class Uploader(Protocol):
    def upload(self, path: Path, key: str) -> None: ...


class ObjectStore(Uploader, Protocol):
    """An Uploader that can also read, list and delete (export imports need all four)."""

    def download(self, key: str, path: Path) -> None: ...

    def list_keys(self, prefix: str) -> list[str]: ...

    def delete(self, keys: list[str]) -> None: ...


class R2Uploader:
    def __init__(self, client: Any, bucket: str) -> None:
        self._client = client
        self._bucket = bucket

    @classmethod
    def from_env(cls) -> "R2Uploader":
        missing = [
            name
            for name in ("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET", "R2_ENDPOINT")
            if not os.environ.get(name)
        ]
        if missing:
            raise RuntimeError(f"missing R2 settings: {', '.join(missing)}")
        return cls.connect(
            endpoint=os.environ["R2_ENDPOINT"],
            access_key_id=os.environ["R2_ACCESS_KEY_ID"],
            secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
            bucket=os.environ["R2_BUCKET"],
        )

    @classmethod
    def connect(
        cls, *, endpoint: str, access_key_id: str, secret_access_key: str, bucket: str
    ) -> "R2Uploader":
        import boto3

        client = boto3.client(  # pyright: ignore[reportUnknownMemberType]
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id=access_key_id,
            aws_secret_access_key=secret_access_key,
            region_name="auto",
        )
        return cls(client, bucket)

    def upload(self, path: Path, key: str) -> None:
        self._client.upload_file(str(path), self._bucket, key)

    def download(self, key: str, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._client.download_file(self._bucket, key, str(path))

    def list_keys(self, prefix: str) -> list[str]:
        keys: list[str] = []
        paginator = self._client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self._bucket, Prefix=prefix):
            keys.extend(obj["Key"] for obj in page.get("Contents", []))
        return sorted(keys)

    def delete(self, keys: list[str]) -> None:
        for start in range(0, len(keys), 1000):  # the S3 API's per-request limit
            batch = [{"Key": key} for key in keys[start : start + 1000]]
            self._client.delete_objects(Bucket=self._bucket, Delete={"Objects": batch})

    def ensure_expiry(self, rule_id: str, prefix: str, days: int) -> bool:
        """Make objects under `prefix` expire `days` after upload (a bucket lifecycle rule).

        Idempotent: the rule `rule_id` is added or replaced; every other rule in the
        bucket is kept as it is. Returns whether the bucket's rules changed.
        """
        from botocore.exceptions import ClientError

        try:
            current = self._client.get_bucket_lifecycle_configuration(Bucket=self._bucket)
            rules: list[dict[str, Any]] = current.get("Rules", [])
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") != "NoSuchLifecycleConfiguration":
                raise
            rules = []
        rule = {
            "ID": rule_id,
            "Status": "Enabled",
            "Filter": {"Prefix": prefix},
            "Expiration": {"Days": days},
        }
        others = [r for r in rules if r.get("ID") != rule_id]
        if rule in rules:
            return False
        self._client.put_bucket_lifecycle_configuration(
            Bucket=self._bucket, LifecycleConfiguration={"Rules": [*others, rule]}
        )
        return True


class DirStore:
    """An ObjectStore in a local folder: for tests and for imports without R2."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if not path.is_relative_to(self.root.resolve()):
            raise ValueError(f"key escapes the store: {key}")
        return path

    def upload(self, path: Path, key: str) -> None:
        dest = self._path(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)

    def download(self, key: str, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self._path(key), path)

    def list_keys(self, prefix: str) -> list[str]:
        if not self.root.exists():
            return []
        keys = (p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file())
        return sorted(k for k in keys if k.startswith(prefix))

    def delete(self, keys: list[str]) -> None:
        for key in keys:
            self._path(key).unlink(missing_ok=True)


def upload_tree(uploader: Uploader, root: Path, prefix: str) -> list[str]:
    """Upload every file under `root` to `prefix/<relative path>`. Returns the keys."""
    keys: list[str] = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        key = f"{prefix.rstrip('/')}/{path.relative_to(root).as_posix()}"
        uploader.upload(path, key)
        keys.append(key)
    return keys
