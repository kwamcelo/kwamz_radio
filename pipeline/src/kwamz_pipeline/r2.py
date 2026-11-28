"""Uploads to Cloudflare R2 (S3-compatible)."""

import os
from pathlib import Path
from typing import Any, Protocol


class Uploader(Protocol):
    def upload(self, path: Path, key: str) -> None: ...


class R2Uploader:
    def __init__(self, client: Any, bucket: str) -> None:
        self._client = client
        self._bucket = bucket

    @classmethod
    def from_env(cls) -> "R2Uploader":
        import boto3

        missing = [
            name
            for name in ("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET", "R2_ENDPOINT")
            if not os.environ.get(name)
        ]
        if missing:
            raise RuntimeError(f"missing R2 settings: {', '.join(missing)}")
        client = boto3.client(  # pyright: ignore[reportUnknownMemberType]
            "s3",
            endpoint_url=os.environ["R2_ENDPOINT"],
            aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
            aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
            region_name="auto",
        )
        return cls(client, os.environ["R2_BUCKET"])

    def upload(self, path: Path, key: str) -> None:
        self._client.upload_file(str(path), self._bucket, key)


def upload_tree(uploader: Uploader, root: Path, prefix: str) -> list[str]:
    """Upload every file under `root` to `prefix/<relative path>`. Returns the keys."""
    keys: list[str] = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        key = f"{prefix.rstrip('/')}/{path.relative_to(root).as_posix()}"
        uploader.upload(path, key)
        keys.append(key)
    return keys
