"""Find and download ListenBrainz listens dumps (CC0) from the MetaBrainz mirror."""

import hashlib
import re
from pathlib import Path
from typing import Literal

import httpx

MIRROR = "https://data.metabrainz.org/pub/musicbrainz/listenbrainz"
DUMP_DIRS = {"full": "fullexport", "incremental": "incremental"}
_CHUNK = 1 << 20

type DumpKind = Literal["full", "incremental"]


def latest_dump_url(client: httpx.Client, kind: DumpKind, mirror: str = MIRROR) -> str:
    """URL of the listens archive in the newest dump directory of `kind`."""
    index_url = f"{mirror}/{DUMP_DIRS[kind]}/"
    index = client.get(index_url)
    index.raise_for_status()
    dirs = re.findall(rf'href="(listenbrainz-dump-(\d+)-\d{{8}}-\d{{6}}-{kind})/"', index.text)
    if not dirs:
        raise LookupError(f"no {kind} dumps listed at {index_url}")
    newest = max(dirs, key=lambda d: int(d[1]))[0]

    dir_url = f"{index_url}{newest}/"
    listing = client.get(dir_url)
    listing.raise_for_status()
    files = re.findall(r'href="(listenbrainz-listens-dump-[^"/]+\.tar\.zst)"', listing.text)
    if not files:
        raise LookupError(f"no listens archive in {dir_url}")
    return dir_url + files[0]


def _expected_sha256(client: httpx.Client, url: str) -> str | None:
    response = client.get(url + ".sha256")
    if response.status_code == 404:
        return None
    response.raise_for_status()
    match = re.search(r"\b[0-9a-f]{64}\b", response.text.lower())
    return match.group(0) if match else None


def download(client: httpx.Client, url: str, dest_dir: Path) -> Path:
    """Stream `url` into `dest_dir`, resuming a partial `.part` file, and verify its sha256.

    Returns the path of the finished file. Raises ValueError on a checksum mismatch
    (and removes the corrupt file).
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / url.rsplit("/", 1)[-1]
    if dest.exists():
        return dest
    part = dest.with_name(dest.name + ".part")
    expected = _expected_sha256(client, url)

    digest = hashlib.sha256()
    offset = 0
    if part.exists():
        with part.open("rb") as existing:
            while chunk := existing.read(_CHUNK):
                digest.update(chunk)
                offset += len(chunk)

    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with client.stream("GET", url, headers=headers, timeout=None) as response:
        if response.status_code == 416:  # already complete
            pass
        else:
            response.raise_for_status()
            if offset and response.status_code != 206:  # server ignored Range: restart
                digest, offset = hashlib.sha256(), 0
            with part.open("ab" if offset else "wb") as out:
                for chunk in response.iter_bytes(_CHUNK):
                    out.write(chunk)
                    digest.update(chunk)

    if expected is not None and digest.hexdigest() != expected:
        part.unlink()
        raise ValueError(f"sha256 mismatch for {url}")
    part.rename(dest)
    return dest
