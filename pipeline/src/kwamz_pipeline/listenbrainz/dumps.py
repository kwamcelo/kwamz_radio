"""Find and download ListenBrainz listens dumps (CC0) from the MetaBrainz mirror."""

import hashlib
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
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


def download(
    client: httpx.Client,
    url: str,
    dest_dir: Path,
    *,
    connections: int = 4,
    segment_bytes: int = 64 << 20,
    retries: int = 5,
    progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Download `url` into `dest_dir` and verify its sha256; returns the finished file.

    The MetaBrainz mirror is slow per connection (a few MB/s at best) and refuses more than
    about 6 at once from one address (503, retried), so the file is fetched as
    `segment_bytes` pieces over `connections` parallel range requests, each written at its
    own offset of one `.part` file. Finished pieces are listed in `.part.done`, so an
    interrupted download resumes where it stopped. Servers without range support get a
    single stream. Raises ValueError on a checksum mismatch (and removes the corrupt file).
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / url.rsplit("/", 1)[-1]
    if dest.exists():
        return dest
    part = dest.with_name(dest.name + ".part")
    done_file = dest.with_name(dest.name + ".part.done")
    expected = _expected_sha256(client, url)

    size = _ranged_size(client, url)
    if size is None:
        done_file.unlink(missing_ok=True)
        _download_stream(client, url, part)
    else:
        _download_segments(
            client, url, part, done_file, size, connections, segment_bytes, retries, progress
        )

    if expected is not None and _sha256(part) != expected:
        part.unlink()
        done_file.unlink(missing_ok=True)
        raise ValueError(f"sha256 mismatch for {url}")
    part.rename(dest)
    done_file.unlink(missing_ok=True)
    return dest


def _ranged_size(client: httpx.Client, url: str) -> int | None:
    """The file's size if the server answers range requests, else None."""
    with client.stream("GET", url, headers={"Range": "bytes=0-0"}) as response:
        if response.status_code != 206:
            return None
        total = response.headers.get("Content-Range", "").rpartition("/")[2]
        return int(total) if total.isdigit() else None


def _download_segments(
    client: httpx.Client,
    url: str,
    part: Path,
    done_file: Path,
    size: int,
    connections: int,
    segment_bytes: int,
    retries: int,
    progress: Callable[[int, int], None] | None,
) -> None:
    segments = [
        (i, start, min(start + segment_bytes, size))
        for i, start in enumerate(range(0, size, segment_bytes))
    ]
    done = _finished_segments(part, done_file, segments)
    if not part.exists():
        part.touch()
    with part.open("r+b") as out:
        out.truncate(size)
    lock = threading.Lock()
    fetched = [sum(end - start for i, start, end in segments if i in done)]
    if progress:
        progress(fetched[0], size)

    def fetch(segment: tuple[int, int, int]) -> None:
        index, start, end = segment
        attempt = 0
        while True:
            try:
                data = _get_range(client, url, start, end)
                break
            except (httpx.HTTPError, ValueError):
                if attempt == retries:
                    raise
                time.sleep(min(2**attempt, 30))
                attempt += 1
        with lock:
            with part.open("r+b") as out:
                out.seek(start)
                out.write(data)
            with done_file.open("a") as log:
                log.write(f"{index}\n")
            fetched[0] += end - start
            if progress:
                progress(fetched[0], size)

    todo = [s for s in segments if s[0] not in done]
    with ThreadPoolExecutor(max_workers=connections) as pool:
        for future in [pool.submit(fetch, s) for s in todo]:
            future.result()  # re-raises the first failure; finished pieces stay recorded


def _get_range(client: httpx.Client, url: str, start: int, end: int) -> bytes:
    response = client.get(url, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=120)
    response.raise_for_status()
    if response.status_code != 206 or len(response.content) != end - start:
        raise ValueError(f"bad range response for bytes {start}-{end - 1}")
    return response.content


def _finished_segments(
    part: Path, done_file: Path, segments: list[tuple[int, int, int]]
) -> set[int]:
    if done_file.exists():
        return {int(line) for line in done_file.read_text().split()}
    if not part.exists():
        return set()
    # A `.part` from the old single-stream download: its first bytes are complete.
    have = part.stat().st_size
    done = {i for i, _, end in segments if end <= have}
    done_file.write_text("".join(f"{i}\n" for i in sorted(done)))
    return done


def _download_stream(client: httpx.Client, url: str, part: Path) -> None:
    offset = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with client.stream("GET", url, headers=headers, timeout=None) as response:
        if response.status_code == 416:  # already complete
            return
        response.raise_for_status()
        if offset and response.status_code != 206:  # server ignored Range: restart
            offset = 0
        with part.open("ab" if offset else "wb") as out:
            for chunk in response.iter_bytes(_CHUNK):
                out.write(chunk)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()
