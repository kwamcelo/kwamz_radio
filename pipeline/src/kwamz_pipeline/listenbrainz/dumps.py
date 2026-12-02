"""Find and download ListenBrainz listens dumps (CC0) from the MetaBrainz mirror."""

import hashlib
import re
import subprocess
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import httpx

from kwamz_pipeline.net import USER_AGENT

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


class SlowConnection(Exception):
    """A range request ran far below the expected speed; retry it on a new connection."""


# The mirror hands out connections of wildly different speed: measured 2026-11-30, four
# parallel requests got 2.9, 2.3, 0.03 and 0.03 MB/s, and Python's HTTP/1.1 client
# ~0.03 MB/s throughout. So pieces are fetched with curl (HTTP/2, a new connection per
# segment), and a segment below MIN_BYTES_PER_S for _SLOW_S seconds is dropped and
# fetched again on a fresh connection, until it lands on a fast one.
MIN_BYTES_PER_S = 500_000
_SLOW_S = 5
_SLOW_RETRIES = 40
_CURL_SLOW = 28  # curl's exit code for "operation too slow / timed out"
_BUSY_WAIT_S = 5

type Fetch = Callable[[str, int, int, Path], None]


def curl_fetch(url: str, start: int, end: int, dest: Path) -> None:
    """Fetch bytes [start, end) of `url` into `dest` with curl; SlowConnection if too slow."""
    result = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [
            "curl",
            "--silent",
            "--show-error",
            "--fail",
            "--http2",
            "--user-agent",
            USER_AGENT,
            "--range",
            f"{start}-{end - 1}",
            "--speed-limit",
            str(MIN_BYTES_PER_S),
            "--speed-time",
            str(_SLOW_S),
            "--connect-timeout",
            "20",
            "--output",
            str(dest),
            url,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == _CURL_SLOW:
        raise SlowConnection(result.stderr.strip())
    if result.returncode in (22, 56) and "404" in result.stderr:
        raise FileNotFoundError(f"{url} is gone (404)")
    if result.returncode in (22, 56) and "503" in result.stderr:
        time.sleep(_BUSY_WAIT_S)  # too many connections from here: back off, then retry
        raise SlowConnection("mirror busy (503)")
    if result.returncode != 0:
        raise OSError(f"curl failed ({result.returncode}): {result.stderr.strip()}")
    if dest.stat().st_size != end - start:
        raise ValueError(f"short range response for bytes {start}-{end - 1}")


def httpx_fetch(client: httpx.Client) -> Fetch:
    """The same over httpx (no slow-connection handling): tests and machines without curl."""

    def fetch(url: str, start: int, end: int, dest: Path) -> None:
        try:
            dest.write_bytes(_get_range(client, url, start, end))
        except httpx.HTTPStatusError as error:
            if error.response.status_code == 404:
                raise FileNotFoundError(f"{url} is gone (404)") from error
            raise

    return fetch


def download_range(
    fetch: Fetch,
    url: str,
    start: int,
    end: int,
    dest: Path,
    *,
    connections: int = 4,
    segment_bytes: int = 8 << 20,
    retries: int = 5,
) -> Path:
    """Download bytes [start, end) of `url` into `dest`, over parallel range requests.

    Used for one member of an uncompressed tar (a piece of the spark dump), so not
    resumable on its own: a piece is a few hundred MB and is simply fetched again. A
    segment that `fetch` finds too slow is fetched again (up to 40 times, apart from the
    `retries` for errors). FileNotFoundError if the file is gone from the server.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = end - start
    segments = [(s, min(s + segment_bytes, end)) for s in range(start, end, segment_bytes)]
    with dest.open("wb") as out:
        out.truncate(size)
    lock = threading.Lock()

    def one(segment: tuple[int, int]) -> None:
        seg_start, seg_end = segment
        part = dest.with_name(f"{dest.name}.{seg_start}")
        attempt = slow = 0
        try:
            while True:
                try:
                    fetch(url, seg_start, seg_end, part)
                    break
                except SlowConnection:
                    slow += 1
                    if slow > _SLOW_RETRIES:
                        raise
                except FileNotFoundError:
                    raise  # a missing file won't come back
                except (httpx.HTTPError, OSError, ValueError):
                    if attempt == retries:
                        raise
                    time.sleep(min(2**attempt, 30))
                    attempt += 1
            data = part.read_bytes()
            with lock, dest.open("r+b") as out:
                out.seek(seg_start - start)
                out.write(data)
        finally:
            part.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=max(1, connections)) as pool:
        for future in [pool.submit(one, s) for s in segments]:
            future.result()
    return dest
