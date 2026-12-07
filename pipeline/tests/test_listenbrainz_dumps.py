import hashlib
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from kwamz_pipeline.listenbrainz.dumps import MIRROR, download, latest_dump_url
from kwamz_pipeline.net import USER_AGENT, RateLimiter, make_client

FULL_INDEX = """<html><body><pre><a href="../">../</a>
<a href="listenbrainz-dump-2789-20261115-000003-full/">listenbrainz-dump-2789-2026...&gt;</a>
<a href="listenbrainz-dump-2759-20261101-000003-full/">listenbrainz-dump-2759-2026...&gt;</a>
</pre></body></html>"""
DUMP_DIR = """<a href="listenbrainz-listens-dump-2789-20261115-000003-full.tar.zst">x</a>
<a href="listenbrainz-listens-dump-2789-20261115-000003-full.tar.zst.sha256">x</a>
<a href="listenbrainz-spark-dump-2789-20261115-000003-full.tar">x</a>"""


def test_latest_dump_url_picks_newest_listens_archive() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["User-Agent"] == USER_AGENT
        if request.url.path.endswith("/fullexport/"):
            return httpx.Response(200, text=FULL_INDEX)
        return httpx.Response(200, text=DUMP_DIR)

    client = make_client(transport=httpx.MockTransport(handler))
    assert latest_dump_url(client, "full") == (
        f"{MIRROR}/fullexport/listenbrainz-dump-2789-20261115-000003-full/"
        "listenbrainz-listens-dump-2789-20261115-000003-full.tar.zst"
    )


def test_user_agent_is_generic() -> None:
    assert "@" not in USER_AGENT
    assert USER_AGENT.startswith("music-radio-research/")
    assert "kwamz" not in USER_AGENT


URL = "https://example.org/dumps/listens.tar.zst"
PAYLOAD = bytes(range(256)) * 1000  # 256,000 bytes
SHA = hashlib.sha256(PAYLOAD).hexdigest()
SEGMENT = 10_000  # 26 pieces in the tests


class Mirror:
    """A fake dump server: answers single ranges like the MetaBrainz mirror, records every
    request, can fail chosen ranges, and measures how many requests overlap."""

    def __init__(
        self, payload: bytes = PAYLOAD, sha: str | None = SHA, *, ranges: bool = True
    ) -> None:
        self.payload, self.sha, self.ranges = payload, sha, ranges
        self.seen: list[httpx.Request] = []
        self.fail_once: set[int] = set()
        self.active = 0
        self.max_active = 0
        self._lock = threading.Lock()

    def handler(self, request: httpx.Request) -> httpx.Response:
        with self._lock:
            self.seen.append(request)
        if request.url.path.endswith(".sha256"):
            if self.sha is None:
                return httpx.Response(404)
            return httpx.Response(200, text=f"{self.sha}  listens.tar.zst\n")
        range_header = request.headers.get("Range")
        if not (self.ranges and range_header):
            return httpx.Response(200, content=self.payload)
        first, _, last = range_header.removeprefix("bytes=").partition("-")
        start = int(first)
        end = int(last) + 1 if last else len(self.payload)
        with self._lock:
            if start in self.fail_once:
                self.fail_once.discard(start)
                return httpx.Response(503)
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(0.005)  # long enough for parallel requests to overlap
        with self._lock:
            self.active -= 1
        return httpx.Response(
            206,
            content=self.payload[start:end],
            headers={"Content-Range": f"bytes {start}-{end - 1}/{len(self.payload)}"},
        )

    def client(self) -> httpx.Client:
        return make_client(transport=httpx.MockTransport(self.handler))

    def data_ranges(self) -> list[str]:
        return [
            r.headers["Range"]
            for r in self.seen
            if "Range" in r.headers and r.headers["Range"] != "bytes=0-0"
        ]


def fetch(mirror: Mirror, dest: Path, **kwargs: Any) -> Path:
    kwargs.setdefault("segment_bytes", SEGMENT)
    return download(mirror.client(), URL, dest, **kwargs)


def test_download_fetches_pieces_in_parallel_and_verifies_checksum(tmp_path: Path) -> None:
    mirror = Mirror()
    seen_progress: list[tuple[int, int]] = []

    path = fetch(
        mirror, tmp_path, connections=8, progress=lambda h, t: seen_progress.append((h, t))
    )

    assert path == tmp_path / "listens.tar.zst"
    assert path.read_bytes() == PAYLOAD
    assert sorted(tmp_path.iterdir()) == [path]  # no .part / .part.done left behind
    assert len(mirror.data_ranges()) == 26
    assert mirror.data_ranges()[0].startswith("bytes=") and "-" in mirror.data_ranges()[0]
    assert mirror.max_active > 1
    assert seen_progress[-1] == (len(PAYLOAD), len(PAYLOAD))


def test_download_resumes_only_the_missing_pieces(tmp_path: Path) -> None:
    # An earlier run finished pieces 0, 1 and 5 before stopping.
    part = tmp_path / "listens.tar.zst.part"
    part.write_bytes(bytes(len(PAYLOAD)))
    with part.open("r+b") as f:
        for i in (0, 1, 5):
            f.seek(i * SEGMENT)
            f.write(PAYLOAD[i * SEGMENT : (i + 1) * SEGMENT])
    (tmp_path / "listens.tar.zst.part.done").write_text("0\n1\n5\n")
    mirror = Mirror()

    path = fetch(mirror, tmp_path)

    assert path.read_bytes() == PAYLOAD
    fetched = mirror.data_ranges()
    assert len(fetched) == 23
    for i in (0, 1, 5):
        assert f"bytes={i * SEGMENT}-{(i + 1) * SEGMENT - 1}" not in fetched


def test_download_reuses_a_part_file_from_the_single_stream_downloader(tmp_path: Path) -> None:
    (tmp_path / "listens.tar.zst.part").write_bytes(PAYLOAD[:25_000])  # pieces 0 and 1 whole
    mirror = Mirror()

    path = fetch(mirror, tmp_path)

    assert path.read_bytes() == PAYLOAD
    assert len(mirror.data_ranges()) == 24


def test_a_failed_piece_is_retried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    mirror = Mirror()
    mirror.fail_once = {3 * SEGMENT}

    path = fetch(mirror, tmp_path)

    assert path.read_bytes() == PAYLOAD
    assert mirror.data_ranges().count(f"bytes={3 * SEGMENT}-{4 * SEGMENT - 1}") == 2


def test_download_rejects_a_corrupt_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="sha256"):
        fetch(Mirror(sha="0" * 64), tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_download_without_published_checksum(tmp_path: Path) -> None:
    assert fetch(Mirror(sha=None), tmp_path).read_bytes() == PAYLOAD


def test_server_without_range_support_gets_one_stream(tmp_path: Path) -> None:
    mirror = Mirror(ranges=False)

    path = fetch(mirror, tmp_path)

    assert path.read_bytes() == PAYLOAD
    assert mirror.data_ranges() == []


def test_a_finished_download_is_not_fetched_again(tmp_path: Path) -> None:
    (tmp_path / "listens.tar.zst").write_bytes(PAYLOAD)
    mirror = Mirror()

    fetch(mirror, tmp_path)

    assert [r for r in mirror.seen if not r.url.path.endswith(".sha256")] == []


def test_rate_limiter_spaces_calls() -> None:
    now = [100.0]
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    limiter = RateLimiter(1.0, clock=lambda: now[0], sleep=sleep)
    limiter.wait()
    now[0] += 0.25
    limiter.wait()
    now[0] += 5
    limiter.wait()
    assert sleeps == [0.75]
