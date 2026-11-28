import hashlib
from pathlib import Path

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
    assert USER_AGENT.startswith("kwamz-radio-pipeline/")


URL = "https://example.org/dumps/listens.tar.zst"
PAYLOAD = bytes(range(256)) * 1000


def serve(payload: bytes, sha: str | None, seen: list[httpx.Request]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.endswith(".sha256"):
            if sha is None:
                return httpx.Response(404)
            return httpx.Response(200, text=f"{sha}  listens.tar.zst\n")
        if range_header := request.headers.get("Range"):
            start = int(range_header.removeprefix("bytes=").rstrip("-"))
            return httpx.Response(206, content=payload[start:])
        return httpx.Response(200, content=payload)

    return httpx.MockTransport(handler)


def test_download_verifies_checksum(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []
    sha = hashlib.sha256(PAYLOAD).hexdigest()
    path = download(make_client(transport=serve(PAYLOAD, sha, seen)), URL, tmp_path)
    assert path == tmp_path / "listens.tar.zst"
    assert path.read_bytes() == PAYLOAD
    assert not (tmp_path / "listens.tar.zst.part").exists()


def test_download_resumes_a_partial_file(tmp_path: Path) -> None:
    (tmp_path / "listens.tar.zst.part").write_bytes(PAYLOAD[:1000])
    seen: list[httpx.Request] = []
    sha = hashlib.sha256(PAYLOAD).hexdigest()
    path = download(make_client(transport=serve(PAYLOAD, sha, seen)), URL, tmp_path)
    assert path.read_bytes() == PAYLOAD
    assert seen[-1].headers["Range"] == "bytes=1000-"


def test_download_rejects_a_corrupt_file(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []
    with pytest.raises(ValueError, match="sha256"):
        download(make_client(transport=serve(PAYLOAD, "0" * 64, seen)), URL, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_download_without_published_checksum(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []
    path = download(make_client(transport=serve(PAYLOAD, None, seen)), URL, tmp_path)
    assert path.read_bytes() == PAYLOAD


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
