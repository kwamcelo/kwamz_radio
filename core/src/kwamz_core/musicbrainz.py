"""ListenBrainz and MusicBrainz web-service clients used by the song resolver.

Both services ask automated clients for a descriptive User-Agent. Ours is generic on
purpose: it names the project, never a person or an email address.
"""

import threading
import time
from collections.abc import Callable
from typing import Any
from uuid import UUID

import httpx
from pydantic import BaseModel

USER_AGENT = "kwamz-radio/0.1 ( https://github.com/kwamcelo/kwamz_radio )"
LISTENBRAINZ_BASE = "https://api.listenbrainz.org"
MUSICBRAINZ_BASE = "https://musicbrainz.org"
# https://musicbrainz.org/doc/MusicBrainz_API/Rate_Limiting: one request per second.
MUSICBRAINZ_MIN_INTERVAL_S = 1.0
MAX_ATTEMPTS = 4
MAX_REDIRECTS = 3
RETRY_STATUSES = {429, 502, 503, 504}

Sleep = Callable[[float], None]
Clock = Callable[[], float]


class MetadataUnavailable(Exception):
    """ListenBrainz or MusicBrainz did not answer usefully (after retries)."""


class RateLimiter:
    """Spaces calls at least `min_interval_s` apart. Clock and sleep are injectable."""

    def __init__(
        self, min_interval_s: float, clock: Clock = time.monotonic, sleep: Sleep = time.sleep
    ) -> None:
        self._interval = min_interval_s
        self._clock = clock
        self._sleep = sleep
        self._last: float | None = None
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = self._clock()
            if self._last is not None:
                delay = self._last + self._interval - now
                if delay > 0:
                    self._sleep(delay)
                    now += delay
            self._last = now


class RecordingMatch(BaseModel):
    """ListenBrainz's best guess for an artist + title."""

    recording_mbid: UUID
    recording_name: str
    artist_credit_name: str
    artist_mbids: list[UUID] = []


class Recording(BaseModel):
    """A MusicBrainz recording with its ISRCs and artist credit."""

    mbid: UUID  # may differ from the requested MBID when MusicBrainz merged recordings
    title: str
    length_ms: int | None = None
    isrcs: list[str] = []
    # None in cache entries written before artist credits were requested.
    artist_credit_name: str | None = None
    artist_mbids: list[UUID] = []


def _artist_credit(body: dict[str, Any]) -> tuple[str | None, list[UUID]]:
    credits = body.get("artist-credit")
    if not credits:
        return None, []
    name = "".join(f"{c.get('name', '')}{c.get('joinphrase', '')}" for c in credits).strip()
    mbids = [UUID(c["artist"]["id"]) for c in credits if c.get("artist", {}).get("id")]
    return name or None, mbids


def _client(base_url: str, http: httpx.Client | None) -> httpx.Client:
    if http is None:
        return httpx.Client(base_url=base_url, timeout=15, headers={"User-Agent": USER_AGENT})
    http.headers["User-Agent"] = USER_AGENT
    return http


def _retry_delay(response: httpx.Response, attempt: int) -> float:
    for header in ("Retry-After", "X-RateLimit-Reset-In"):
        try:
            return max(float(response.headers[header]), 0.0)
        except (KeyError, ValueError):
            continue
    return float(2**attempt)


def _get_json(
    http: httpx.Client,
    path: str,
    params: dict[str, str],
    sleep: Sleep,
    before_request: Callable[[], None] = lambda: None,
) -> dict[str, Any] | None:
    """GET JSON, retrying rate-limit and gateway errors. Returns None on 404.

    Follows a redirect on the same host: MusicBrainz answers an MBID it has merged into
    another recording with a 301 to the surviving one (the body then carries its MBID).
    Each hop is a request, so it waits for `before_request` too.
    """
    url: str | httpx.URL = path
    query: dict[str, str] | None = params
    redirects = 0
    attempt = 0
    while True:
        before_request()
        try:
            response = http.get(url) if query is None else http.get(url, params=query)
        except httpx.HTTPError as exc:
            raise MetadataUnavailable(f"{path}: {exc}") from exc
        location = response.headers.get("location")
        if response.is_redirect and location and redirects < MAX_REDIRECTS:
            target = response.url.join(location)
            if target.host != response.url.host:
                raise MetadataUnavailable(f"{path}: redirected off {response.url.host}")
            url, query, redirects = target, None, redirects + 1  # the query is in `target`
            continue
        attempt += 1
        if response.status_code in RETRY_STATUSES and attempt < MAX_ATTEMPTS:
            sleep(_retry_delay(response, attempt - 1))
            continue
        if response.status_code == 404:
            return None
        try:
            response.raise_for_status()
            body = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise MetadataUnavailable(f"{path}: {exc}") from exc
        return body if isinstance(body, dict) else {}


class ListenBrainzClient:
    def __init__(self, http: httpx.Client | None = None, sleep: Sleep = time.sleep) -> None:
        self._http = _client(LISTENBRAINZ_BASE, http)
        self._sleep = sleep

    def lookup(self, artist: str, title: str) -> RecordingMatch | None:
        """https://listenbrainz.readthedocs.io/en/latest/users/api/metadata.html"""
        body = _get_json(
            self._http,
            "/1/metadata/lookup/",
            {"artist_name": artist, "recording_name": title},
            self._sleep,
        )
        if not body or not body.get("recording_mbid"):
            return None
        return RecordingMatch(
            recording_mbid=body["recording_mbid"],
            recording_name=body.get("recording_name") or title,
            artist_credit_name=body.get("artist_credit_name") or artist,
            artist_mbids=body.get("artist_mbids") or [],
        )


class MusicBrainzClient:
    def __init__(
        self,
        http: httpx.Client | None = None,
        limiter: RateLimiter | None = None,
        sleep: Sleep = time.sleep,
    ) -> None:
        self._http = _client(MUSICBRAINZ_BASE, http)
        self._sleep = sleep
        self._limiter = limiter or RateLimiter(MUSICBRAINZ_MIN_INTERVAL_S, sleep=sleep)

    def recording(self, mbid: UUID) -> Recording | None:
        body = _get_json(
            self._http,
            f"/ws/2/recording/{mbid}",
            {"inc": "isrcs+artist-credits", "fmt": "json"},
            self._sleep,
            before_request=self._limiter.wait,
        )
        if not body or not body.get("id"):
            return None
        credit, artist_mbids = _artist_credit(body)
        return Recording(
            mbid=body["id"],
            title=body.get("title", ""),
            length_ms=body.get("length") or None,
            isrcs=[i.upper() for i in body.get("isrcs", [])],
            artist_credit_name=credit,
            artist_mbids=artist_mbids,
        )

    def recordings_by_isrc(self, isrc: str) -> list[UUID]:
        """Recording MBIDs carrying this ISRC (MusicBrainz duplicates often share one),
        in MusicBrainz's order. Empty when MusicBrainz doesn't know the ISRC."""
        body = _get_json(
            self._http,
            f"/ws/2/isrc/{isrc.upper()}",
            {"fmt": "json"},
            self._sleep,
            before_request=self._limiter.wait,
        )
        if not body:
            return []
        return [UUID(r["id"]) for r in body.get("recordings", []) if r.get("id")]
