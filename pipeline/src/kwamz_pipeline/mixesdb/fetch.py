"""Polite, cached fetching from MixesDB.

- Only `https://www.mixesdb.com` is ever asked: any other scheme or host, as a URL or a
  redirect target, is refused.
- robots.txt is read first (and again every day) and every URL and redirect target is
  checked against it; a refused URL raises `Disallowed` instead of being fetched.
- One request at a time, starting at least `max(4 s, Crawl-delay)` after the previous
  response ended, counting retries, redirects and robots.txt itself.
- Network errors and 429 back off (30 s doubling up to 10 min; a Retry-After is waited
  out in full). With `retries=None` (the full crawl) they never give up, so a laptop
  waking from sleep just carries on. 5xx and 408 get `server_retries` tries per URL,
  then `PageFailed`. 401/403 raise `Refused`: the run stops for good.
- Every answer is cached under `<cache>/pages/` (gzip), 404/410 and other 4xx as a
  `.missing` marker, so reruns never fetch a page again. Files are written to a
  temporary name, synced and renamed, so killing the process never leaves a half page;
  a cached file that won't decompress anyway is deleted and fetched again.
"""

import gzip
import hashlib
import logging
import os
import time
import zlib
from collections.abc import Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import httpx

from kwamz_pipeline.mixesdb.robots import Robots

log = logging.getLogger(__name__)

SCHEME, HOST = "https", "www.mixesdb.com"
BASE = f"{SCHEME}://{HOST}"
ROBOTS_URL = f"{BASE}/robots.txt"
# Fully generic on purpose: no personal or project names, emails or account links.
USER_AGENT = "music-tracklist-research/0.1 (non-commercial)"
MIN_INTERVAL = 4.0
FIRST_BACKOFF = 30.0
MAX_BACKOFF = 600.0  # caps our own doubling; a server's Retry-After is honoured in full
SERVER_RETRIES = 6  # tries per URL on 5xx / 408
MAX_REDIRECTS = 3
ROBOTS_TTL = 24 * 3600.0


class Disallowed(Exception):
    """robots.txt refuses this URL: the run stops rather than fetch it."""


class FetchFailed(Exception):
    """The site kept failing: stop and rerun later."""


class Refused(FetchFailed):
    """The site refused us (401/403): stop for good and find out why."""


class PageFailed(FetchFailed):
    """This page kept failing (5xx, 408): try it again in a later run."""


class BadPage(FetchFailed):
    """This page can't be fetched as asked (a redirect loop, or a redirect off the site):
    no later run will do better."""


def on_site(url: str) -> bool:
    parts = urlsplit(url)
    return parts.scheme == SCHEME and parts.netloc == HOST


def make_client(transport: httpx.BaseTransport | None = None) -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": USER_AGENT},
        timeout=60.0,
        follow_redirects=False,  # each hop is checked against robots.txt and rate-limited
        transport=transport,
    )


class Fetcher:
    def __init__(
        self,
        cache: Path,
        client: httpx.Client,
        *,
        min_interval: float = MIN_INTERVAL,
        retries: int | None = 6,
        server_retries: int = SERVER_RETRIES,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        wall: Callable[[], float] = time.time,
    ) -> None:
        self.cache = cache
        self._client = client
        self._interval = min_interval
        self._retries = retries
        self._server_retries = server_retries
        self._clock = clock
        self._sleep = sleep
        self._wall = wall  # wall time for the robots.txt age: survives sleep, unlike clock
        self._next_at: float | None = None
        self._robots: Robots | None = None
        self._robots_read = 0.0
        self.requests = 0  # outbound requests made (for reports and tests)

    # --- cache -------------------------------------------------------------------------

    def path_for(self, url: str) -> Path:
        digest = hashlib.sha1(url.encode()).hexdigest()
        return self.cache / "pages" / digest[:2] / f"{digest}.html.gz"

    def cached(self, url: str) -> bytes | None:
        path = self.path_for(url)
        try:
            return gzip.decompress(path.read_bytes())
        except FileNotFoundError:
            return None
        except (OSError, EOFError, zlib.error):
            log.warning("%s: unreadable cache file, fetching it again", url)
            path.unlink(missing_ok=True)
            return None

    def is_cached(self, url: str) -> bool:
        path = self.path_for(url)
        return path.exists() or path.with_suffix(".missing").exists()

    def _store(self, url: str, body: bytes | None) -> None:
        path = self.path_for(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        target = path if body is not None else path.with_suffix(".missing")
        tmp = target.with_name(target.name + ".tmp")
        with tmp.open("wb") as f:
            f.write(gzip.compress(body) if body is not None else b"")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)

    # --- network -----------------------------------------------------------------------

    @property
    def robots(self) -> Robots:
        if self._robots is None or self._wall() - self._robots_read > ROBOTS_TTL:
            response = self._with_backoff(ROBOTS_URL)
            if response.status_code in (401, 403):
                raise Refused(f"robots.txt answered {response.status_code}")
            if response.status_code >= 400:
                raise FetchFailed(f"robots.txt answered {response.status_code}")
            self._robots_read = self._wall()
            self._robots = Robots(response.text, USER_AGENT)
            self._interval = max(self._interval, self._robots.crawl_delay or 0.0)
            log.info("robots.txt read: one request every %.0f s", self._interval)
        return self._robots

    def get(self, url: str, *, refresh: bool = False) -> bytes | None:
        """The page body, from the cache when there; None for a missing page (4xx)."""
        if not on_site(url):
            raise Disallowed(f"{url}: not on {BASE}")
        if not refresh:
            if (body := self.cached(url)) is not None:
                return body
            if self.path_for(url).with_suffix(".missing").exists():
                return None
        hop = url
        for _ in range(MAX_REDIRECTS + 1):
            if not self.robots.allowed(hop):
                raise Disallowed(hop)
            response = self._with_backoff(hop)
            if response.is_redirect and (location := response.headers.get("location")):
                hop = urljoin(hop, location)
                if not on_site(hop):
                    raise BadPage(f"{url} redirects off the site, to {hop}")
                continue
            if response.status_code in (401, 403):
                raise Refused(f"{url} answered {response.status_code}")
            if 400 <= response.status_code < 500:
                if response.status_code not in (404, 410):
                    log.warning("%s answered %d; skipped", url, response.status_code)
                self._store(url, None)
                return None
            if response.status_code != 200:
                raise PageFailed(f"{url} answered {response.status_code}")
            self._store(url, response.content)
            return response.content
        raise BadPage(f"{url}: more than {MAX_REDIRECTS} redirects")

    def _request(self, url: str) -> httpx.Response:
        if self._next_at is not None and (delay := self._next_at - self._clock()) > 0:
            self._sleep(delay)
        self.requests += 1
        try:
            return self._client.get(url)
        finally:
            # The gap runs from the end of this response, however long it took.
            self._next_at = self._clock() + self._interval

    def _with_backoff(self, url: str) -> httpx.Response:
        delay = FIRST_BACKOFF
        waits = server_errors = 0
        while True:
            try:
                response = self._request(url)
            except httpx.TransportError as exc:
                waits += 1
                if self._retries is not None and waits > self._retries:
                    raise FetchFailed(f"{url}: {exc}") from exc
                wait = delay
                log.warning("%s: %s; retrying in %.0f s", url, exc, wait)
            else:
                status = response.status_code
                if status == 429:
                    waits += 1
                    if self._retries is not None and waits > self._retries:
                        raise FetchFailed(f"{url} kept answering 429")
                elif status >= 500 or status == 408:
                    server_errors += 1
                    if server_errors >= self._server_retries:
                        raise PageFailed(f"{url} answered {status} {server_errors} times")
                else:
                    return response
                wait = retry_after(response, self._wall()) or delay
                log.warning("%s answered %d; waiting %.0f s", url, status, wait)
            self._sleep(wait)
            delay = min(delay * 2, MAX_BACKOFF)


def retry_after(response: httpx.Response, now: float) -> float | None:
    """A Retry-After header in seconds: a number, or an HTTP date ("Wed, 21 Oct 2026
    07:28:00 GMT") counted from `now` (epoch seconds)."""
    value = response.headers.get("retry-after", "").strip()
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, when.timestamp() - datetime.fromtimestamp(now, UTC).timestamp())
