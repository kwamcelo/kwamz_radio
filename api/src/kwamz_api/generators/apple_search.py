"""Apple search at radio time: neighbours the index has no Apple ID for (no ISRC in
MusicBrainz, or none Apple knows) are looked up on Apple Music by artist + title.

The match rule is the C1 resolver's (`pick_search_match`): title and artist must match
once normalised, the length must be within 3 s of MusicBrainz's when it has one, and
differently long matches without a length are ambiguous. When a credit with several
artists finds nothing, the first credited artist alone is tried too.

A radio waits at most its budget for answers (radio checks wait longer: `longer_wait`).
Lookups still running then finish in the background and are cached, so the next radio
near these songs gets them. Answers are kept in SQLite next to the index's ISRC cache:
matches for good, misses (no match, ambiguous) for 30 days, errors not at all. After
Apple says "too many requests" (429), nothing new is asked for `PAUSE_S`, here or by
the release lookups (`apple_release`) sharing the catalog's `ApplePause`.
"""

import logging
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Protocol, runtime_checkable

from kwamz_core.apple import AppleMusicUnavailable
from kwamz_core.resolver import NEGATIVE_TTL, SEARCH_LIMIT, pick_search_match
from kwamz_core.songs import AppleSong

log = logging.getLogger(__name__)

WORKERS = 8
# Lookups queued or running at most; beyond that a radio skips them rather than queueing.
MAX_PENDING = 100
# After a 429 from Apple, ask nothing new for this long.
PAUSE_S = 30.0
TOO_MANY_REQUESTS = 429
# Separators between credited artists ("A; B", "A, B & C", "A feat. B", "A x B").
_CREDIT_SPLIT = re.compile(
    r"\s*(?:;|,|&|\+|/|\bfeat\.?|\bft\.?|\bfeaturing\b|\bx\b|\bwith\b)\s*", re.I
)

_wait_override: ContextVar[float | None] = ContextVar("apple_search_wait", default=None)


@contextmanager
def longer_wait(seconds: float) -> Iterator[None]:
    """Radios made inside wait up to `seconds` for Apple search instead of their budget."""
    token = _wait_override.set(seconds)
    try:
        yield
    finally:
        _wait_override.reset(token)


def wait_for(budget_s: float) -> float:
    """How long a radio made now waits: its budget, unless inside `longer_wait`."""
    override = _wait_override.get()
    return budget_s if override is None else max(override, budget_s)


@runtime_checkable
class SongSearch(Protocol):
    """The part of `kwamz_core.apple.AppleMusicClient` used here."""

    @property
    def storefront(self) -> str: ...

    def search_songs(self, term: str, limit: int = ..., offset: int = ...) -> list[AppleSong]: ...


def first_artist(credit: str) -> str:
    return _CREDIT_SPLIT.split(credit, maxsplit=1)[0].strip()


@dataclass(frozen=True)
class SearchQuery:
    artist: str
    title: str
    duration_ms: int | None = None

    @property
    def key(self) -> str:
        return f"{self.artist.casefold()}\n{self.title.casefold()}\n{self.duration_ms or ''}"


@dataclass(frozen=True)
class Answer:
    song: AppleSong | None  # None: Apple has no match (or only ambiguous ones)


class SearchCache:
    """query key -> the Apple song it matched, or none. Safe to share between threads.
    A broken cache only logs: it never fails a radio."""

    def __init__(
        self,
        path: Path | str,
        negative_ttl: timedelta = NEGATIVE_TTL,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if isinstance(path, Path):
            path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute(
            "create table if not exists apple_search"
            " (key text primary key, song text, fetched_at real not null)"
        )
        self._lock = threading.Lock()
        self._ttl = negative_ttl.total_seconds()
        self._clock = clock

    def get(self, key: str) -> Answer | None:
        """The cached answer, or None when there is none (or the miss has expired)."""
        try:
            with self._lock:
                row = self._db.execute(
                    "select song, fetched_at from apple_search where key = ?", (key,)
                ).fetchone()
            if row is None:
                return None
            song, fetched_at = row
            if song is None:
                return Answer(None) if self._clock() - fetched_at < self._ttl else None
            return Answer(AppleSong.model_validate_json(song))
        except Exception:
            log.warning("apple search cache: read failed", exc_info=True)
            return None

    def put(self, key: str, song: AppleSong | None) -> None:
        value = song.model_dump_json() if song is not None else None
        try:
            with self._lock, self._db:
                self._db.execute(
                    "insert or replace into apple_search values (?, ?, ?)",
                    (key, value, self._clock()),
                )
        except Exception:
            log.warning("apple search cache: write failed", exc_info=True)

    def close(self) -> None:
        with self._lock:
            self._db.close()


class _Paused(Exception):
    """Apple asked us to slow down: this lookup was not sent."""


class ApplePause:
    """After a 429 from Apple, nothing new is asked for `pause_s`. One per catalog,
    shared by every kind of radio-time lookup (search, releases)."""

    def __init__(self, pause_s: float = PAUSE_S, clock: Callable[[], float] = time.monotonic):
        self.pause_s = pause_s
        self._clock = clock
        self._until = 0.0

    @property
    def active(self) -> bool:
        return self._clock() < self._until

    def start(self, what: str) -> None:
        log.warning("%s: rate-limited by Apple, pausing %.0f s", what, self.pause_s)
        self._until = self._clock() + self.pause_s


def submit[T](pool: ThreadPoolExecutor, fn: Callable[..., T], *args: object) -> Future[T] | None:
    """`pool.submit`, or None once the pool is shut down (the API is stopping): the
    radio goes without the lookup instead of failing."""
    try:
        return pool.submit(fn, *args)
    except RuntimeError:
        return None


class AppleSearch:
    """Looks songs up on Apple Music in a thread pool, within a time budget."""

    def __init__(
        self,
        catalog: SongSearch,
        cache: SearchCache,
        *,
        workers: int = WORKERS,
        max_pending: int = MAX_PENDING,
        pause_s: float = PAUSE_S,
        clock: Callable[[], float] = time.monotonic,
        pause: ApplePause | None = None,
    ) -> None:
        """`pause`: shared with other lookups on this catalog; without one, its own."""
        self._catalog = catalog
        self._cache = cache
        self._max_pending = max_pending
        self.pause = pause or ApplePause(pause_s, clock)
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="apple-search")
        self._pending: dict[str, Future[AppleSong | None]] = {}
        self._lock = threading.Lock()

    def find(self, queries: Sequence[SearchQuery], budget_s: float) -> list[AppleSong | None]:
        """The Apple song matching each query; None for misses, errors and answers that
        didn't arrive within `budget_s`. A lookup already in flight is never asked twice.
        Nothing new is asked while paused or when `max_pending` lookups are waiting."""
        answers: list[AppleSong | None] = [None] * len(queries)
        waiting: dict[int, Future[AppleSong | None]] = {}
        asked = cached = skipped = 0
        for i, q in enumerate(queries):
            if (hit := self._cache.get(q.key)) is not None:
                answers[i] = hit.song
                cached += 1
                continue
            new = False
            with self._lock:
                future = self._pending.get(q.key)
                if (
                    future is None
                    and not self.pause.active
                    and len(self._pending) < self._max_pending
                ):
                    future = submit(self._pool, self._lookup, q)
                    if future is not None:
                        self._pending[q.key] = future
                        new = True
            if future is None:
                skipped += 1
                continue
            if new:
                asked += 1
                # Outside the lock: a finished future runs the callback right here.
                future.add_done_callback(lambda _, key=q.key: self._done(key))
            waiting[i] = future
        if waiting:
            wait(waiting.values(), timeout=max(budget_s, 0))
        late = 0
        for i, future in waiting.items():
            if not future.done():
                late += 1
            elif not future.cancelled() and future.exception() is None:
                answers[i] = future.result()
        log.info(
            "apple search: %d songs, %d cached, %d asked, %d skipped, %d still running,"
            " %d matched",
            len(queries), cached, asked, skipped, late, sum(a is not None for a in answers),
        )  # fmt: skip
        return answers

    def _lookup(self, q: SearchQuery) -> AppleSong | None:
        """Not cached when it fails: asked again next time."""
        song = self._search(q.artist, q)
        first = first_artist(q.artist)
        if song is None and first and first.casefold() != q.artist.casefold():
            song = self._search(first, q)
        self._cache.put(q.key, song)
        return song

    def _search(self, artist: str, q: SearchQuery) -> AppleSong | None:
        if self.pause.active:
            raise _Paused
        try:
            found = self._catalog.search_songs(f"{artist} {q.title}", limit=SEARCH_LIMIT)
        except AppleMusicUnavailable as exc:
            if exc.status == TOO_MANY_REQUESTS:
                self.pause.start("apple search")
            raise
        except Exception:
            log.warning("apple search failed for %r", q, exc_info=True)
            raise
        song, _ = pick_search_match(found, [q.title], [q.artist, artist], q.duration_ms)
        return song

    def _done(self, key: str) -> None:
        with self._lock:
            self._pending.pop(key, None)

    def close(self) -> None:
        """Stop: queued lookups are dropped, running ones finish."""
        self._pool.shutdown(wait=False, cancel_futures=True)


def cache_path(index_dir: Path, storefront: str) -> Path:
    """Next to the index's `apple-isrc-<storefront>.sqlite`, shared by every model."""
    return index_dir.parent / f"apple-search-{storefront}.sqlite"
