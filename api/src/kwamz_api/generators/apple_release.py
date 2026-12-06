"""The release (album, EP, single) a seed is on, from Apple Music at radio time.

For the same-release stand-in (`seeds.release`). A radio waits at most its budget, on
top of Apple search's; inside `apple_search.longer_wait` (radio checks) up to
CHECK_WAIT_S, never the whole longer wait. A lookup still running then finishes in the
background and is cached, so the seed's next radio has it. Answers are kept in SQLite
next to the index's other Apple caches: releases for good, "no release" for 30 days,
errors not at all. A 429 pauses these lookups and Apple search together (`ApplePause`).
"""

import logging
import sqlite3
import threading
import time
from collections.abc import Callable
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from datetime import timedelta
from pathlib import Path
from typing import Protocol, runtime_checkable

from kwamz_api.generators.apple_search import (
    TOO_MANY_REQUESTS,
    ApplePause,
    submit,
    wait_for,
)
from kwamz_core.apple import AppleMusicUnavailable
from kwamz_core.resolver import NEGATIVE_TTL
from kwamz_core.songs import AppleRelease

log = logging.getLogger(__name__)

WORKERS = 4
# Inside `longer_wait` (radio checks), wait at most this long, or the budget if longer.
CHECK_WAIT_S = 5.0


@runtime_checkable
class ReleaseCatalog(Protocol):
    """The part of `kwamz_core.apple.AppleMusicClient` used here."""

    @property
    def storefront(self) -> str: ...

    def song_release(self, apple_id: str) -> AppleRelease | None: ...


class _Cached:
    def __init__(self, release: AppleRelease | None) -> None:
        self.release = release


class ReleaseCache:
    """Apple song ID -> its release, or none. Safe to share between threads. A broken
    cache only logs: it never fails a radio."""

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
            "create table if not exists apple_release"
            " (apple_id text primary key, release text, fetched_at real not null)"
        )
        self._lock = threading.Lock()
        self._ttl = negative_ttl.total_seconds()
        self._clock = clock

    def get(self, apple_id: str) -> _Cached | None:
        """The cached answer, or None when there is none (or the miss has expired)."""
        try:
            with self._lock:
                row = self._db.execute(
                    "select release, fetched_at from apple_release where apple_id = ?",
                    (apple_id,),
                ).fetchone()
            if row is None:
                return None
            release, fetched_at = row
            if release is None:
                return _Cached(None) if self._clock() - fetched_at < self._ttl else None
            return _Cached(AppleRelease.model_validate_json(release))
        except Exception:
            log.warning("apple release cache: read failed", exc_info=True)
            return None

    def put(self, apple_id: str, release: AppleRelease | None) -> None:
        value = release.model_dump_json() if release is not None else None
        try:
            with self._lock, self._db:
                self._db.execute(
                    "insert or replace into apple_release values (?, ?, ?)",
                    (apple_id, value, self._clock()),
                )
        except Exception:
            log.warning("apple release cache: write failed", exc_info=True)

    def close(self) -> None:
        with self._lock:
            self._db.close()


class AppleReleases:
    """Looks a song's release up on Apple Music in a thread pool, within a time budget."""

    def __init__(
        self,
        catalog: ReleaseCatalog,
        cache: ReleaseCache,
        budget_s: float,
        *,
        workers: int = WORKERS,
        pause: ApplePause | None = None,
    ) -> None:
        """`pause`: shared with Apple search on this catalog; without one, its own."""
        self._catalog = catalog
        self._cache = cache
        self.budget_s = budget_s
        self.pause = pause or ApplePause()
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="apple-release")
        self._pending: dict[str, Future[AppleRelease | None]] = {}
        self._lock = threading.Lock()

    def release(self, apple_id: str) -> AppleRelease | None:
        """The release this Apple song is on; None when it has none, on errors, and when
        the answer doesn't arrive in time. A lookup in flight is never asked twice;
        nothing new is asked while Apple is paused or once `close` has run."""
        if (hit := self._cache.get(apple_id)) is not None:
            return hit.release
        new = False
        with self._lock:
            future = self._pending.get(apple_id)
            if future is None and not self.pause.active:
                future = submit(self._pool, self._lookup, apple_id)
                if future is not None:
                    self._pending[apple_id] = future
                    new = True
        if future is None:
            return None
        if new:
            # Outside the lock: a finished future runs the callback right here.
            future.add_done_callback(lambda _: self._done(apple_id))
        try:
            return future.result(timeout=self.wait_s())
        except FutureTimeout:
            log.info("apple release: no answer within the budget for %s", apple_id)
        except (CancelledError, Exception):
            pass  # logged by _lookup
        return None

    def wait_s(self) -> float:
        """The budget; inside `longer_wait`, up to CHECK_WAIT_S."""
        return max(min(wait_for(self.budget_s), max(self.budget_s, CHECK_WAIT_S)), 0)

    def _lookup(self, apple_id: str) -> AppleRelease | None:
        """Not cached when it fails: asked again next time."""
        if self.pause.active:
            raise RuntimeError("apple release: paused")
        try:
            release = self._catalog.song_release(apple_id)
        except AppleMusicUnavailable as exc:
            if exc.status == TOO_MANY_REQUESTS:
                self.pause.start("apple release")
            else:
                log.warning("apple release lookup failed for %s", apple_id, exc_info=True)
            raise
        except Exception:
            log.warning("apple release lookup failed for %s", apple_id, exc_info=True)
            raise
        self._cache.put(apple_id, release)
        return release

    def _done(self, apple_id: str) -> None:
        with self._lock:
            self._pending.pop(apple_id, None)

    def close(self) -> None:
        """Stop: queued lookups are dropped, running ones finish."""
        self._pool.shutdown(wait=False, cancel_futures=True)


def cache_path(index_dir: Path, storefront: str) -> Path:
    """Next to the index's other Apple caches, shared by every model."""
    return index_dir.parent / f"apple-release-{storefront}.sqlite"
