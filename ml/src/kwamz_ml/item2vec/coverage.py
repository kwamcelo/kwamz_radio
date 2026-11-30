"""Coverage: get the recordings item2vec knows into `songs`, so they can be recommended.

A model vector only reaches the radio when its recording MBID has a playable `songs` row.
Two passes, both through C1's resolver (same caches, rate limit and merge rules):

* **Reverse** (`link_apple_only`): Apple-ID-only rows (in-app search, the dummy) that
  carry an ISRC ask MusicBrainz which recording has it, and gain that MBID. Cheap: one
  request per row, and these are songs people actually picked.
* **Forward** (`resolve_pending`): the N most-listened recordings, MBID → MusicBrainz
  ISRCs → Apple (or Apple text search) → `songs`.

Both are resumable: work already done (a `songs` row, or a fresh `lookup_cache` entry)
is skipped, and progress is committed every `batch_size` items. An outage stops the run
after committing the finished items; stopping it (Ctrl-C) loses at most one batch.
"""

import heapq
import logging
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol
from uuid import UUID

import psycopg
import pyarrow.parquet as pq
from gensim.models import KeyedVectors
from psycopg.rows import class_row

from kwamz_core.apple import AppleMusicUnavailable
from kwamz_core.musicbrainz import MetadataUnavailable
from kwamz_core.resolver import NEGATIVE_TTL, MatchMethod, MbidResolution
from kwamz_core.songs import SONG_COLUMNS, Song

log = logging.getLogger(__name__)

DEFAULT_TOP = 200_000
DEFAULT_BATCH = 50
_READ_ROWS = 1_000_000

# (recording MBID as text, listens), most listened first.
type Ranked = list[tuple[str, int]]
type Progress = Callable[[str], None]


class Resolver(Protocol):
    """The part of `kwamz_core.resolver.SongResolver` this module uses."""

    def resolve_mbid(self, mbid: UUID) -> MbidResolution: ...

    def link_isrc(
        self, song: Song, prefer: Callable[[list[UUID]], UUID | None] | None = None
    ) -> Song | None: ...


# --- what to cover -----------------------------------------------------------------


def counts_from_model(vectors: KeyedVectors) -> Iterator[tuple[str, int]]:
    """Every vocabulary song with its training count (gensim keeps them sorted)."""
    for key in vectors.index_to_key:
        yield str(key), int(vectors.get_vecattr(key, "count"))


def counts_from_parquet(path: Path) -> Iterator[tuple[str, int]]:
    """B1's `recording_counts.parquet` (recording_mbid, listens), streamed."""
    with pq.ParquetFile(path) as f:
        for batch in f.iter_batches(_READ_ROWS, columns=["recording_mbid", "listens"]):
            yield from zip(batch.column(0).to_pylist(), batch.column(1).to_pylist(), strict=True)


def top(counts: Iterable[tuple[str, int]], n: int) -> Ranked:
    """The n most listened, in bounded memory (ties by MBID, for a stable order)."""
    valid = ((str(m), listens) for key, listens in counts if (m := _uuid(key)) is not None)
    return heapq.nlargest(n, valid, key=lambda kc: (kc[1], kc[0]))


def _uuid(key: str) -> UUID | None:
    try:
        return UUID(key)
    except ValueError:
        return None


# --- what `songs` already has ------------------------------------------------------


def known_songs(conn: psycopg.Connection) -> dict[str, tuple[UUID, bool]]:
    """Recording MBID (as text) → (the `songs.mbid` it lands on, playable).

    Includes MBIDs MusicBrainz has merged into another recording: the resolver stores
    the canonical MBID, while sessions may still use the old one.
    """
    known: dict[str, tuple[UUID, bool]] = {
        str(mbid): (mbid, playable)
        for mbid, playable in conn.execute(
            "select mbid, apple_id is not null or youtube_video_id is not null"
            " from songs where mbid is not null"
        )
    }
    for old, new in conn.execute(
        "select key, value ->> 'mbid' from lookup_cache"
        " where source = 'musicbrainz_recording' and found and value ->> 'mbid' <> key"
    ):
        if old not in known and new in known:
            known[old] = known[new]
    return known


def _fresh_cache_keys(conn: psycopg.Connection, source: str) -> set[str]:
    """Keys the resolver would answer from its cache (hits; misses younger than the TTL)."""
    rows = conn.execute(
        "select key from lookup_cache where source = %s"
        " and (found or fetched_at > now() - %s::interval)",
        (source, NEGATIVE_TTL),
    )
    return {r[0] for r in rows}


def pending(conn: psycopg.Connection, ranked: Ranked) -> list[UUID]:
    """The ranked MBIDs still to resolve, in rank order."""
    known = known_songs(conn)
    cached = _fresh_cache_keys(conn, "musicbrainz_recording")
    out: list[UUID] = []
    for key, _ in ranked:
        mbid = _uuid(key)
        if mbid is not None and str(mbid) not in known and str(mbid) not in cached:
            out.append(mbid)
    return out


# --- running -----------------------------------------------------------------------


@dataclass
class RunStats:
    done: int = 0
    playable: int = 0
    mbid_only: int = 0
    not_found: int = 0
    by_method: dict[str, int] = field(default_factory=dict)

    def line(self, total: int) -> str:
        return (
            f"{self.done:,}/{total:,} resolved: {self.playable:,} on Apple,"
            f" {self.mbid_only:,} not on Apple, {self.not_found:,} unknown to MusicBrainz"
        )


def _batches[T](items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _run_batched[T](
    conn: psycopg.Connection,
    items: Sequence[T],
    batch_size: int,
    work: Callable[[T], None],
    after_batch: Callable[[], None],
) -> None:
    """One transaction per batch, one savepoint per item. An outage keeps the finished
    items of the batch, then re-raises."""
    for batch in _batches(items, batch_size):
        failure: Exception | None = None
        with conn.transaction():
            for item in batch:
                try:
                    with conn.transaction():
                        work(item)
                except (MetadataUnavailable, AppleMusicUnavailable) as exc:
                    failure = exc
                    break
        after_batch()
        if failure is not None:
            raise failure


def resolve_pending(
    conn: psycopg.Connection,
    resolver: Resolver,
    mbids: Sequence[UUID],
    batch_size: int = DEFAULT_BATCH,
    progress: Progress = log.info,
) -> RunStats:
    """Resolve each MBID into `songs`. Use an autocommit connection: batches commit."""
    stats = RunStats()

    def work(mbid: UUID) -> None:
        result = resolver.resolve_mbid(mbid)
        stats.done += 1
        if result.song is None:
            stats.not_found += 1
        elif result.playable:
            stats.playable += 1
        else:
            stats.mbid_only += 1
        method = (result.method or MatchMethod.MBID_ONLY).value if result.song else "none"
        stats.by_method[method] = stats.by_method.get(method, 0) + 1

    _run_batched(conn, mbids, batch_size, work, lambda: progress(stats.line(len(mbids))))
    return stats


@dataclass
class LinkStats:
    checked: int = 0
    linked: int = 0


def apple_only_songs(conn: psycopg.Connection) -> list[Song]:
    """Apple-ID-only rows with an ISRC that MusicBrainz hasn't been asked about yet."""
    cached = _fresh_cache_keys(conn, "musicbrainz_isrc")
    with conn.cursor(row_factory=class_row(Song)) as cur:
        cur.execute(
            f"select {SONG_COLUMNS} from songs"
            " where mbid is null and apple_id is not null and isrc is not null"
            " order by updated_at desc, id"
        )
        return [s for s in cur.fetchall() if s.isrc and s.isrc.upper() not in cached]


def link_apple_only(
    conn: psycopg.Connection,
    resolver: Resolver,
    listens: dict[str, int],
    batch_size: int = DEFAULT_BATCH,
    progress: Progress = log.info,
) -> LinkStats:
    """When an ISRC maps to several recordings, the one with most `listens` wins (so the
    row lands on the MBID item2vec knows best); MusicBrainz's first otherwise."""
    songs = apple_only_songs(conn)
    stats = LinkStats()

    def prefer(mbids: list[UUID]) -> UUID | None:
        if not mbids:
            return None
        return max(mbids, key=lambda m: (listens.get(str(m), 0), -mbids.index(m)))

    def work(song: Song) -> None:
        stats.checked += 1
        if resolver.link_isrc(song, prefer) is not None:
            stats.linked += 1

    def report() -> None:
        progress(
            f"{stats.checked:,}/{len(songs):,} Apple-only songs checked, {stats.linked:,} linked"
        )

    _run_batched(conn, songs, batch_size, work, report)
    return stats


# --- reporting ---------------------------------------------------------------------


@dataclass
class Coverage:
    label: str
    songs: int = 0
    listens: int = 0
    in_songs: int = 0
    playable: int = 0
    listens_in_songs: int = 0
    listens_playable: int = 0

    def summary(self) -> str:
        def pct(part: int, whole: int) -> str:
            return f"{100 * part / whole:.1f}%" if whole else "n/a"

        return (
            f"{self.label}: {self.songs:,} recordings, {self.listens:,} listens\n"
            f"  playable song row: {self.playable:,} recordings ({pct(self.playable, self.songs)}),"
            f" {pct(self.listens_playable, self.listens)} of listens\n"
            f"  any song row:      {self.in_songs:,} recordings ({pct(self.in_songs, self.songs)}),"
            f" {pct(self.listens_in_songs, self.listens)} of listens"
        )


def coverage(conn: psycopg.Connection, counts: Iterable[tuple[str, int]], label: str) -> Coverage:
    known = known_songs(conn)
    report = Coverage(label)
    for key, listens in counts:
        report.songs += 1
        report.listens += listens
        mbid = _uuid(key)
        hit = known.get(str(mbid)) if mbid else None
        if hit is not None:
            report.in_songs += 1
            report.listens_in_songs += listens
            if hit[1]:
                report.playable += 1
                report.listens_playable += listens
    return report
