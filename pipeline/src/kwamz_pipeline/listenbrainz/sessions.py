"""Sessionise filtered listens into partitioned Parquet, in bounded memory.

Pass 1 streams listens into on-disk "spill" files, one per user bucket (a bucket holds
all listens of the users that hash into it). Pass 2 loads one bucket at a time, sorts it
by (user, ts), drops exact duplicates, splits sessions on gaps > 30 min, drops short
sessions and writes the result. Pass 3 totals per-recording listen counts the same way,
bucketed by recording MBID.

Output layout under `out_dir`:

    sessions/year=YYYY/month=MM/part-BBBB.parquet   (partitioned by session start)
    recording_counts.parquet                        (recording_mbid, listens)
    artist_counts.parquet                           (artist_mbid, listens)
"""

import hashlib
import hmac
import shutil
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq

from kwamz_pipeline.listenbrainz.listens import Listen

SESSION_GAP_S = 30 * 60
MIN_SESSION_TRACKS = 3
MIN_KEY_BYTES = 16

SPILL_SCHEMA = pa.schema(
    [
        ("user_hash", pa.string()),
        ("ts", pa.int64()),
        ("recording_mbid", pa.string()),
        ("artist_mbid", pa.string()),
    ]
)
SESSIONS_SCHEMA = pa.schema(
    [
        ("user_hash", pa.string()),
        ("session_id", pa.string()),
        # Parquet has no seconds unit: whole-second listen times, stored as ms.
        ("ts", pa.timestamp("ms", tz="UTC")),
        ("recording_mbid", pa.string()),
        ("artist_mbid", pa.string()),
    ]
)
COUNTS_SCHEMA = pa.schema([("recording_mbid", pa.string()), ("listens", pa.int64())])
ARTIST_COUNTS_SCHEMA = pa.schema([("artist_mbid", pa.string()), ("listens", pa.int64())])

_RECORDING_BUCKETS = 16  # by first hex digit of the MBID

type IntArray = npt.NDArray[np.int64]
type ObjArray = npt.NDArray[np.object_]


class UserHasher:
    """Keyed pseudonym for a user: HMAC-SHA256(key, user), first 128 bits as hex.

    Without the key a hash can't be linked back to a ListenBrainz user name.
    """

    def __init__(self, key: bytes, buckets: int) -> None:
        if len(key) < MIN_KEY_BYTES:
            raise ValueError(f"user hash key must be at least {MIN_KEY_BYTES} bytes")
        self._key = key
        self._buckets = buckets
        self._cache: dict[str, tuple[str, int]] = {}

    def __call__(self, user: str) -> tuple[str, int]:
        """Returns (user_hash, bucket)."""
        hit = self._cache.get(user)
        if hit is None:
            digest = hmac.new(self._key, user.encode(), hashlib.sha256).hexdigest()[:32]
            hit = self._cache[user] = (digest, int(digest[:8], 16) % self._buckets)
        return hit


def assign_sessions(
    user_codes: IntArray,
    ts: IntArray,
    gap_s: int = SESSION_GAP_S,
    min_tracks: int = MIN_SESSION_TRACKS,
) -> IntArray:
    """Session index per row (0..k-1, in row order) or -1 for rows in dropped sessions.

    Rows must be sorted by (user, ts). A new session starts at a new user or when the
    gap to the previous listen is strictly greater than `gap_s`.
    """
    n = len(ts)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    new = np.empty(n, dtype=bool)
    new[0] = True
    new[1:] = (user_codes[1:] != user_codes[:-1]) | (np.diff(ts) > gap_s)
    raw = np.cumsum(new) - 1
    sizes = np.bincount(raw)
    kept = sizes >= min_tracks
    remap = np.full(len(sizes), -1, dtype=np.int64)
    remap[kept] = np.arange(int(kept.sum()), dtype=np.int64)
    return remap[raw]


def session_id(user_hash: str, start_ts: int) -> str:
    """Deterministic: the same session gets the same id in every run."""
    return hashlib.blake2b(f"{user_hash}:{start_ts}".encode(), digest_size=8).hexdigest()


@dataclass(slots=True)
class SessionStats:
    duplicates_dropped: int = 0
    short_session_listens_dropped: int = 0
    listens_kept: int = 0
    users: int = 0
    sessions: int = 0
    unique_recordings: int = 0
    unique_artists: int = 0
    files: int = 0


class _SpillWriter:
    """Buffers rows per bucket and appends them to one Parquet file per bucket."""

    def __init__(self, directory: Path, schema: pa.Schema, buckets: int, buffer_rows: int):
        directory.mkdir(parents=True, exist_ok=True)
        self.directory = directory
        self._schema = schema
        self._buffer_rows = buffer_rows
        self._buffers: list[list[tuple[Any, ...]]] = [[] for _ in range(buckets)]
        self._writers: dict[int, pq.ParquetWriter] = {}

    def path(self, bucket: int) -> Path:
        return self.directory / f"{bucket:04d}.parquet"

    def add(self, bucket: int, row: tuple[Any, ...]) -> None:
        buffer = self._buffers[bucket]
        buffer.append(row)
        if len(buffer) >= self._buffer_rows:
            self._flush(bucket)

    def write(self, bucket: int, table: pa.Table) -> None:
        self._writer(bucket).write_table(table)

    def _writer(self, bucket: int) -> pq.ParquetWriter:
        writer = self._writers.get(bucket)
        if writer is None:
            writer = self._writers[bucket] = pq.ParquetWriter(self.path(bucket), self._schema)
        return writer

    def _flush(self, bucket: int) -> None:
        buffer = self._buffers[bucket]
        if not buffer:
            return
        columns = [list(col) for col in zip(*buffer, strict=True)]
        self._writer(bucket).write_table(pa.Table.from_arrays(columns, schema=self._schema))
        buffer.clear()

    def close(self) -> list[int]:
        """Flush everything; returns the buckets that have a file."""
        for bucket in range(len(self._buffers)):
            self._flush(bucket)
        for writer in self._writers.values():
            writer.close()
        return sorted(self._writers)


def _obj(column: pa.ChunkedArray) -> ObjArray:
    return np.asarray(column.to_pylist(), dtype=object)


def _sessionise_bucket(
    table: pa.Table,
    bucket: int,
    sessions_dir: Path,
    recordings: _SpillWriter,
    artist_counts: Counter[str],
    stats: SessionStats,
    gap_s: int,
    min_tracks: int,
) -> None:
    users = _obj(table.column("user_hash"))
    ts: IntArray = np.asarray(table.column("ts").to_numpy(), dtype=np.int64)
    recs = _obj(table.column("recording_mbid"))
    arts = _obj(table.column("artist_mbid"))

    user_values, user_codes = np.unique(users, return_inverse=True)
    rec_values, rec_codes = np.unique(recs, return_inverse=True)
    order = np.lexsort((rec_codes, ts, user_codes))
    user_codes, ts, rec_codes, arts = user_codes[order], ts[order], rec_codes[order], arts[order]

    # Exact duplicates (same user, time and recording) are re-submissions, not re-listens.
    dup = np.zeros(len(ts), dtype=bool)
    dup[1:] = (
        (user_codes[1:] == user_codes[:-1])
        & (ts[1:] == ts[:-1])
        & (rec_codes[1:] == rec_codes[:-1])
    )
    stats.duplicates_dropped += int(dup.sum())
    keep = ~dup
    user_codes, ts, rec_codes, arts = user_codes[keep], ts[keep], rec_codes[keep], arts[keep]

    sess = assign_sessions(user_codes, ts, gap_s, min_tracks)
    keep = sess >= 0
    stats.short_session_listens_dropped += int((~keep).sum())
    user_codes, ts, rec_codes, arts, sess = (
        user_codes[keep],
        ts[keep],
        rec_codes[keep],
        arts[keep],
        sess[keep],
    )
    if len(ts) == 0:
        return

    first = np.flatnonzero(np.r_[True, sess[1:] != sess[:-1]])
    starts = ts[first]
    session_users = user_codes[first]
    session_ids = np.asarray(
        [
            session_id(str(user_values[u]), int(s))
            for u, s in zip(session_users, starts, strict=True)
        ],
        dtype=object,
    )
    session_months = starts.astype("datetime64[s]").astype("datetime64[M]")
    row_months = session_months[sess]

    stats.listens_kept += len(ts)
    stats.sessions += len(first)
    stats.users += len(np.unique(session_users))

    for month in np.unique(session_months):
        rows = row_months == month
        year, mon = str(month).split("-")
        part_dir = sessions_dir / f"year={year}" / f"month={mon}"
        part_dir.mkdir(parents=True, exist_ok=True)
        part = pa.Table.from_arrays(
            [
                pa.array(user_values[user_codes[rows]], pa.string()),
                pa.array(session_ids[sess[rows]], pa.string()),
                pa.array(ts[rows] * 1000, pa.timestamp("ms", tz="UTC")),
                pa.array(rec_values[rec_codes[rows]], pa.string()),
                pa.array(arts[rows], pa.string()),
            ],
            schema=SESSIONS_SCHEMA,
        )
        pq.write_table(part, part_dir / f"part-{bucket:04d}.parquet")
        stats.files += 1

    rec_unique, rec_counts = np.unique(rec_codes, return_counts=True)
    rec_names = rec_values[rec_unique]
    first_digit = np.asarray([int(str(r)[0], 16) for r in rec_names])
    for digit in np.unique(first_digit):
        rows = first_digit == digit
        recordings.write(
            int(digit),
            pa.Table.from_arrays(
                [pa.array(rec_names[rows], pa.string()), pa.array(rec_counts[rows], pa.int64())],
                schema=COUNTS_SCHEMA,
            ),
        )

    known = np.asarray([a for a in arts if a is not None], dtype=object)
    if len(known):
        art_values, art_counts = np.unique(known, return_counts=True)
        artist_counts.update(dict(zip(map(str, art_values), map(int, art_counts), strict=True)))


def _total_recordings(recordings: _SpillWriter, buckets: list[int], out: Path) -> int:
    unique = 0
    with pq.ParquetWriter(out, COUNTS_SCHEMA) as writer:
        for bucket in buckets:
            table = pq.read_table(recordings.path(bucket))
            names, inverse = np.unique(_obj(table.column("recording_mbid")), return_inverse=True)
            counts = np.asarray(table.column("listens").to_numpy(), dtype=np.int64)
            totals = np.bincount(inverse, weights=counts).astype(np.int64)
            writer.write_table(
                pa.Table.from_arrays(
                    [pa.array(names, pa.string()), pa.array(totals, pa.int64())],
                    schema=COUNTS_SCHEMA,
                )
            )
            unique += len(names)
    return unique


def build_sessions(
    listens: Iterable[Listen],
    out_dir: Path,
    *,
    user_key: bytes,
    buckets: int = 256,
    buffer_rows: int = 5_000,
    gap_s: int = SESSION_GAP_S,
    min_tracks: int = MIN_SESSION_TRACKS,
) -> SessionStats:
    """Sessionise `listens` (any order) into Parquet under `out_dir`. See module docs."""
    sessions_dir = out_dir / "sessions"
    if sessions_dir.exists() and any(sessions_dir.iterdir()):
        raise FileExistsError(f"{sessions_dir} is not empty")
    spill_dir = out_dir / "_spill"
    shutil.rmtree(spill_dir, ignore_errors=True)
    hasher = UserHasher(user_key, buckets)
    stats = SessionStats()

    try:
        spill = _SpillWriter(spill_dir / "listens", SPILL_SCHEMA, buckets, buffer_rows)
        for listen in listens:
            user_hash, bucket = hasher(listen.user)
            spill.add(bucket, (user_hash, listen.ts, listen.recording_mbid, listen.artist_mbid))
        listen_buckets = spill.close()

        recordings = _SpillWriter(spill_dir / "recordings", COUNTS_SCHEMA, _RECORDING_BUCKETS, 1)
        artist_counts: Counter[str] = Counter()
        sessions_dir.mkdir(parents=True, exist_ok=True)
        for bucket in listen_buckets:
            table = pq.read_table(spill.path(bucket))
            _sessionise_bucket(
                table, bucket, sessions_dir, recordings, artist_counts, stats, gap_s, min_tracks
            )
            spill.path(bucket).unlink()
        stats.unique_recordings = _total_recordings(
            recordings, recordings.close(), out_dir / "recording_counts.parquet"
        )

        ranked = artist_counts.most_common()
        stats.unique_artists = len(ranked)
        pq.write_table(
            pa.Table.from_arrays(
                [
                    pa.array([a for a, _ in ranked], pa.string()),
                    pa.array([c for _, c in ranked], pa.int64()),
                ],
                schema=ARTIST_COUNTS_SCHEMA,
            ),
            out_dir / "artist_counts.parquet",
        )
    finally:
        shutil.rmtree(spill_dir, ignore_errors=True)
    return stats
