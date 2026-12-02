"""The compact copy of the spark sessions: what goes to R2 (the full ones stay on this Mac).

The full sessions (`spark.py`) hold one row per listen with four long IDs on every row,
~65 GB for the whole dump. The model only needs which songs each session played, in
order, so the compact copy keeps exactly that, with each song as a small number:

    compact/
    ├── recordings.parquet   id (int32), recording_mbid, artist_mbid, listens
    │                        id 0 is the most-listened song; one row per song
    ├── sessions/year=YYYY/month=MM/part-NNNNN.parquet
    │                        user (int32), start (timestamp[s]), tracks (list<int32>)
    │                        one row per session, tracks in play order
    └── report.json

Users are numbered 0, 1, 2, ... in the order first met (no hash is kept); a session's
`start` is its first listen. Dropped from the full copy: each listen's own timestamp and
the per-listen artist (the song's artist is in recordings.parquet: the first one seen).

Built in two passes over the sessions so memory stays bounded (~3 GB at 50M songs):
the song list with counts, then each sessions file on its own. IDs are handled as
fixed-width bytes in numpy (no Python object per listen). Every listen and session of
the pieces done is checked to be in the copy.
"""

import json
import shutil
from collections.abc import Callable, Collection, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from kwamz_pipeline.listenbrainz.spark import done_pieces
from kwamz_pipeline.r2 import Uploader, upload_tree

R2_PREFIX = "listenbrainz/compact"
# R2 storage is free up to 10 GB a month: never upload a copy that would go past it.
MAX_UPLOAD_BYTES = 9_500_000_000

RECORDINGS_SCHEMA = pa.schema(
    [
        pa.field("id", pa.int32(), nullable=False),
        pa.field("recording_mbid", pa.string(), nullable=False),
        pa.field("artist_mbid", pa.string()),
        pa.field("listens", pa.int64(), nullable=False),
    ]
)
COMPACT_SESSIONS_SCHEMA = pa.schema(
    [
        pa.field("user", pa.int32(), nullable=False),
        pa.field("start", pa.timestamp("s", tz="UTC"), nullable=False),
        pa.field("tracks", pa.list_(pa.field("item", pa.int32(), nullable=False)), nullable=False),
    ]
)

_NIL = "00000000-0000-0000-0000-000000000000"  # stands in for a missing artist
_HEX = np.r_[0:8, 9:13, 14:18, 19:23, 24:36]  # the 32 hex digits of a 36-char UUID
_MERGE_EVERY = 20_000_000  # per-file song counts are folded into the totals this often
_WRITE_ROWS = 1_000_000
# Song ids are mostly small (numbered by popularity), so splitting their bytes before
# zstd shrinks them ~25%; starts are sorted, so deltas. Measured on real sessions:
# 77% of plain zstd, about 2 bytes a listen.
_SESSION_ENCODING = {"tracks.list.element": "BYTE_STREAM_SPLIT", "start": "DELTA_BINARY_PACKED"}


class TooBig(Exception):
    """The compact copy would not fit in R2's free 10 GB."""


@dataclass(frozen=True, slots=True)
class CompactReport:
    pieces_done: int
    files: int
    sessions: int
    listens: int
    recordings: int
    users: int
    bytes: int
    r2_prefix: str | None

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


# --- fixed-width IDs ------------------------------------------------------------


def _fixed(column: pa.ChunkedArray | pa.Array, width: int) -> np.ndarray:
    """A string column whose values all have `width` bytes, as an (n, width) uint8 view."""
    array = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    if array.null_count:
        raise ValueError("unexpected missing value")
    buffers = array.buffers()
    offsets = np.frombuffer(buffers[1], dtype=np.int32)[
        array.offset : array.offset + len(array) + 1
    ]
    if len(array) and not (np.diff(offsets) == width).all():
        raise ValueError(f"expected every value to be {width} characters")
    data = np.frombuffer(buffers[2], dtype=np.uint8)
    return (
        data[offsets[0] : offsets[-1]].reshape(-1, width)
        if len(array)
        else np.empty((0, width), np.uint8)
    )


def uuid_keys(column: pa.ChunkedArray | pa.Array) -> np.ndarray:
    """UUID strings as 32-byte hex keys (dashes dropped; `S32`, sortable). Missing -> nil."""
    array = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    if array.null_count:
        array = array.fill_null(_NIL)
    hexes = np.ascontiguousarray(_fixed(array, 36)[:, _HEX])
    return hexes.view("S32").ravel()


def uuid_strings(keys: np.ndarray, *, nil_is_missing: bool = True) -> pa.StringArray:
    """The inverse of `uuid_keys`, built straight into an Arrow buffer. The nil UUID comes
    back as null unless `nil_is_missing=False` (the real data has a few listens of a song
    whose MBID *is* the nil UUID: those stay as they are)."""
    n = len(keys)
    chars = np.full((n, 36), ord("-"), dtype=np.uint8)
    chars[:, _HEX] = keys.view(np.uint8).reshape(n, 32)
    offsets = np.arange(0, 36 * (n + 1), 36, dtype=np.int32)
    valid = keys != _NIL.replace("-", "").encode() if nil_is_missing else np.ones(n, bool)
    mask = None if valid.all() else pa.py_buffer(np.packbits(valid, bitorder="little"))
    return pa.StringArray.from_buffers(
        n, pa.py_buffer(offsets), pa.py_buffer(chars.tobytes()), mask, int((~valid).sum())
    )


# --- pass 1: songs --------------------------------------------------------------


def _session_files(out_dir: Path, done: Collection[int]) -> list[Path]:
    """The sessions files of the pieces done (not one still being written)."""
    names = {f"part-{index:05d}" for index in done}
    paths = (out_dir / "sessions").glob("year=*/month=*/part-*.parquet")
    return sorted(p for p in paths if p.stem in names)


def _merge(
    keys: list[np.ndarray], artists: list[np.ndarray], counts: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fold per-file (song, artist, count) triples into one, keeping the first artist."""
    all_keys = np.concatenate(keys)
    unique, first, inverse = np.unique(all_keys, return_index=True, return_inverse=True)
    totals = np.bincount(inverse, weights=np.concatenate(counts), minlength=len(unique))
    return unique, np.concatenate(artists)[first], totals.astype(np.int64)


def song_totals(files: list[Path]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every song in `files` (sorted keys), its first artist and its listen count."""
    keys: list[np.ndarray] = [np.empty(0, "S32")]
    artists: list[np.ndarray] = [np.empty(0, "S32")]
    counts: list[np.ndarray] = [np.empty(0, np.int64)]
    pending = 0
    for path in files:
        table = pq.read_table(path, columns=["recording_mbid", "artist_mbid"])
        recs = uuid_keys(table.column("recording_mbid"))
        arts = uuid_keys(table.column("artist_mbid"))
        unique, first, per_song = np.unique(recs, return_index=True, return_counts=True)
        keys.append(unique)
        artists.append(arts[first])
        counts.append(per_song.astype(np.int64))
        pending += len(unique)
        if pending >= _MERGE_EVERY:
            merged = _merge(keys, artists, counts)
            keys, artists, counts = [merged[0]], [merged[1]], [merged[2]]
            pending = 0
    return _merge(keys, artists, counts)


def write_recordings(
    path: Path, keys: np.ndarray, artists: np.ndarray, listens: np.ndarray
) -> np.ndarray:
    """Number the songs by listens (most first) and write them. Returns each sorted key's id."""
    order = np.lexsort((keys, -listens))  # most listened first; ties by MBID
    ids = np.empty(len(keys), dtype=np.int32)
    ids[order] = np.arange(len(keys), dtype=np.int32)
    with pq.ParquetWriter(path, RECORDINGS_SCHEMA, compression="zstd") as writer:
        for start in range(0, len(order), _WRITE_ROWS):
            chunk = order[start : start + _WRITE_ROWS]
            writer.write_table(
                pa.table(
                    [
                        pa.array(np.arange(start, start + len(chunk), dtype=np.int32)),
                        uuid_strings(keys[chunk], nil_is_missing=False),
                        uuid_strings(artists[chunk]),
                        pa.array(listens[chunk]),
                    ],
                    schema=RECORDINGS_SCHEMA,
                )
            )
    return ids


# --- pass 2: sessions -----------------------------------------------------------


def compact_file(
    path: Path, keys: np.ndarray, ids: np.ndarray, users: dict[bytes, int]
) -> tuple[pa.Table, int]:
    """One full sessions file as compact sessions (sorted by start). Returns it and its
    listen count. `users` numbers each user hash the first time it's met."""
    table = pq.read_table(path, columns=["user_hash", "session_id", "ts", "recording_mbid"])
    n = table.num_rows
    recs = uuid_keys(table.column("recording_mbid"))
    where = np.searchsorted(keys, recs)
    if n and (where.max() >= len(keys) or not (keys[where] == recs).all()):
        raise ValueError(f"{path}: a song missing from the song list")
    tracks = ids[where]
    ts = table.column("ts").combine_chunks().cast(pa.int64()).to_numpy()
    session_ids = _fixed(table.column("session_id"), 16).view("S16").ravel()
    sessions, session_of = np.unique(session_ids, return_inverse=True)
    # Each session's start (its first listen), then every listen ordered by
    # (session start, session, time): sessions come out by start, songs in play order.
    start_of = np.full(len(sessions), np.iinfo(np.int64).max)
    np.minimum.at(start_of, session_of, ts)
    order = np.lexsort((ts, session_of, start_of[session_of]))
    grouped = session_of[order]
    bounds = np.flatnonzero(np.r_[True, grouped[1:] != grouped[:-1]]) if n else np.empty(0, int)
    firsts = order[bounds]
    hashes = _fixed(table.column("user_hash"), 32).view("S32").ravel()[firsts]
    user_ids = np.fromiter(
        (users.setdefault(h, len(users)) for h in hashes.tolist()), np.int32, len(hashes)
    )
    compact = pa.table(
        [
            pa.array(user_ids),
            pa.array(ts[firsts] // 1000, type=pa.int64()).cast(pa.timestamp("s", tz="UTC")),
            pa.ListArray.from_arrays(
                pa.array(np.r_[bounds, n].astype(np.int32)),
                pa.array(tracks[order], type=pa.int32()),
            ),
        ],
        schema=COMPACT_SESSIONS_SCHEMA,
    )
    assert len(sessions) == compact.num_rows
    return compact, n


# --- the whole copy -------------------------------------------------------------


def build(
    out_dir: Path,
    *,
    uploader: Uploader | None,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
    progress: Callable[[str], None] | None = None,
) -> CompactReport:
    """Write `out_dir/compact/` from the sessions of the pieces done; upload it if asked.

    The full sessions are only read, never changed. Raises ValueError if the copy is
    missing a listen or session the pieces report, TooBig before uploading a copy larger
    than `max_upload_bytes`.
    """
    done = done_pieces(out_dir)
    if not done:
        raise RuntimeError(f"no pieces done yet in {out_dir}")
    files = _session_files(out_dir, done)
    tmp = out_dir / ".compact-tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "sessions").mkdir(parents=True)

    keys, artists, listens = song_totals(files)
    if progress:
        progress(f"{len(keys):,} songs")
    ids = write_recordings(tmp / "recordings.parquet", keys, artists, listens)

    users: dict[bytes, int] = {}
    sessions = total = 0
    for i, path in enumerate(files, 1):
        table, n = compact_file(path, keys, ids, users)
        dest = tmp / path.relative_to(out_dir)
        dest.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            table,
            dest,
            compression="zstd",
            compression_level=9,
            use_dictionary=False,
            column_encoding=_SESSION_ENCODING,
        )
        sessions += table.num_rows
        total += n
        if progress and i % 200 == 0:
            progress(f"{i}/{len(files)} files")

    expected_listens = sum(s.listens_kept for s in done.values())
    expected_sessions = sum(s.sessions for s in done.values())
    if (total, sessions) != (expected_listens, expected_sessions) or int(listens.sum()) != total:
        raise ValueError(
            f"compact copy has {total:,} listens in {sessions:,} sessions; the pieces "
            f"report {expected_listens:,} in {expected_sessions:,}"
        )
    size = sum(p.stat().st_size for p in tmp.rglob("*.parquet"))
    report = CompactReport(
        pieces_done=len(done),
        files=len(files),
        sessions=sessions,
        listens=total,
        recordings=len(keys),
        users=len(users),
        bytes=size,
        r2_prefix=R2_PREFIX if uploader is not None else None,
    )
    (tmp / "report.json").write_text(report.to_json() + "\n")
    final = out_dir / "compact"
    shutil.rmtree(final, ignore_errors=True)  # an older copy, rebuilt above
    tmp.replace(final)
    if uploader is not None:
        if size > max_upload_bytes:
            raise TooBig(
                f"compact copy is {size / 1e9:.1f} GB, over {max_upload_bytes / 1e9:.1f} GB"
            )
        upload_tree(uploader, final, R2_PREFIX)
    return report


def read_sessions(out_dir: Path) -> Iterator[list[int]]:
    """Each compact session's songs, in play order (for checks and training)."""
    for path in sorted((out_dir / "compact" / "sessions").glob("year=*/month=*/part-*.parquet")):
        yield from pq.read_table(path, columns=["tracks"]).column("tracks").to_pylist()
