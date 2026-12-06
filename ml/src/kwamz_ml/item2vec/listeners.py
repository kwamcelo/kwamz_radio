"""Distinct listeners per model song, from the compact ListenBrainz sessions.

A song played by one or two people can look "lesser-known and close to the seed" from
noise alone (one person's habits). The re-ranker uses this count as a trust floor for its
discovery bonus. `write_listeners` adds it to a built index as listeners.parquet:

    listeners (int32)   row i = item i: how many users played it, null if not in the
                        sessions; metadata: the item count and model version it
                        was made for

Counts are per vocabulary key (raw recording MBID), like `listens`: a merged recording
and its successor each keep their own listeners, not the union of both.

The compact sessions (`kwamz_pipeline.listenbrainz.compact`) hold the same listens the
model was trained on, with users numbered. Each file's distinct (song, user) pairs are
spread over bucket files on disk by song, then each bucket is de-duplicated on its own,
so memory stays at one sessions file plus one bucket. The bucket files take ~8 bytes
per distinct (song, user) pair per sessions file (several GB for the whole dump), in the
system temp folder or `work`, and are deleted as they are read.
"""

import json
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.compute as _pc
import pyarrow.parquet as pq

from kwamz_core.song_index import ITEMS_FILE, LISTENERS_FILE, META_FILE, listener_table

# pyarrow.compute's functions are generated at import time: pyright can't see them.
pc: Any = _pc

DEFAULT_COMPACT = Path("data/listenbrainz/spark/compact")
DEFAULT_BUCKETS = 64

type Counts = npt.NDArray[np.int32]


def count_listeners(
    compact: Path,
    *,
    buckets: int = DEFAULT_BUCKETS,
    work: Path | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[pa.ChunkedArray, Counts]:
    """Each compact song's recording MBID and its distinct users (by compact id)."""
    recordings = pq.read_table(compact / "recordings.parquet", columns=["id", "recording_mbid"])
    ids = recordings["id"].to_numpy()
    size = int(ids.max()) + 1 if len(ids) else 0
    files = sorted((compact / "sessions").glob("year=*/month=*/part-*.parquet"))
    counts = np.zeros(size, dtype=np.int32)
    with tempfile.TemporaryDirectory(dir=work, prefix="listeners-") as tmp:
        parts = [Path(tmp) / f"{b:04d}.bin" for b in range(buckets)]
        for done, path in enumerate(files, 1):
            _spread(pq.read_table(path, columns=["user", "tracks"]), parts)
            if progress:
                progress(done, len(files))
        for part in parts:
            if part.exists():
                pairs = np.unique(np.fromfile(part, dtype=np.int64))
                counts += np.bincount(pairs >> 32, minlength=size).astype(np.int32)
                part.unlink()
    return recordings["recording_mbid"], counts[ids]


def _spread(table: pa.Table, parts: list[Path]) -> None:
    """Append this file's distinct (song << 32 | user) pairs to each song's bucket."""
    tracks = table["tracks"].combine_chunks()
    if len(tracks) == 0:
        return
    lengths = pc.list_value_length(tracks).to_numpy(zero_copy_only=False)
    songs = pc.list_flatten(tracks).to_numpy().astype(np.int64)
    users = np.repeat(table["user"].to_numpy().astype(np.int64), lengths)
    pairs = np.unique((songs << 32) | users)
    bucket = (pairs >> 32) % len(parts)
    order = np.argsort(bucket, kind="stable")
    bounds = np.searchsorted(bucket[order], np.arange(len(parts) + 1))
    for b, part in enumerate(parts):
        chunk = pairs[order[bounds[b] : bounds[b + 1]]]
        if len(chunk):
            with part.open("ab") as f:
                chunk.tofile(f)


def write_listeners(
    folder: Path,
    compact: Path,
    *,
    buckets: int = DEFAULT_BUCKETS,
    work: Path | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[int, int]:
    """Add listeners.parquet to an index folder. Returns (songs, songs found in the
    sessions)."""
    mbids, counts = count_listeners(compact, buckets=buckets, work=work, progress=progress)
    keys = pq.read_table(folder / ITEMS_FILE, columns=["key"])["key"]
    at = pc.index_in(keys, value_set=mbids.combine_chunks())
    found = pc.is_valid(at).to_numpy(zero_copy_only=False)
    listeners = np.zeros(len(keys), dtype=np.int32)
    listeners[found] = counts[pc.fill_null(at, 0).to_numpy()[found]]
    version = json.loads((folder / META_FILE).read_text())["version"]
    table = listener_table(listeners, found, version)
    pq.write_table(table, folder / LISTENERS_FILE, compression="zstd")
    return len(keys), int(found.sum())
