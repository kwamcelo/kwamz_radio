"""Build the local song index (`kwamz_core.song_index`) for a trained model.

For every song in the model's vocabulary:
1. MusicBrainz data from the extracted core dump (`kwamz_pipeline.musicbrainz`): the
   current MBID (following merges), title, artist, length and every ISRC.
2. Apple Music by ISRC, 25 ISRCs per request. Answers are cached in a SQLite file per
   storefront, so a stopped run resumes where it was and a new model only asks for new
   ISRCs. Of the Apple songs an ISRC returns (compilations repeat a song), the one
   closest to the recording's length is kept.

Songs without an ISRC in MusicBrainz, or not on Apple, stay in the index (they can be
radio seeds and still shape fallbacks) but are never offered as neighbours.

3. A hash of every normalised title (names.parquet), so a seed with no MBID, Apple ID or
   ISRC match can be found by title + artist. `write_names` adds it to an index built
   before it existed, from items.parquet alone.
"""

import json
import logging
import shutil
import sqlite3
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as _pc
import pyarrow.parquet as pq

from kwamz_core.apple import ISRC_FILTER_LIMIT, AppleMusicUnavailable
from kwamz_core.song_index import (
    ISRCS_FILE,
    ISRCS_SCHEMA,
    ITEMS_FILE,
    ITEMS_SCHEMA,
    META_FILE,
    NAMES_FILE,
    VECTORS_FILE,
    name_table,
)
from kwamz_core.songs import AppleSong
from kwamz_ml.item2vec.train import TrainedModel

# pyarrow.compute's functions are generated at import time: pyright can't see them.
pc: Any = _pc

log = logging.getLogger(__name__)

DEFAULT_INDEX_DIR = Path("data/item2vec-index")
DEFAULT_WORKERS = 6
# Apple returns every album a song is on; a few distinct lengths are enough to choose from.
KEEP_PER_ISRC = 3
RETRIES = 8
# Apple answers these for an ISRC it can't parse: that ISRC is a miss, not an outage.
BAD_REQUEST = frozenset({400, 404})

type FetchIsrcs = Callable[[Sequence[str]], list[AppleSong]]
type Progress = Callable[[str], None]


@dataclass(frozen=True)
class IndexReport:
    version: str
    storefront: str
    songs: int
    with_mbid: int
    with_isrc: int
    playable: int
    listens: int
    playable_listens: int
    isrcs_fetched: int

    def summary(self) -> str:
        def pct(a: int, b: int) -> str:
            return f"{100 * a / b:.1f}%" if b else "-"

        return (
            f"{self.version} ({self.storefront}): {self.songs:,} songs, "
            f"{self.with_isrc:,} with an ISRC, {self.playable:,} playable "
            f"({pct(self.playable, self.songs)} of songs, "
            f"{pct(self.playable_listens, self.listens)} of listens)"
        )


# --- Apple cache --------------------------------------------------------------------


class IsrcCache:
    """isrc -> the Apple songs it found (possibly none), in SQLite."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.execute(
            "create table if not exists apple_isrc (isrc text primary key, songs text not null)"
        )

    def known(self) -> set[str]:
        return {r[0] for r in self._db.execute("select isrc from apple_isrc")}

    def put(self, found: dict[str, list[AppleSong]]) -> None:
        rows = [
            (isrc, json.dumps([_compact(s) for s in _distinct_lengths(songs)]))
            for isrc, songs in found.items()
        ]
        with self._db:
            self._db.executemany("insert or replace into apple_isrc values (?, ?)", rows)

    def ordered(self) -> Iterator[tuple[str, list[AppleSong]]]:
        for isrc, songs in self._db.execute("select isrc, songs from apple_isrc order by isrc"):
            yield isrc, [_expand(s, isrc) for s in json.loads(songs)]

    def close(self) -> None:
        self._db.close()


def _distinct_lengths(songs: list[AppleSong]) -> list[AppleSong]:
    seen: set[int | None] = set()
    kept: list[AppleSong] = []
    for s in songs:
        if s.duration_ms not in seen and len(kept) < KEEP_PER_ISRC:
            seen.add(s.duration_ms)
            kept.append(s)
    return kept


def _compact(s: AppleSong) -> list[object]:
    return [s.apple_id, s.title, s.artist, s.duration_ms, s.genres]


def _expand(v: list[object], isrc: str) -> AppleSong:
    apple_id, title, artist, duration_ms, genres = v
    return AppleSong(
        apple_id=str(apple_id), title=str(title), artist=str(artist), isrc=isrc,
        duration_ms=duration_ms if isinstance(duration_ms, int) else None,
        genres=[str(g) for g in genres] if isinstance(genres, list) else [],
    )  # fmt: skip


def fetch_batch(
    fetch: FetchIsrcs, isrcs: Sequence[str], sleep: Callable[[float], None] = time.sleep
) -> dict[str, list[AppleSong]]:
    """One request's worth of ISRCs, retried with backoff while Apple is busy or down. An
    ISRC Apple refuses is split out and recorded as a miss."""
    for attempt in range(RETRIES):
        try:
            songs = fetch(isrcs)
        except AppleMusicUnavailable as exc:
            if exc.status in BAD_REQUEST:
                if len(isrcs) == 1:
                    return {isrcs[0]: []}
                half = len(isrcs) // 2
                return fetch_batch(fetch, isrcs[:half], sleep) | fetch_batch(
                    fetch, isrcs[half:], sleep
                )
            if attempt == RETRIES - 1:
                raise
            sleep(min(2.0**attempt, 60.0))
            continue
        found: dict[str, list[AppleSong]] = {i: [] for i in isrcs}
        for s in songs:
            if s.isrc and s.isrc.upper() in found:
                found[s.isrc.upper()].append(s)
        return found
    raise AssertionError("unreachable")


def fetch_missing(
    cache: IsrcCache,
    isrcs: Sequence[str],
    fetch: FetchIsrcs,
    *,
    workers: int = DEFAULT_WORKERS,
    progress: Progress = lambda _: None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Ask Apple for every ISRC not cached yet. Returns how many were fetched."""
    known = cache.known()
    todo = [i for i in dict.fromkeys(isrcs) if i not in known]
    del known
    batches = [todo[i : i + ISRC_FILTER_LIMIT] for i in range(0, len(todo), ISRC_FILTER_LIMIT)]
    progress(f"{len(todo):,} ISRCs to ask Apple about ({len(batches):,} requests)")
    started, done = time.monotonic(), 0
    with ThreadPoolExecutor(workers) as pool:
        queue = iter(batches)
        running: set[Future[dict[str, list[AppleSong]]]] = set()
        for batch in queue:
            running.add(pool.submit(fetch_batch, fetch, batch, sleep))
            if len(running) >= workers * 2:
                break
        while running:
            finished, running = wait(running, return_when=FIRST_COMPLETED)
            for f in finished:
                cache.put(f.result())
                done += 1
                if done % 2000 == 0 or done == len(batches):
                    rate = done / max(time.monotonic() - started, 1e-9)
                    left = (len(batches) - done) / max(rate, 1e-9)
                    progress(
                        f"{done:,}/{len(batches):,} requests, {rate:.1f}/s,"
                        f" ~{left / 3600:.1f} h left"
                    )
                if (nxt := next(queue, None)) is not None:
                    running.add(pool.submit(fetch_batch, fetch, nxt, sleep))
    return len(todo)


# --- assembling ---------------------------------------------------------------------


def _vocabulary(model: TrainedModel) -> pa.Table:
    kv = model.vectors
    counts = np.asarray(kv.expandos["count"], dtype=np.int64)
    return pa.table(
        {
            "key": pa.array([str(k) for k in kv.index_to_key], pa.string()),
            "row": pa.array(np.arange(len(kv), dtype=np.int64)),
            "listens": pa.array(counts),
        }
    )


def _musicbrainz(vocab: pa.Table, mb_dir: Path) -> tuple[pa.Table, pa.Table]:
    """(items in row order with MusicBrainz columns, (isrc, row) pairs)."""
    redirects = pq.read_table(mb_dir / "redirects.parquet").rename_columns(["key", "current"])
    joined = vocab.join(redirects, "key", join_type="left outer")
    joined = joined.set_column(
        joined.schema.get_field_index("current"),
        "current",
        pc.coalesce(joined["current"], joined["key"]),
    )
    recordings = pq.read_table(mb_dir / "recordings.parquet").rename_columns(
        ["current", "mb_title", "mb_artist", "artist_mbid", "length_ms"]
    )
    joined = joined.join(recordings, "current", join_type="left outer").sort_by("row")
    known = pc.is_valid(joined["mb_title"])
    items = joined.set_column(
        joined.schema.get_field_index("current"),
        "mbid",
        pc.if_else(known, joined["current"], pa.scalar(None, pa.string())),
    )
    isrcs = pq.read_table(mb_dir / "isrcs.parquet").rename_columns(["mbid", "isrc"])
    pairs = (
        items.select(["mbid", "row"])
        .filter(known)
        .join(isrcs, "mbid", join_type="inner")
        .select(["isrc", "row"])
        .sort_by([("isrc", "ascending"), ("row", "ascending")])
    )
    return items, pairs


def _choose_apple(
    items: pa.Table, pairs: pa.Table, cache: IsrcCache
) -> tuple[list[AppleSong | None], list[str | None]]:
    """Per row: the Apple song closest to the recording's length over all its ISRCs."""
    n = items.num_rows
    lengths = items["length_ms"].to_pylist()
    best: list[AppleSong | None] = [None] * n
    best_gap: list[int] = [1 << 62] * n
    pair_isrc = pairs["isrc"].to_pylist()
    pair_row = pairs["row"].to_pylist()
    at = 0
    for isrc, songs in cache.ordered():
        while at < len(pair_isrc) and pair_isrc[at] < isrc:
            at += 1
        while at < len(pair_isrc) and pair_isrc[at] == isrc:
            row = pair_row[at]
            target = lengths[row]
            for s in songs:
                gap = abs(s.duration_ms - target) if s.duration_ms and target else 0
                if gap < best_gap[row]:
                    best[row], best_gap[row] = s, gap
            at += 1
    return best, [s.isrc if s else None for s in best]


def _write_names(titles: pa.ChunkedArray, folder: Path) -> int:
    hashed = name_table(t for chunk in titles.chunks for t in chunk.to_pylist())
    pq.write_table(hashed, folder / NAMES_FILE, compression="zstd")
    return len(titles)


def write_names(folder: Path) -> int:
    """Add names.parquet to an existing index folder. Returns how many titles."""
    titles = pq.read_table(folder / ITEMS_FILE, columns=["title"])["title"]
    return _write_names(titles, folder)


def build_index(
    model: TrainedModel,
    mb_dir: Path,
    out_dir: Path,
    cache: IsrcCache,
    fetch: FetchIsrcs,
    *,
    storefront: str,
    workers: int = DEFAULT_WORKERS,
    progress: Progress = lambda _: None,
    sleep: Callable[[float], None] = time.sleep,
) -> IndexReport:
    """Write `out_dir/<model version>/` (replacing it only once complete)."""
    vocab = _vocabulary(model)
    items, pairs = _musicbrainz(vocab, mb_dir)
    progress(
        f"{items.num_rows:,} songs: {pc.sum(pc.is_valid(items['mbid'])).as_py():,} known to"
        f" MusicBrainz, {pc.count_distinct(pairs['row']).as_py():,} with an ISRC"
    )
    fetched = fetch_missing(
        cache, pairs["isrc"].to_pylist(), fetch, workers=workers, progress=progress, sleep=sleep
    )
    apple, isrc = _choose_apple(items, pairs, cache)

    def pick[T](attr: str, fallback: list[T]) -> list[T]:
        return [getattr(a, attr) if a else f for a, f in zip(apple, fallback, strict=True)]

    table = pa.table(
        {
            "key": items["key"],
            "mbid": items["mbid"],
            "listens": items["listens"],
            "title": pick("title", items["mb_title"].to_pylist()),
            "artist": pick("artist", items["mb_artist"].to_pylist()),
            "artist_mbid": items["artist_mbid"],
            "isrc": isrc,
            "apple_id": [a.apple_id if a else None for a in apple],
            "duration_ms": pick("duration_ms", items["length_ms"].to_pylist()),
            "genres": [a.genres if a else [] for a in apple],
        },
        schema=ITEMS_SCHEMA,
    )

    final = out_dir / model.version
    work = out_dir / f".{model.version}.tmp"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    np.save(work / VECTORS_FILE, np.asarray(model.vectors.vectors, dtype=np.float32))
    pq.write_table(table, work / ITEMS_FILE, compression="zstd")
    pq.write_table(
        pa.table(
            {"isrc": pairs["isrc"], "row": pc.cast(pairs["row"], pa.int32())}, schema=ISRCS_SCHEMA
        ),
        work / ISRCS_FILE,
        compression="zstd",
    )
    _write_names(table["title"], work)
    playable = pc.is_valid(table["apple_id"])
    report = IndexReport(
        version=model.version,
        storefront=storefront,
        songs=table.num_rows,
        with_mbid=pc.sum(pc.is_valid(table["mbid"])).as_py() or 0,
        with_isrc=pc.count_distinct(pairs["row"]).as_py() or 0,
        playable=pc.sum(playable).as_py() or 0,
        listens=pc.sum(table["listens"]).as_py() or 0,
        playable_listens=pc.sum(pc.filter(table["listens"], playable)).as_py() or 0,
        isrcs_fetched=fetched,
    )
    meta = asdict(report) | {"built_at": datetime.now(UTC).isoformat(), "model": model.meta}
    (work / META_FILE).write_text(json.dumps(meta, indent=2) + "\n")
    shutil.rmtree(final, ignore_errors=True)
    work.rename(final)
    return report
