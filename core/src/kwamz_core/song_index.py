"""The local song index: every item2vec song's vector plus what's needed to play it.

Supabase's free tier can't hold millions of embeddings or song rows, so the API searches
a folder on disk instead (written by `python -m kwamz_ml.item2vec index`):

    index.json       version (the model's), storefront, counts
    vectors.npy      float32 [songs x 64], row i = item i (the model's vocabulary order)
    items.parquet    one row per model song: its vocabulary key, MusicBrainz data and,
                     when matched by ISRC, the Apple Music song (ITEMS_SCHEMA)
    isrcs.parquet    isrc -> row, every ISRC MusicBrainz lists for a model song
    names.parquet    title hash -> row, to find a seed by title + artist (optional:
                     `python -m kwamz_ml.item2vec names <folder>` adds it to an index)
    listeners.parquet  row i = how many ListenBrainz users played item i (optional:
                     `python -m kwamz_ml.item2vec listeners <folder>` adds it)

Only songs with an Apple ID are returned as neighbours. Loaded with `unmatched=True`, it
also finds the nearest songs without one (for an Apple search by artist + title at radio
time). Nothing here touches the database: a song gets a `songs` row only when a radio
picks it (see the generator).
"""

import hashlib
import json
import logging
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.compute as _pc
import pyarrow.parquet as pq

from kwamz_core.resolver import normalize
from kwamz_core.titles import INSTRUMENTAL, LIVE

# pyarrow.compute's functions are generated at import time: pyright can't see them.
pc: Any = _pc

META_FILE = "index.json"
VECTORS_FILE = "vectors.npy"
ITEMS_FILE = "items.parquet"
ISRCS_FILE = "isrcs.parquet"
NAMES_FILE = "names.parquet"
NAMES_ITEMS_KEY = "items"  # names.parquet metadata: the item count it was made from
LISTENERS_FILE = "listeners.parquet"  # same item-count metadata as names.parquet
LISTENERS_VERSION_KEY = "version"  # listeners.parquet metadata: the index's model version

log = logging.getLogger(__name__)

ITEMS_SCHEMA = pa.schema(
    [
        pa.field("key", pa.string(), nullable=False),  # the model's vocabulary key
        pa.field("mbid", pa.string()),  # current MusicBrainz MBID (after merges)
        pa.field("listens", pa.int64(), nullable=False),  # training count
        pa.field("title", pa.string()),  # Apple's spelling when matched, else MusicBrainz's
        pa.field("artist", pa.string()),
        pa.field("artist_mbid", pa.string()),
        pa.field("isrc", pa.string()),  # the ISRC the Apple song was found by
        pa.field("apple_id", pa.string()),
        pa.field("duration_ms", pa.int32()),
        pa.field("genres", pa.list_(pa.string())),
    ]
)
ISRCS_SCHEMA = pa.schema(
    [pa.field("isrc", pa.string(), nullable=False), pa.field("row", pa.int32(), nullable=False)]
)
NAMES_SCHEMA = pa.schema(
    [pa.field("title", pa.int64(), nullable=False), pa.field("row", pa.int32(), nullable=False)]
)
# Distinct users who played each item; null for an item not found in the sessions.
LISTENERS_SCHEMA = pa.schema([pa.field("listeners", pa.int32())])

# Rows read from disk at a time when building the unmatched songs' vectors.
CHUNK_ROWS = 1_000_000
# Rows converted to float32 at a time when scoring them.
MATMUL_ROWS = 65_536

type Vector = npt.NDArray[np.float32]
type Rows = npt.NDArray[np.int64]


@dataclass(frozen=True)
class IndexItem:
    row: int
    key: str
    mbid: str | None
    listens: int
    title: str | None
    artist: str | None
    artist_mbid: str | None
    isrc: str | None
    apple_id: str | None
    duration_ms: int | None
    genres: list[str]
    listeners: int | None = None  # distinct users; None without listeners.parquet


def _unit_rows(matrix: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32, copy=False)


def _hash(normalised: str) -> int:
    digest = hashlib.blake2b(normalised.encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=True)


def name_table(titles: Iterable[str | None]) -> pa.Table:
    """(title hash, row), sorted by hash: what names.parquet holds, plus how many items
    it was made from (to spot a stale file). Titles that normalise to nothing ("?",
    "!!!!!!!", "=") are left out: they can't be told apart by name."""
    hashes: list[int] = []
    rows: list[int] = []
    count = 0
    for row, title in enumerate(titles):
        count += 1
        if normalised := normalize(title or ""):
            hashes.append(_hash(normalised))
            rows.append(row)
    keys = np.asarray(hashes, dtype=np.int64)
    order = np.argsort(keys, kind="stable")
    table = pa.table(
        {"title": keys[order], "row": np.asarray(rows, dtype=np.int32)[order]},
        schema=NAMES_SCHEMA,
    )
    return table.replace_schema_metadata({NAMES_ITEMS_KEY: str(count)})


def listener_table(
    listeners: npt.NDArray[np.int32], known: npt.NDArray[np.bool_], version: str
) -> pa.Table:
    """What listeners.parquet holds: one count per item, null where not `known`, plus
    the item count and the index's model version it was made for (to spot a stale file)."""
    column = pa.array(listeners, pa.int32(), mask=~known)
    table = pa.table({"listeners": column}, schema=LISTENERS_SCHEMA)
    return table.replace_schema_metadata(
        {NAMES_ITEMS_KEY: str(len(listeners)), LISTENERS_VERSION_KEY: version}
    )


def _made_from(
    table: pa.Table, items: int, name: str, what: str, version: str | None = None
) -> bool:
    """Whether an optional file was made from this many items (and, when given, for this
    model version); else it's stale and a warning says so."""
    meta = table.schema.metadata or {}
    made_from = meta.get(NAMES_ITEMS_KEY.encode(), b"").decode(errors="replace")
    made_for = meta.get(LISTENERS_VERSION_KEY.encode(), b"").decode(errors="replace")
    stale = None
    if made_from != str(items):
        stale = f"was made from {made_from or 'unknown'} items, not {items}"
    elif version is not None and made_for != version:
        stale = f"was made for model {made_for or 'unknown'}, not {version}"
    if stale is None:
        return True
    log.warning("%s %s (rerun `item2vec %s`): %s", name, stale, name.split(".")[0], what)
    return False


def _read_optional(path: Path, schema: pa.Schema) -> pa.Table | None:
    if not path.exists():
        return None
    # Reading with a schema drops the file's metadata: keep it.
    return pq.read_table(path, schema=schema).replace_schema_metadata(pq.read_schema(path).metadata)


def has_current_listeners(folder: Path) -> bool:
    """Whether an index folder has a listeners.parquet made for it, checked from file
    metadata only (no loading): what `SongIndex.has_listeners` will say once loaded."""
    path = folder / LISTENERS_FILE
    if not path.exists():
        return False
    version = json.loads((folder / META_FILE).read_text())["version"]
    items = pq.read_metadata(folder / ITEMS_FILE).num_rows
    header = pq.read_schema(path).empty_table()
    return _made_from(header, items, LISTENERS_FILE, "no song's listeners are known", version)


# Credit separators: "A & B", "A, B", "A; B", "A x B", "A feat. B", "A with B".
_CREDIT_SPLIT = re.compile(r"\s*(?:[&,;]|\s[x×]\s|\b(?:feat\.?|ft\.?|featuring|with)\s)\s*", re.I)


def credit_parts(artist: str | None) -> list[str]:
    """The names in a credit as written: "Odeal feat. WSTRN" -> ["Odeal", "WSTRN"]."""
    return [p for part in _CREDIT_SPLIT.split(artist or "") if (p := part.strip())]


def credited_names(artist: str | None) -> frozenset[str]:
    """The normalised artist names in a credit: "Odeal & WSTRN" -> {"odeal", "wstrn"}."""
    return frozenset(n for part in credit_parts(artist) if (n := normalize(part)))


def _same_artists(a: frozenset[str], b: frozenset[str]) -> bool:
    return bool(a) and (a <= b or b <= a)


class NameTable:
    """Model songs by title + artist: names.parquet (sorted title hashes -> rows, ~140 MB
    for 11 M songs) plus the items' title and artist columns to confirm a hit.

    A names.parquet made from another item count is stale and ignored with a warning:
    then `available` is False and nothing is found by name."""

    def __init__(self, names: pa.Table | None, items: pa.Table) -> None:
        self._items = items.select(["title", "artist"])
        self._names: tuple[npt.NDArray[np.int64], npt.NDArray[np.int32]] | None = None
        if names is not None and _made_from(
            names, items.num_rows, NAMES_FILE, "songs won't be found by name"
        ):
            self._names = (names["title"].to_numpy(), names["row"].to_numpy())

    @classmethod
    def load(cls, folder: Path, items: pa.Table | None = None) -> "NameTable":
        """From an index folder; `items` (with title and artist) when already read."""
        if items is None:
            items = pq.read_table(folder / ITEMS_FILE, columns=["title", "artist"])
        return cls(_read_optional(folder / NAMES_FILE, NAMES_SCHEMA), items)

    @property
    def available(self) -> bool:
        return self._names is not None

    def rows(self, title: str, artist: str) -> Rows:
        """Every row with this title (normalised as the song resolver does) and an artist
        credit naming the same artists, or all of one's among the other's ("A" and
        "A & B", never "X" and "STS x RJD2"). Empty for a title that normalises to
        nothing, or when names.parquet is missing or stale."""
        wanted = normalize(title)
        artists = credited_names(artist)
        if self._names is None or not wanted or not artists:
            return np.empty(0, dtype=np.int64)
        hashes, rows = self._names
        key = _hash(wanted)
        start = np.searchsorted(hashes, key, side="left")
        end = np.searchsorted(hashes, key, side="right")
        candidates = rows[start:end].astype(np.int64)
        if len(candidates) == 0:
            return candidates
        taken = self._items.take(pa.array(candidates))
        keep = [
            row
            for row, t, a in zip(
                candidates.tolist(),
                taken["title"].to_pylist(),
                taken["artist"].to_pylist(),
                strict=True,
            )
            if normalize(t or "") == wanted and _same_artists(credited_names(a), artists)
        ]
        return np.asarray(sorted(keep), dtype=np.int64)


class SongIndex:
    """Loaded once per process. Lookups scan Arrow columns (tens of milliseconds over
    millions of rows), which is fine at a few per radio and needs no extra memory.

    `unmatched=True` also keeps the unit vectors of every song without an Apple ID but
    with a title and artist, in float16 (~1.1 GB for 8.5 M songs, a few seconds to load)."""

    def __init__(self, meta: dict[str, Any], vectors: npt.NDArray[np.float32], items: pa.Table,
                 isrcs: pa.Table, names: pa.Table | None = None, *,
                 listeners: pa.Table | None = None,
                 unmatched: bool = False) -> None:  # fmt: skip
        if len(vectors) != items.num_rows:
            raise ValueError(f"{len(vectors)} vectors for {items.num_rows} items")
        self.meta = meta
        self.version: str = meta["version"]
        self._vectors = vectors
        self._items = items
        self._isrcs = isrcs
        # Neighbours come only from playable songs: their unit vectors, kept in memory.
        self._playable: Rows = np.flatnonzero(
            pc.is_valid(items["apple_id"]).to_numpy(zero_copy_only=False)
        )
        self._unit = _unit_rows(np.asarray(vectors[self._playable], dtype=np.float32))
        self._artist_lower: pa.ChunkedArray | None = None
        self._titled: dict[str, Rows] = {}
        # Finds nothing for an index built before names.parquet.
        self._names = NameTable(names, items)
        # Distinct listeners per row (-1 = unknown), ~45 MB; None without the file.
        self._listeners: npt.NDArray[np.int32] | None = None
        if listeners is not None and _made_from(
            listeners, items.num_rows, LISTENERS_FILE, "no song's listeners are known",
            self.version,
        ):  # fmt: skip
            self._listeners = pc.fill_null(listeners["listeners"], -1).to_numpy()
        self._unmatched: Rows = np.empty(0, dtype=np.int64)
        self._unmatched_unit = np.empty((0, vectors.shape[1]), dtype=np.float16)
        if unmatched:
            self._load_unmatched()

    @classmethod
    def load(cls, folder: Path, *, unmatched: bool = False) -> "SongIndex":
        meta = json.loads((folder / META_FILE).read_text())
        vectors = np.load(folder / VECTORS_FILE, mmap_mode="r")
        items = pq.read_table(folder / ITEMS_FILE, schema=ITEMS_SCHEMA)
        isrcs = pq.read_table(folder / ISRCS_FILE, schema=ISRCS_SCHEMA)
        names = _read_optional(folder / NAMES_FILE, NAMES_SCHEMA)
        listeners = _read_optional(folder / LISTENERS_FILE, LISTENERS_SCHEMA)
        return cls(meta, vectors, items, isrcs, names, listeners=listeners, unmatched=unmatched)

    def _load_unmatched(self) -> None:
        def valid(column: str) -> npt.NDArray[np.bool_]:
            return pc.is_valid(self._items[column]).to_numpy(zero_copy_only=False)

        self._unmatched = np.flatnonzero(~valid("apple_id") & valid("title") & valid("artist"))
        unit = np.empty((len(self._unmatched), self._vectors.shape[1]), dtype=np.float16)
        for start in range(0, len(self._unmatched), CHUNK_ROWS):
            rows = self._unmatched[start : start + CHUNK_ROWS]
            unit[start : start + len(rows)] = _unit_rows(
                np.asarray(self._vectors[rows], dtype=np.float32)
            )
        self._unmatched_unit = unit

    def __len__(self) -> int:
        return self._items.num_rows

    @property
    def has_listeners(self) -> bool:
        """Whether each song's distinct listeners are known (a current listeners.parquet)."""
        return self._listeners is not None

    @property
    def playable(self) -> int:
        return len(self._playable)

    # --- finding songs ---------------------------------------------------------------

    def _first(self, column: pa.ChunkedArray, value: str) -> int | None:
        at = pc.index(column, value).as_py()
        return None if at is None or at < 0 else int(at)

    def row_for(
        self, *, mbid: str | None = None, apple_id: str | None = None, isrc: str | None = None
    ) -> int | None:
        """The model song behind a `songs` row: by MBID (also a merged one), else the
        same Apple song, else any recording carrying its ISRC."""
        if mbid:
            for column in ("key", "mbid"):
                if (row := self._first(self._items[column], mbid)) is not None:
                    return row
        if apple_id and (row := self._first(self._items["apple_id"], apple_id)) is not None:
            return row
        if isrc:
            at = self._first(self._isrcs["isrc"], isrc.upper())
            if at is not None:
                return int(self._isrcs["row"][at].as_py())
        return None

    def rows_matching(
        self,
        *,
        apple_ids: Iterable[str] = (),
        mbids: Iterable[str] = (),
        isrcs: Iterable[str] = (),
    ) -> Rows:
        """Rows whose Apple ID, MBID or ISRC is among these (e.g. a user's banned songs)."""
        mask = np.zeros(len(self), dtype=bool)
        if isrcs := [i.upper() for i in isrcs]:
            hit = pc.is_in(self._isrcs["isrc"], value_set=pa.array(isrcs, pa.string()))
            rows = pc.filter(self._isrcs["row"], pc.fill_null(hit, False)).to_numpy()
            mask[rows.astype(np.int64)] = True
        if apple_ids := list(apple_ids):
            hit = pc.is_in(self._items["apple_id"], value_set=pa.array(apple_ids, pa.string()))
            mask |= pc.fill_null(hit, False).to_numpy(zero_copy_only=False)
        if mbids := list(mbids):
            values = pa.array(mbids, pa.string())
            for column in ("key", "mbid"):
                hit = pc.is_in(self._items[column], value_set=values)
                mask |= pc.fill_null(hit, False).to_numpy(zero_copy_only=False)
        return np.flatnonzero(mask)

    def rows_named(self, title: str, artist: str) -> Rows:
        """Every model song with this title and artists (`NameTable.rows`)."""
        return self._names.rows(title, artist)

    def artist_rows(self, *, artist_mbid: str | None = None, artist: str | None = None) -> Rows:
        """Every model song by this artist: by MBID when known, else by credited name."""
        if artist_mbid:
            hit = pc.equal(self._items["artist_mbid"], artist_mbid)
        elif artist:
            if self._artist_lower is None:
                self._artist_lower = pc.utf8_lower(self._items["artist"])
            hit = pc.equal(self._artist_lower, artist.lower())
        else:
            return np.empty(0, dtype=np.int64)
        return np.flatnonzero(pc.fill_null(hit, False).to_numpy(zero_copy_only=False))

    def artists_rows(self, artist_mbids: Iterable[str]) -> Rows:
        """Every model song whose (first credited) artist is one of these MBIDs."""
        wanted = pa.array(sorted(set(artist_mbids)), pa.string())
        if len(wanted) == 0:
            return np.empty(0, dtype=np.int64)
        hit = pc.is_in(self._items["artist_mbid"], value_set=wanted)
        return np.flatnonzero(pc.fill_null(hit, False).to_numpy(zero_copy_only=False))

    def instrumental_rows(self) -> Rows:
        """Every model song whose title marks it as an instrumental (`kwamz_core.titles`)."""
        return self._titled_rows(INSTRUMENTAL.pattern)

    def live_rows(self) -> Rows:
        """Every model song whose title marks it as a live version (`kwamz_core.titles`)."""
        return self._titled_rows(LIVE.pattern)

    def _titled_rows(self, pattern: str) -> Rows:
        """Rows whose title matches `pattern` (case ignored). Worked out on first use
        (under a second over millions of titles), then kept."""
        if pattern not in self._titled:
            hit = pc.match_substring_regex(self._items["title"], pattern, ignore_case=True)
            self._titled[pattern] = np.flatnonzero(
                pc.fill_null(hit, False).to_numpy(zero_copy_only=False)
            )
        return self._titled[pattern]

    def genre_rows(self, genres: Sequence[str]) -> Rows:
        """Playable songs sharing the most of these Apple genres with the seed (all of
        them equally: never ranked by popularity)."""
        if not genres:
            return np.empty(0, dtype=np.int64)
        column = self._items["genres"].combine_chunks()
        flat = pc.list_flatten(column)
        owner = pc.list_parent_indices(column).to_numpy()
        hit = pc.is_in(flat, value_set=pa.array(list(genres), pa.string()))
        shared = np.bincount(
            owner[pc.fill_null(hit, False).to_numpy(zero_copy_only=False)], minlength=len(self)
        )
        best = shared.max(initial=0)
        return np.flatnonzero(shared == best) if best > 0 else np.empty(0, dtype=np.int64)

    def items(self, rows: Sequence[int] | Rows) -> list[IndexItem]:
        at = np.asarray(rows, dtype=np.int64)
        taken = self._items.take(pa.array(at))
        if self._listeners is None:
            counts: list[int | None] = [None] * len(at)
        else:
            counts = [c if c >= 0 else None for c in self._listeners[at].tolist()]
        return [
            IndexItem(row=int(r), listeners=n, **d)
            for r, n, d in zip(rows, counts, taken.to_pylist(), strict=True)
        ]

    # --- vectors ---------------------------------------------------------------------

    def vector(self, row: int) -> Vector:
        return np.asarray(self._vectors[row], dtype=np.float32)

    def _positions(self, rows: Rows) -> tuple[Rows, npt.NDArray[np.bool_]]:
        """Where each row sits among the playable rows, and whether it is one."""
        if len(self._playable) == 0:
            return np.zeros(len(rows), dtype=np.int64), np.zeros(len(rows), dtype=bool)
        at = np.clip(np.searchsorted(self._playable, rows), 0, len(self._playable) - 1)
        return at, self._playable[at] == rows

    def mean_vector(self, rows: Rows) -> Vector | None:
        """The mean of these songs' unit vectors (playable ones from memory, others read
        from disk), or None for no rows."""
        if len(rows) == 0:
            return None
        rows = np.unique(rows)
        at, inside = self._positions(rows)
        parts = [self._unit[at[inside]]]
        if (~inside).any():
            parts.append(_unit_rows(np.asarray(self._vectors[rows[~inside]], dtype=np.float32)))
        stacked = np.concatenate(parts)
        return stacked.mean(axis=0).astype(np.float32)

    def nearest(
        self, vector: Vector, k: int, exclude: Rows | None = None, within: Rows | None = None
    ) -> list[tuple[int, float]]:
        """The k playable songs closest to `vector` (cosine), best first, as (row,
        similarity), never a row in `exclude`; with `within`, only rows in it."""
        norm = float(np.linalg.norm(vector))
        if norm == 0 or k <= 0 or len(self._playable) == 0:
            return []
        sims = self._unit @ (np.asarray(vector, dtype=np.float32) / norm)
        if within is not None:
            at, inside = self._positions(np.asarray(within, dtype=np.int64))
            allowed = np.zeros(len(sims), dtype=bool)
            allowed[at[inside]] = True
            sims[~allowed] = -np.inf
        if exclude is not None and len(exclude):
            at, inside = self._positions(np.asarray(exclude))
            sims[at[inside]] = -np.inf
        return _top(self._playable, sims, k)

    def nearest_unmatched(
        self, vector: Vector, k: int, exclude: Rows | None = None, within: Rows | None = None
    ) -> list[tuple[int, float]]:
        """Like `nearest`, among the songs without an Apple ID that have a title and
        artist to search Apple for. Empty unless loaded with `unmatched=True`."""
        norm = float(np.linalg.norm(vector))
        if norm == 0 or k <= 0 or len(self._unmatched) == 0:
            return []
        query = np.asarray(vector, dtype=np.float32) / norm
        sims = np.empty(len(self._unmatched), dtype=np.float32)
        # float16 -> float32 in small blocks that stay in the CPU cache (~10x faster
        # than one big conversion, and float16 matmul has no fast path in numpy).
        block = np.empty((MATMUL_ROWS, len(query)), dtype=np.float32)
        for start in range(0, len(sims), MATMUL_ROWS):
            chunk = self._unmatched_unit[start : start + MATMUL_ROWS]
            buf = block[: len(chunk)]
            buf[...] = chunk
            np.matmul(buf, query, out=sims[start : start + len(chunk)])
        if within is not None:
            within = np.asarray(within, dtype=np.int64)
            at = np.clip(np.searchsorted(self._unmatched, within), 0, len(self._unmatched) - 1)
            allowed = np.zeros(len(sims), dtype=bool)
            allowed[at[self._unmatched[at] == within]] = True
            sims[~allowed] = -np.inf
        if exclude is not None and len(exclude):
            sims[np.isin(self._unmatched, exclude)] = -np.inf
        return _top(self._unmatched, sims, k)


def _top(rows: Rows, sims: npt.NDArray[np.floating[Any]], k: int) -> list[tuple[int, float]]:
    """The k best (row, similarity) pairs, best first, skipping excluded (-inf) ones."""
    k = min(k, len(sims))
    if k <= 0:
        return []
    top = np.argpartition(-sims, k - 1)[:k]
    top = top[np.argsort(-sims[top], kind="stable")]
    return [(int(rows[i]), float(sims[i])) for i in top if np.isfinite(sims[i])]
