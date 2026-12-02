"""Sessionise the ListenBrainz *spark* dump a piece at a time, straight from the mirror.

The listens dump (`listenbrainz-listens-dump-*.tar.zst`) only carries what clients
submitted: artist and title text and an internal `recording_msid`. Almost no line has a
MusicBrainz recording MBID. The spark dump next to it (`listenbrainz-spark-dump-*.tar`)
holds the same listens already mapped to MBIDs by ListenBrainz, in an uncompressed tar of
Parquet files `N.parquet`. Together they are one stream of listens sorted by time, cut
into pieces of about 180 MB (~2 million listens; days to weeks each). Each piece can be
fetched with range requests on its own, processed and thrown away: the full ~263 GB
never sits on disk.

Per piece, newest first (so recent data is usable early):

    download → check columns, mapping rate and time order → keep listens with a
    recording MBID inside the window → add the listens held back from the newer piece
    → sort by (user, ts) → drop exact duplicates → split on gaps > 30 min → hold back
    each user's first session if it could continue in the older piece → drop sessions
    under 3 tracks → write sessions + counts → mark done

Holding back keeps a session that spans two pieces whole: its listens are only written
with the older piece. The oldest piece holds nothing back.

`finalize` totals the per-piece counts into `recording_counts.parquet` and
`artist_counts.parquet` (the same files `sessions` writes) and a `report.json`. It can
run before every piece is done; the report says how many are.

Everything here stays on this Mac; R2 gets the much smaller copy `compact.build` makes
from these sessions (it fits in R2's free 10 GB).

A run stays on one dump (`dump.json`): another dump cuts its pieces differently, so
progress can't carry over. If the dump leaves the mirror first, the run stops.

Output layout under `out_dir` (the same sessions schema as B1's `sessions` command):

    sessions/year=YYYY/month=MM/part-NNNNN.parquet  by session start month; NNNNN = piece
    counts/recordings/bucket=X/NNNNN.parquet         recording counts, X = 1st hex digit
    counts/artists/NNNNN.parquet                     artist counts
    carry/NNNNN.parquet                              listens held back for piece NNNNN-1
    pieces/NNNNN.json                                that piece's stats; marks it done
    recording_counts.parquet, artist_counts.parquet, report.json   (from `finalize`)
"""

import json
import logging
import re
import shutil
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from kwamz_pipeline.listenbrainz.dumps import (
    DUMP_DIRS,
    MIRROR,
    Fetch,
    download_range,
    httpx_fetch,
)
from kwamz_pipeline.listenbrainz.listens import Window
from kwamz_pipeline.listenbrainz.sessions import (
    ARTIST_COUNTS_SCHEMA,
    COUNTS_SCHEMA,
    MIN_SESSION_TRACKS,
    SESSION_GAP_S,
    SESSIONS_SCHEMA,
    UserHasher,
    assign_sessions,
    session_id,
)

log = logging.getLogger(__name__)

# The columns we read, with the types the real dump has. Anything else is a format change
# and stops the run before it can produce (or delete) anything.
REQUIRED_COLUMNS: dict[str, pa.DataType] = {
    "listened_at": pa.timestamp("ns"),
    "user_id": pa.int64(),
    "recording_mbid": pa.string(),
    "artist_credit_mbids": pa.list_(pa.string()),
}
# A piece this size or larger must have at least `min_mapped` of its listens mapped to a
# recording MBID; smaller pieces are too noisy to judge.
MIN_ROWS_TO_JUDGE = 10_000
DEFAULT_MIN_MAPPED = 0.5

_TAR_BLOCK = 512
_READ_AHEAD = 4 * _TAR_BLOCK
_PIECE = re.compile(r"(?:^|/)(\d+)\.parquet$")


class DumpFormatError(RuntimeError):
    """The dump doesn't look like what this code was written against: stop, change nothing."""


class DumpGone(RuntimeError):
    """The dump this run started on is no longer on the mirror (or another was asked for)."""


# --- finding the dump and its pieces ----------------------------------------


def latest_spark_url(client: httpx.Client, mirror: str = MIRROR) -> str:
    """URL of the spark archive in the newest full dump directory."""
    index_url = f"{mirror}/{DUMP_DIRS['full']}/"
    index = client.get(index_url)
    index.raise_for_status()
    dirs = re.findall(r'href="(listenbrainz-dump-(\d+)-\d{8}-\d{6}-full)/"', index.text)
    if not dirs:
        raise LookupError(f"no full dumps listed at {index_url}")
    newest = max(dirs, key=lambda d: int(d[1]))[0]
    dir_url = f"{index_url}{newest}/"
    listing = client.get(dir_url)
    listing.raise_for_status()
    files = re.findall(r'href="(listenbrainz-spark-dump-[^"/]+\.tar)"', listing.text)
    if not files:
        raise LookupError(f"no spark archive in {dir_url}")
    return dir_url + files[0]


def dump_name(url: str) -> str:
    return url.rsplit("/", 1)[-1].removesuffix(".tar")


@dataclass(frozen=True, slots=True)
class Piece:
    index: int  # N of N.parquet: in time order, oldest first
    offset: int  # where its bytes start in the tar
    size: int


def _octal(field_bytes: bytes) -> int:
    text = field_bytes.strip(b"\0 ")
    return int(text, 8) if text else 0


def _blocks(size: int) -> int:
    return (size + _TAR_BLOCK - 1) // _TAR_BLOCK * _TAR_BLOCK


def list_pieces(
    read: Callable[[int, int], bytes],
    *,
    offset: int = 0,
    found: list[Piece] | None = None,
    checkpoint: Callable[[int, list[Piece]], None] | None = None,
) -> list[Piece]:
    """Walk the tar headers with `read(offset, length)` and return its Parquet members.

    Only headers are fetched (a few KB per member). Handles the pax extended headers
    the dump uses for long names. `offset` and `found` resume an earlier walk, and
    `checkpoint(offset, found)` is called after each member so a walk can be resumed.
    """
    pieces: list[Piece] = list(found or [])
    long_name: str | None = None
    while True:
        header = read(offset, _TAR_BLOCK)
        if len(header) < _TAR_BLOCK or header == b"\0" * _TAR_BLOCK:
            break
        if header[257:262] != b"ustar":
            raise DumpFormatError(f"not a tar header at byte {offset}")
        size = _octal(header[124:136])
        kind = header[156:157]
        data_at = offset + _TAR_BLOCK
        if kind == b"x":  # pax header: may carry the member's real path
            pax = read(data_at, size).decode(errors="replace")
            match = re.search(r"\d+ path=([^\n]+)\n", pax)
            long_name = match.group(1) if match else None
            offset = data_at + _blocks(size)
            continue  # the member's own header follows: never checkpoint between them
        if kind in (b"0", b"\0"):
            prefix = header[345:500].rstrip(b"\0").decode()
            name = long_name or "/".join(
                p for p in (prefix, header[:100].rstrip(b"\0").decode()) if p
            )
            match = _PIECE.search(name)
            if match:
                pieces.append(Piece(int(match.group(1)), data_at, size))
        long_name = None
        offset = data_at + _blocks(size)
        if checkpoint:
            checkpoint(offset, pieces)
    return sorted(pieces, key=lambda p: p.index)


def load_manifest(client: httpx.Client, url: str, path: Path, *, retries: int = 8) -> list[Piece]:
    """The dump's Parquet members, cached in `path`.

    Walking the headers takes one request per member (tens of minutes on the slow
    mirror), so progress is saved to `<path>.partial` as it goes and a rerun continues
    from there; each request is retried on network errors.
    """
    if path.exists():
        doc = json.loads(path.read_text())
        if doc.get("url") == url:
            return [Piece(**p) for p in doc["pieces"]]

    partial = path.with_name(path.name + ".partial")
    offset, found = 0, list[Piece]()
    if partial.exists():
        doc = json.loads(partial.read_text())
        if doc.get("url") == url:
            offset, found = doc["offset"], [Piece(**p) for p in doc["pieces"]]

    # A member's header, its pax header and pax data sit in one run of bytes: fetch a few
    # KB at a time and answer the small reads from that, one request per member.
    block: list[object] = [-1, b""]

    def get(start: int, want: int) -> httpx.Response:
        attempt = 0
        while True:
            try:
                response = client.get(
                    url, headers={"Range": f"bytes={start}-{start + want - 1}"}, timeout=60
                )
                if response.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(
                        "mirror busy", request=response.request, response=response
                    )
                return response
            except httpx.HTTPError:
                if attempt == retries:
                    raise
                time.sleep(min(2**attempt, 60))
                attempt += 1

    def read(at: int, length: int) -> bytes:
        start, data = block
        assert isinstance(start, int) and isinstance(data, bytes)
        if start <= at and at + length <= start + len(data):
            return data[at - start : at - start + length]
        response = get(at, max(length, _READ_AHEAD))
        if response.status_code == 416:
            return b""
        response.raise_for_status()
        if response.status_code != 206:
            raise DumpFormatError("the mirror ignored a range request")
        block[:] = [at, response.content]
        return response.content[:length]

    path.parent.mkdir(parents=True, exist_ok=True)

    def checkpoint(at: int, pieces: list[Piece]) -> None:
        doc = {"url": url, "offset": at, "pieces": [asdict(p) for p in pieces]}
        tmp = partial.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc))
        tmp.replace(partial)

    pieces = list_pieces(read, offset=offset, found=found, checkpoint=checkpoint)
    if not pieces:
        raise DumpFormatError(f"no .parquet members in {url}")
    path.write_text(json.dumps({"url": url, "pieces": [asdict(p) for p in pieces]}))
    partial.unlink(missing_ok=True)
    return pieces


# --- one piece ------------------------------------------------------------------

CARRY_SCHEMA = pa.schema(
    [
        ("user_id", pa.int64()),
        ("ts", pa.int64()),
        ("recording_mbid", pa.string()),
        ("artist_mbid", pa.string()),
    ]
)


@dataclass(slots=True)
class PieceStats:
    piece: int
    dump: str
    min_ts: int  # unix seconds of the piece's own listens (all of them)
    max_ts: int
    rows: int = 0
    mapped: int = 0  # has a recording MBID
    outside_window: int = 0
    carried_in: int = 0  # listens held back by the newer piece, written here
    carried_out: int = 0  # listens held back for the older piece
    duplicates_dropped: int = 0
    short_session_listens_dropped: int = 0
    listens_kept: int = 0
    sessions: int = 0
    users: int = 0


def check_schema(schema: pa.Schema) -> None:
    for name, expected in REQUIRED_COLUMNS.items():
        index = schema.get_field_index(name)
        if index < 0:
            raise DumpFormatError(f"spark dump has no {name!r} column")
        actual = schema.field(index).type
        if not actual.equals(expected):
            raise DumpFormatError(f"spark dump column {name!r} is {actual}, expected {expected}")


def _first_artist(column: pa.ChunkedArray) -> pa.Array:
    """First MBID of each artist credit list; null for null or empty lists."""
    lists = column.combine_chunks()
    lengths = lists.value_lengths().fill_null(0).to_numpy(zero_copy_only=False)
    # Offsets index into the flattened values (which may start past 0 after a filter).
    offsets = lists.offsets.to_numpy()[:-1]
    has = lengths > 0
    if not has.any():
        return pa.nulls(len(lists), pa.string())
    return lists.values.take(pa.array(np.where(has, offsets, 0), mask=~has))


def _bool(array: pa.Array | pa.ChunkedArray) -> np.ndarray:
    return np.asarray(array.to_numpy(zero_copy_only=False), dtype=bool)


def read_piece(
    parquet: Path, window: Window, *, dump: str, piece: int, min_mapped: float
) -> tuple[pa.Table, PieceStats]:
    """The usable listens of one piece as a CARRY_SCHEMA table, plus its stats.

    Raises DumpFormatError if the columns, the share of mapped listens or the time order
    look wrong.
    """
    file = pq.ParquetFile(parquet)
    check_schema(file.schema_arrow)
    table = file.read(columns=list(REQUIRED_COLUMNS))
    rows = table.num_rows
    if rows == 0:
        raise DumpFormatError(f"piece {piece} of {dump} is empty")
    ns = np.asarray(table.column("listened_at").cast(pa.int64()).to_numpy(), dtype=np.int64)
    ts = ns // 1_000_000_000
    del ns
    if len(ts) > 1 and not bool((np.diff(ts) >= 0).all()):
        raise DumpFormatError(f"piece {piece} of {dump} isn't sorted by listen time")
    stats = PieceStats(piece=piece, dump=dump, min_ts=int(ts[0]), max_ts=int(ts[-1]), rows=rows)

    rec_col = table.column("recording_mbid")
    stats.mapped = rows - rec_col.null_count
    if rows >= MIN_ROWS_TO_JUDGE and stats.mapped / rows < min_mapped:
        raise DumpFormatError(
            f"only {stats.mapped / rows:.1%} of piece {piece}'s listens have a recording "
            f"MBID (expected at least {min_mapped:.0%}): the dump format may have changed"
        )
    in_window = (ts >= window.start_ts) & (ts < window.end_ts)
    has_rec = _bool(rec_col.is_valid())
    stats.outside_window = int((has_rec & ~in_window).sum())
    keep = has_rec & in_window
    mask = pa.array(keep)
    listens = pa.Table.from_arrays(
        [
            table.column("user_id").filter(mask).combine_chunks(),
            pa.array(ts[keep], pa.int64()),
            rec_col.filter(mask).combine_chunks(),
            _first_artist(table.column("artist_credit_mbids").filter(mask)),
        ],
        schema=CARRY_SCHEMA,
    )
    return listens, stats


def sessionise_piece(
    listens: pa.Table,
    carried: pa.Table | None,
    stats: PieceStats,
    out_dir: Path,
    hasher: UserHasher,
    *,
    hold_back: bool,
    gap_s: int = SESSION_GAP_S,
    min_tracks: int = MIN_SESSION_TRACKS,
) -> pa.Table:
    """Write the sessions and counts of `listens` (+ `carried`); returns the held-back
    listens (CARRY_SCHEMA) for the older piece. `hold_back=False` for the oldest piece."""
    if carried is not None and carried.num_rows:
        stats.carried_in = carried.num_rows
        listens = pa.concat_tables([listens, carried.cast(CARRY_SCHEMA)])
    users = np.asarray(listens.column("user_id").to_numpy(), dtype=np.int64)
    ts = np.asarray(listens.column("ts").to_numpy(), dtype=np.int64)
    recs = listens.column("recording_mbid").combine_chunks().dictionary_encode()
    arts = listens.column("artist_mbid").combine_chunks().dictionary_encode()
    rec_codes = np.asarray(recs.indices.to_numpy(zero_copy_only=False), dtype=np.int64)
    art_codes = np.asarray(arts.indices.fill_null(-1).to_numpy(), dtype=np.int64)

    order = np.lexsort((rec_codes, ts, users))
    users, ts, rec_codes, art_codes = users[order], ts[order], rec_codes[order], art_codes[order]

    # Exact duplicates (same user, time and recording) are re-submissions, not re-listens.
    dup = np.zeros(len(ts), dtype=bool)
    dup[1:] = (users[1:] == users[:-1]) & (ts[1:] == ts[:-1]) & (rec_codes[1:] == rec_codes[:-1])
    stats.duplicates_dropped = int(dup.sum())
    keep = ~dup
    users, ts, rec_codes, art_codes = users[keep], ts[keep], rec_codes[keep], art_codes[keep]

    # Every session, short ones included: a short first session may grow in the older piece.
    raw = assign_sessions(users, ts, gap_s, min_tracks=1)
    held = np.zeros(len(ts), dtype=bool)
    if hold_back and len(ts):
        first = np.flatnonzero(np.r_[True, raw[1:] != raw[:-1]])
        user_first = np.r_[True, users[first][1:] != users[first][:-1]]  # each user's 1st
        reaches_back = ts[first] - gap_s <= stats.min_ts  # could follow the older piece
        held_sessions = raw[first][user_first & reaches_back]
        held = np.isin(raw, held_sessions)
    carry = _carry_table(users[held], ts[held], recs, rec_codes[held], arts, art_codes[held])
    stats.carried_out = carry.num_rows

    rest = ~held
    users, ts, rec_codes, art_codes = users[rest], ts[rest], rec_codes[rest], art_codes[rest]
    sess = assign_sessions(users, ts, gap_s, min_tracks)
    kept = sess >= 0
    stats.short_session_listens_dropped = int((~kept).sum())
    users, ts, rec_codes, art_codes, sess = (
        users[kept],
        ts[kept],
        rec_codes[kept],
        art_codes[kept],
        sess[kept],
    )
    stats.listens_kept = len(ts)

    name = f"{stats.piece:05d}.parquet"
    for stale in out_dir.glob(f"sessions/*/*/part-{name}"):
        stale.unlink()  # a rerun of this piece replaces it
    if len(ts):
        unique_users, user_codes = np.unique(users, return_inverse=True)
        hashes = np.asarray([hasher(f"id:{u}")[0] for u in unique_users], dtype=object)
        first = np.flatnonzero(np.r_[True, sess[1:] != sess[:-1]])
        starts = ts[first]
        ids = np.asarray(
            [
                session_id(str(hashes[u]), int(start))
                for u, start in zip(user_codes[first], starts, strict=True)
            ],
            dtype=object,
        )
        stats.sessions = len(first)
        stats.users = len(np.unique(user_codes[first]))
        row_months = starts.astype("datetime64[s]").astype("datetime64[M]")[sess]
        for month in np.unique(row_months):
            rows = row_months == month
            year, mon = str(month).split("-")
            path = out_dir / "sessions" / f"year={year}" / f"month={mon}" / f"part-{name}"
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(
                pa.Table.from_arrays(
                    [
                        pa.array(hashes[user_codes[rows]], pa.string()),
                        pa.array(ids[sess[rows]], pa.string()),
                        pa.array(ts[rows] * 1000, pa.timestamp("ms", tz="UTC")),
                        _take(recs.dictionary, rec_codes[rows]),
                        _take(arts.dictionary, art_codes[rows]),
                    ],
                    schema=SESSIONS_SCHEMA,
                ),
                path,
                compression="zstd",
            )
    _write_counts(out_dir, name, recs.dictionary, rec_codes, arts.dictionary, art_codes)
    return carry


def _take(values: pa.Array, codes: np.ndarray) -> pa.Array:
    """values[codes], with null where a code is -1."""
    missing = codes < 0
    if not len(values):
        return pa.nulls(len(codes), pa.string())
    return values.take(pa.array(np.where(missing, 0, codes), mask=missing))


def _carry_table(
    users: np.ndarray,
    ts: np.ndarray,
    recs: pa.DictionaryArray,
    rec_codes: np.ndarray,
    arts: pa.DictionaryArray,
    art_codes: np.ndarray,
) -> pa.Table:
    return pa.Table.from_arrays(
        [
            pa.array(users, pa.int64()),
            pa.array(ts, pa.int64()),
            _take(recs.dictionary, rec_codes),
            _take(arts.dictionary, art_codes),
        ],
        schema=CARRY_SCHEMA,
    )


def _write_counts(
    out_dir: Path,
    name: str,
    rec_values: pa.Array,
    rec_codes: np.ndarray,
    art_values: pa.Array,
    art_codes: np.ndarray,
) -> None:
    rec_dir = out_dir / "counts" / "recordings"
    for stale in rec_dir.glob(f"bucket=*/{name}"):
        stale.unlink()
    rec_unique, rec_counts = np.unique(rec_codes, return_counts=True)
    names = _take(rec_values, rec_unique)
    first = np.asarray([n[0] for n in names.to_pylist()], dtype=object)
    for digit in "0123456789abcdef":
        rows = np.flatnonzero(first == digit) if len(first) else np.empty(0, np.int64)
        if not len(rows):
            continue
        bucket = rec_dir / f"bucket={digit}"
        bucket.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.Table.from_arrays(
                [names.take(pa.array(rows)), pa.array(rec_counts[rows], pa.int64())],
                schema=COUNTS_SCHEMA,
            ),
            bucket / name,
        )
    known = art_codes[art_codes >= 0]
    art_unique, art_counts = np.unique(known, return_counts=True)
    art_path = out_dir / "counts" / "artists" / name
    art_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_arrays(
            [_take(art_values, art_unique), pa.array(art_counts, pa.int64())],
            schema=ARTIST_COUNTS_SCHEMA,
        ),
        art_path,
    )


# --- the whole run --------------------------------------------------------------


def done_pieces(out_dir: Path) -> dict[int, PieceStats]:
    done: dict[int, PieceStats] = {}
    for path in sorted((out_dir / "pieces").glob("*.json")):
        stats = PieceStats(**json.loads(path.read_text()))
        done[stats.piece] = stats
    return done


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def _carry_path(out_dir: Path, piece: int) -> Path:
    return out_dir / "carry" / f"{piece:05d}.parquet"


def pieces_total(out_dir: Path) -> int | None:
    """How many pieces the run's dump has, from its saved manifest (None before that)."""
    url = pinned_url(out_dir)
    manifest = out_dir / "manifests" / f"{dump_name(url)}.json" if url else None
    if manifest is None or not manifest.exists():
        return None
    return len(json.loads(manifest.read_text())["pieces"])


def pinned_url(out_dir: Path) -> str | None:
    path = out_dir / "dump.json"
    return json.loads(path.read_text())["url"] if path.exists() else None


def _pin(out_dir: Path, url: str) -> None:
    pinned = pinned_url(out_dir)
    if pinned is None:
        _atomic_write(out_dir / "dump.json", json.dumps({"url": url}))
    elif pinned != url:
        raise DumpGone(
            f"{out_dir} is a run of {pinned}; another dump cuts its pieces differently, "
            "so it can't continue there (start a new --out for it)"
        )


@dataclass(slots=True)
class RunResult:
    processed: list[int] = field(default_factory=lambda: list[int]())
    total: int = 0


def run(
    client: httpx.Client,
    url: str,
    out_dir: Path,
    window: Window,
    *,
    user_key: bytes,
    connections: int = 4,
    min_mapped: float = DEFAULT_MIN_MAPPED,
    limit: int | None = None,
    progress: Callable[[str], None] | None = None,
    fetch: Fetch | None = None,
) -> RunResult:
    """Process every piece of the spark dump at `url` not done yet, newest first.

    Resumable: a piece counts as done once `pieces/NNNNN.json` exists (written last,
    after its files and its carry). Pieces are downloaded with `fetch` (default: over
    `client`; the CLI uses curl, which the mirror serves much faster) and deleted once
    processed; the sessions and counts are kept.
    """
    fetch = fetch or httpx_fetch(client)
    _pin(out_dir, url)
    dump = dump_name(url)
    try:
        pieces = load_manifest(client, url, out_dir / "manifests" / f"{dump}.json")
    except httpx.HTTPStatusError as error:
        if error.response.status_code == 404:
            raise DumpGone(f"{url} is no longer on the mirror") from error
        raise
    done = done_pieces(out_dir)
    hasher = UserHasher(user_key, buckets=1)
    result = RunResult(total=len(pieces))
    oldest = min(p.index for p in pieces)
    by_index = {p.index: p for p in pieces}
    newest_first = sorted(by_index, reverse=True)
    for index in newest_first:
        if index in done:
            continue
        newer = index + 1 if index + 1 in by_index else None
        if newer is not None and newer not in done:
            continue  # strictly newest first: the newer piece's carry comes first
        if limit is not None and len(result.processed) >= limit:
            break
        piece = by_index[index]
        with tempfile.TemporaryDirectory(dir=out_dir, prefix=".piece-") as tmp:
            local = Path(tmp) / f"{index}.parquet"
            try:
                download_range(
                    fetch,
                    url,
                    piece.offset,
                    piece.offset + piece.size,
                    local,
                    connections=connections,
                )
            except FileNotFoundError as error:
                raise DumpGone(f"{url} is no longer on the mirror") from error
            listens, stats = read_piece(
                local, window, dump=dump, piece=index, min_mapped=min_mapped
            )
        if newer is not None and stats.max_ts > done[newer].min_ts:
            raise DumpFormatError(
                f"piece {index} ends after piece {newer} starts: pieces aren't in time order"
            )
        carry_in = _carry_path(out_dir, newer) if newer is not None else None
        carried = pq.read_table(carry_in) if carry_in and carry_in.exists() else None
        carry = sessionise_piece(
            listens, carried, stats, out_dir, hasher, hold_back=index != oldest
        )
        if index != oldest:
            path = _carry_path(out_dir, index)
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(carry, path)
        _atomic_write(out_dir / "pieces" / f"{index:05d}.json", json.dumps(asdict(stats)))
        if carry_in is not None:
            carry_in.unlink(missing_ok=True)  # merged into this piece
        done[index] = stats
        result.processed.append(index)
        if progress:
            day = np.datetime64(stats.min_ts, "s").astype("datetime64[D]")
            progress(
                f"piece {index} (from {day}): {stats.listens_kept:,} listens in "
                f"{stats.sessions:,} sessions ({len(done)}/{len(pieces)} pieces done)"
            )
    return result


# --- totals ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SparkReport:
    dump: str | None
    window_start: str
    window_end: str
    pieces_done: int
    pieces_total: int | None
    first_listen: str | None  # of the pieces done
    last_listen: str | None
    rows: int
    mapped: int
    outside_window: int
    duplicates_dropped: int
    short_session_listens_dropped: int
    listens_kept: int
    listens_held_back: int  # waiting for the next older piece
    sessions: int
    unique_recordings: int
    unique_artists: int
    output_bytes: int

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def finalize(
    out_dir: Path,
    window: Window,
    *,
    pieces_total: int | None = None,
) -> SparkReport:
    """Total the counts of every piece done so far and write the report (all local: R2
    gets the compact copy, `compact.build`)."""
    done = done_pieces(out_dir)
    if not done:
        raise RuntimeError(f"no pieces done yet in {out_dir}")
    names = {f"{i:05d}" for i in done}

    rec_out = out_dir / "recording_counts.parquet"
    tmp = rec_out.with_suffix(".tmp")
    unique_recordings = 0
    with pq.ParquetWriter(tmp, COUNTS_SCHEMA) as writer:
        for digit in "0123456789abcdef":
            bucket = out_dir / "counts" / "recordings" / f"bucket={digit}"
            files = [p for p in sorted(bucket.glob("*.parquet")) if p.stem in names]
            if not files:
                continue
            table = pa.concat_tables(pq.read_table(p, schema=COUNTS_SCHEMA) for p in files)
            totals = (
                table.group_by("recording_mbid")
                .aggregate([("listens", "sum")])
                .rename_columns(["recording_mbid", "listens"])
            )
            writer.write_table(totals.cast(COUNTS_SCHEMA))
            unique_recordings += totals.num_rows
    tmp.replace(rec_out)

    art_files = [
        p for p in sorted((out_dir / "counts" / "artists").glob("*.parquet")) if p.stem in names
    ]
    artists = pa.concat_tables(pq.read_table(p, schema=ARTIST_COUNTS_SCHEMA) for p in art_files)
    art_totals = (
        artists.group_by("artist_mbid")
        .aggregate([("listens", "sum")])
        .rename_columns(["artist_mbid", "listens"])
        .sort_by([("listens", "descending"), ("artist_mbid", "ascending")])
    )
    pq.write_table(art_totals.cast(ARTIST_COUNTS_SCHEMA), out_dir / "artist_counts.parquet")

    stats = list(done.values())
    oldest_done = min(done)
    held = done[oldest_done].carried_out
    report = SparkReport(
        dump=dump_name(url) if (url := pinned_url(out_dir)) else None,
        window_start=window.start.isoformat(),
        window_end=window.end.isoformat(),
        pieces_done=len(done),
        pieces_total=pieces_total,
        first_listen=_iso(min(s.min_ts for s in stats)),
        last_listen=_iso(max(s.max_ts for s in stats)),
        rows=sum(s.rows for s in stats),
        mapped=sum(s.mapped for s in stats),
        outside_window=sum(s.outside_window for s in stats),
        duplicates_dropped=sum(s.duplicates_dropped for s in stats),
        short_session_listens_dropped=sum(s.short_session_listens_dropped for s in stats),
        listens_kept=sum(s.listens_kept for s in stats),
        listens_held_back=held,
        sessions=sum(s.sessions for s in stats),
        unique_recordings=unique_recordings,
        unique_artists=art_totals.num_rows,
        output_bytes=sum(p.stat().st_size for p in (out_dir / "sessions").rglob("*.parquet")),
    )
    (out_dir / "report.json").write_text(report.to_json() + "\n")
    return report


def _iso(ts: int) -> str:
    return str(np.datetime64(ts, "s")) + "Z"


def clear_temp(out_dir: Path) -> None:
    """Remove half-downloaded pieces left by an interrupted run."""
    for tmp in out_dir.glob(".piece-*"):
        shutil.rmtree(tmp, ignore_errors=True)
