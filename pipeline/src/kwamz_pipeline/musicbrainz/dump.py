"""The MusicBrainz core dump (`mbdump.tar.bz2`, CC0) as three small Parquet tables.

Song matching at MusicBrainz's 1 request/second can't cover millions of recordings, but
the dump holds every recording's ISRCs locally. Only what matching needs is kept:

- `recordings.parquet`: mbid, title, artist (the credit as printed), artist_mbid (first
  credited artist), length_ms.
- `isrcs.parquet`: mbid, isrc (a recording can have several, an ISRC several recordings).
- `redirects.parquet`: old_mbid -> mbid, for recordings MusicBrainz merged. ListenBrainz
  listens (so item2vec's vocabulary) can carry the old one.

The dump's tables are PostgreSQL COPY text: tab-separated, no header, `\\N` for null and
backslash escapes. The archive is read once with the system `tar` (bzip2 is the slow
part: ~20 minutes for the 7 GB dump); only the needed tables are unpacked, into a
temporary folder that is removed afterwards.
"""

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as _pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

# pyarrow.compute's functions are generated at import time: pyright can't see them.
pc: Any = _pc

DUMP_URL = "https://data.metabrainz.org/pub/musicbrainz/data/fullexport"

# Column order of each table in the dump (admin/sql/CreateTables.sql). A table with a
# different number of columns stops the run rather than being misread.
COLUMNS: dict[str, list[str]] = {
    "recording": [
        "id", "gid", "name", "artist_credit", "length", "comment", "edits_pending",
        "last_updated", "video",
    ],
    "isrc": ["id", "recording", "isrc", "edits_pending", "created"],
    "artist_credit": [
        "id", "name", "artist_count", "ref_count", "created", "edits_pending", "gid",
    ],
    "artist_credit_name": ["artist_credit", "position", "artist", "name", "join_phrase"],
    "artist": [
        "id", "gid", "name", "sort_name", "begin_date_year", "begin_date_month",
        "begin_date_day", "end_date_year", "end_date_month", "end_date_day", "type", "area",
        "gender", "comment", "edits_pending", "last_updated", "ended", "begin_area",
        "end_area",
    ],
    "recording_gid_redirect": ["gid", "new_id", "created"],
}  # fmt: skip

RECORDINGS_SCHEMA = pa.schema(
    [
        pa.field("mbid", pa.string(), nullable=False),
        pa.field("title", pa.string(), nullable=False),
        pa.field("artist", pa.string(), nullable=False),
        pa.field("artist_mbid", pa.string()),
        pa.field("length_ms", pa.int32()),
    ]
)
ISRCS_SCHEMA = pa.schema(
    [pa.field("mbid", pa.string(), nullable=False), pa.field("isrc", pa.string(), nullable=False)]
)
REDIRECTS_SCHEMA = pa.schema(
    [
        pa.field("old_mbid", pa.string(), nullable=False),
        pa.field("mbid", pa.string(), nullable=False),
    ]
)


class DumpFormatError(Exception):
    """A table is missing or doesn't have the columns this code expects."""


@dataclass(frozen=True)
class ExtractReport:
    schema_sequence: int
    recordings: int
    isrcs: int
    recordings_with_isrc: int
    redirects: int


_ESCAPE = re.compile(r"\\(.)")
_ESCAPES = {"t": "\t", "n": "\n", "r": "\r", "\\": "\\"}


def unescape(column: pa.ChunkedArray | pa.Array) -> pa.Array:
    """Undo COPY text escapes (`\\t`, `\\n`, `\\r`, `\\\\`). Few values have any, so only
    those go through Python."""
    column = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    has = pc.fill_null(pc.match_substring(column, "\\"), False)
    if not pc.any(has).as_py():
        return column
    values = column.to_pylist()
    for i in pc.indices_nonzero(has).to_pylist():
        values[i] = _ESCAPE.sub(lambda m: _ESCAPES.get(m.group(1), m.group(1)), values[i])
    return pa.array(values, pa.string())


def read_table(
    path: Path, table: str, keep: list[str], columns: dict[str, list[str]] = COLUMNS
) -> pa.Table:
    """One dump table, only the `keep` columns, everything read as text."""
    names = columns[table]
    with path.open("rb") as f:
        first = f.readline().rstrip(b"\n")
    if first and first.count(b"\t") + 1 != len(names):
        raise DumpFormatError(
            f"{table}: {first.count(b'\t') + 1} columns in the dump, expected {len(names)}"
        )
    return pacsv.read_csv(
        path,
        read_options=pacsv.ReadOptions(column_names=names, block_size=64 << 20),
        parse_options=pacsv.ParseOptions(delimiter="\t", quote_char=False, escape_char=False),
        convert_options=pacsv.ConvertOptions(
            include_columns=keep,
            column_types={c: pa.string() for c in keep},
            null_values=["\\N"],
            strings_can_be_null=True,
        ),
    )


def _int(column: pa.ChunkedArray, kind: pa.DataType | None = None) -> pa.Array:
    return pc.cast(column, kind or pa.int64())


def unpack(archive: Path, into: Path) -> Path:
    """The needed tables of `archive` (and SCHEMA_SEQUENCE, at the archive's top level),
    unpacked into `into`; returns the folder holding the tables."""
    members = ["SCHEMA_SEQUENCE", *(f"mbdump/{t}" for t in COLUMNS)]
    result = subprocess.run(
        ["tar", "-xjf", str(archive), "-C", str(into), *members],
        capture_output=True,
        text=True,
    )
    tables = into / "mbdump"
    missing = [m for m in members if not (into / m).exists()]
    if result.returncode != 0 or missing:
        raise DumpFormatError(f"tar failed ({result.stderr.strip()}); missing: {missing}")
    return tables


def build(tables: Path, out_dir: Path) -> ExtractReport:
    """Write the three Parquet tables from unpacked dump tables."""
    out_dir.mkdir(parents=True, exist_ok=True)

    artists = read_table(tables / "artist", "artist", ["id", "gid"])
    credits = read_table(tables / "artist_credit", "artist_credit", ["id", "name"])
    first = read_table(
        tables / "artist_credit_name", "artist_credit_name", ["artist_credit", "position", "artist"]
    )
    first = first.filter(pc.equal(_int(first["position"]), 0))
    # credit id -> its first artist's MBID
    first_credit = _int(first["artist_credit"])
    first_artist = pc.take(
        artists["gid"], pc.index_in(_int(first["artist"]), value_set=_int(artists["id"]))
    )
    del artists, first

    recordings = read_table(
        tables / "recording", "recording", ["id", "gid", "name", "artist_credit", "length"]
    )
    rec_ids = _int(recordings["id"])
    rec_credit = _int(recordings["artist_credit"])
    at = pc.index_in(rec_credit, value_set=_int(credits["id"]))
    if pc.any(pc.is_null(at)).as_py():
        raise DumpFormatError("a recording's artist credit is missing from artist_credit")
    rec_mbid = recordings["gid"].combine_chunks()
    out = pa.table(
        {
            "mbid": rec_mbid,
            "title": unescape(recordings["name"]),
            "artist": unescape(pc.take(credits["name"], at)),
            "artist_mbid": pc.take(first_artist, pc.index_in(rec_credit, value_set=first_credit)),
            "length_ms": _int(recordings["length"], pa.int32()),
        },
        schema=RECORDINGS_SCHEMA,
    )
    del recordings, credits, first_credit, first_artist
    pq.write_table(out, out_dir / "recordings.parquet", compression="zstd")
    n_recordings = out.num_rows
    del out

    isrcs = read_table(tables / "isrc", "isrc", ["recording", "isrc"])
    at = pc.index_in(_int(isrcs["recording"]), value_set=rec_ids)
    known = pc.is_valid(at)
    isrc_table = pa.table(
        {
            "mbid": pc.take(rec_mbid, pc.filter(at, known)),
            "isrc": pc.utf8_upper(pc.filter(isrcs["isrc"], known)),
        },
        schema=ISRCS_SCHEMA,
    )
    del isrcs
    pq.write_table(isrc_table, out_dir / "isrcs.parquet", compression="zstd")
    with_isrc = pc.count_distinct(isrc_table["mbid"]).as_py()

    redirects = read_table(
        tables / "recording_gid_redirect", "recording_gid_redirect", ["gid", "new_id"]
    )
    at = pc.index_in(_int(redirects["new_id"]), value_set=rec_ids)
    known = pc.is_valid(at)
    redirect_table = pa.table(
        {
            "old_mbid": pc.filter(redirects["gid"], known),
            "mbid": pc.take(rec_mbid, pc.filter(at, known)),
        },
        schema=REDIRECTS_SCHEMA,
    )
    pq.write_table(redirect_table, out_dir / "redirects.parquet", compression="zstd")

    sequence = int((tables.parent / "SCHEMA_SEQUENCE").read_text().strip() or 0)
    return ExtractReport(
        schema_sequence=sequence,
        recordings=n_recordings,
        isrcs=isrc_table.num_rows,
        recordings_with_isrc=with_isrc,
        redirects=redirect_table.num_rows,
    )


def extract(archive: Path, out_dir: Path, *, work_dir: Path | None = None) -> ExtractReport:
    """Unpack the needed tables of `archive` into a temporary folder (next to `out_dir`
    unless `work_dir` is given: they take ~10 GB), build the Parquet tables, clean up."""
    work = Path(tempfile.mkdtemp(prefix=".mbdump-", dir=work_dir or out_dir.parent))
    try:
        return build(unpack(archive, work), out_dir)
    finally:
        shutil.rmtree(work, ignore_errors=True)
