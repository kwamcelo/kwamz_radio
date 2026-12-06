"""MusicBrainz artist tags as one small Parquet table, for the radio's label filter.

Tags are genres (and other words) MusicBrainz users vote onto artists. The votes are in
the derived dump (`mbdump-derived.tar.bz2`, CC BY-NC-SA: credit MusicBrainz wherever the
data is used); artist MBIDs and the official genre list are in the core dump
(`mbdump.tar.bz2`, CC0). `artist_tags.parquet` keeps, per artist and tag with more up
than down votes: artist_mbid, artist (name), name_unique (no other MusicBrainz artist,
tagged or not, has that name, ignoring case), tag, votes, genre (the tag is on
MusicBrainz's genre list, so not e.g. "british" or "seen live").

The needed tables are near the start of each archive, so tar stops reading once it has
them: about a minute in all, instead of decompressing the whole 7 GB core dump.
"""

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as _pc
import pyarrow.parquet as pq

from kwamz_pipeline.musicbrainz import dump
from kwamz_pipeline.musicbrainz.dump import DumpFormatError, read_table, unescape

pc: Any = _pc

CORE = "mbdump.tar.bz2"
DERIVED = "mbdump-derived.tar.bz2"
OUTPUT = "artist_tags.parquet"

# Column order of each table (admin/sql/CreateTables.sql).
COLUMNS: dict[str, list[str]] = {
    "artist": dump.COLUMNS["artist"],
    "genre": ["id", "gid", "name", "comment", "edits_pending", "last_updated"],
    "tag": ["id", "name", "ref_count"],
    "artist_tag": ["artist", "tag", "count", "last_updated"],
}
CORE_TABLES = ("artist", "genre")
DERIVED_TABLES = ("tag", "artist_tag")

SCHEMA = pa.schema(
    [
        pa.field("artist_mbid", pa.string(), nullable=False),
        pa.field("artist", pa.string(), nullable=False),
        pa.field("name_unique", pa.bool_(), nullable=False),
        pa.field("tag", pa.string(), nullable=False),
        pa.field("votes", pa.int32(), nullable=False),
        pa.field("genre", pa.bool_(), nullable=False),
    ]
)


@dataclass(frozen=True)
class TagsReport:
    artists: int
    rows: int
    genre_rows: int
    artists_with_genre: int


def _fast_read_flag() -> str:
    """Stop after the first match of each member: bsdtar (macOS) `-q`, GNU tar
    `--occurrence`."""
    version = subprocess.run(["tar", "--version"], capture_output=True, text=True).stdout
    return "-q" if "bsdtar" in version else "--occurrence=1"


def unpack(archive: Path, tables: tuple[str, ...], into: Path) -> Path:
    members = [f"mbdump/{t}" for t in tables]
    result = subprocess.run(
        ["tar", "-xj", _fast_read_flag(), "-f", str(archive), "-C", str(into), *members],
        capture_output=True,
        text=True,
    )
    missing = [m for m in members if not (into / m).exists()]
    if result.returncode != 0 or missing:
        raise DumpFormatError(f"{archive.name}: tar failed ({result.stderr.strip()}); {missing}")
    return into / "mbdump"


def build(tables: Path, out: Path) -> TagsReport:
    def read(table: str, keep: list[str]) -> pa.Table:
        return read_table(tables / table, table, keep, COLUMNS)

    def ints(column: pa.ChunkedArray) -> pa.Array:
        return pc.cast(column, pa.int64())

    votes = read("artist_tag", ["artist", "tag", "count"])
    votes = votes.filter(pc.greater(ints(votes["count"]), 0))
    tags = read("tag", ["id", "name"])
    artists = read("artist", ["id", "gid", "name"])
    genres = read("genre", ["name"])

    at_tag = pc.index_in(ints(votes["tag"]), value_set=ints(tags["id"]))
    at_artist = pc.index_in(ints(votes["artist"]), value_set=ints(artists["id"]))
    known = pc.and_(pc.is_valid(at_tag), pc.is_valid(at_artist))
    at_tag, at_artist = pc.filter(at_tag, known), pc.filter(at_artist, known)
    tag_names = unescape(pc.take(tags["name"], at_tag))
    # Names only one artist in the whole dump has (lower-cased).
    counts = pc.value_counts(pc.utf8_lower(unescape(artists["name"])))
    unique_names = pc.filter(counts.field("values"), pc.equal(counts.field("counts"), 1))
    names = unescape(pc.take(artists["name"], at_artist))
    genre_names = unescape(genres["name"])
    table = pa.table(
        {
            "artist_mbid": pc.take(artists["gid"], at_artist),
            "artist": names,
            "name_unique": pc.is_in(pc.utf8_lower(names), value_set=unique_names),
            "tag": tag_names,
            "votes": pc.cast(pc.filter(votes["count"], known), pa.int32()),
            "genre": pc.fill_null(pc.is_in(tag_names, value_set=genre_names), False),
        },
        schema=SCHEMA,
    ).sort_by([("artist_mbid", "ascending"), ("votes", "descending"), ("tag", "ascending")])
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out, compression="zstd")
    in_genre = table.filter(table["genre"])
    return TagsReport(
        artists=pc.count_distinct(table["artist_mbid"]).as_py(),
        rows=table.num_rows,
        genre_rows=in_genre.num_rows,
        artists_with_genre=pc.count_distinct(in_genre["artist_mbid"]).as_py(),
    )


def extract_tags(folder: Path, out: Path | None = None) -> TagsReport:
    """`folder` holds both archives (same dump date); writes `artist_tags.parquet` there
    unless `out` is given. Unpacks into a temporary folder (~0.5 GB), removed after."""
    for name in (CORE, DERIVED):
        if not (folder / name).exists():
            raise FileNotFoundError(folder / name)
    work = Path(tempfile.mkdtemp(prefix=".mbtags-", dir=folder))
    try:
        unpack(folder / CORE, CORE_TABLES, work)
        tables = unpack(folder / DERIVED, DERIVED_TABLES, work)
        return build(tables, out or folder / OUTPUT)
    finally:
        shutil.rmtree(work, ignore_errors=True)
