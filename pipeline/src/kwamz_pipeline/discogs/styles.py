"""Discogs styles per MusicBrainz artist, as one small Parquet table for the label filter.

Backs up the MusicBrainz genre tags (`kwamz_pipeline.musicbrainz.tags`) for artists
MusicBrainz hasn't tagged. Discogs files every release under styles ("Grime", "Drill",
"Contemporary R&B"); an artist's styles are counted over their records:

- a record is a master (all editions of an album or single), or a release without one;
  a master counts once, with the master's styles, however many releases it has;
- only main-artist credits count (not remixers, producers or track features);
- a record counts once per MusicBrainz artist, even when several of its credited Discogs
  artists link to the same one.

Artists are joined by MusicBrainz's links to Discogs artist pages (the core dump's
`url` and `l_artist_url` tables). `artist_styles.parquet` keeps: artist_mbid, artist
(the MusicBrainz name), name_unique (no other MusicBrainz artist has that name, ignoring
case), style, records (how many of the artist's records have that style),
artist_records (how many have any style) and artist_records_specific (how many have a
style not in `kwamz_core.discogs.BROAD_STYLES`). The label filter decides which styles
count and how many records are enough.

The XML dumps are streamed (the releases one is ~11 GB gzipped: ~25 minutes). The three
MusicBrainz tables are unpacked into a temporary folder next to the output (~4 GB, a few
minutes: `url` is far into the archive), removed after.
"""

import gzip
import os
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from kwamz_core.discogs import BROAD_STYLES
from kwamz_pipeline.musicbrainz.dump import DumpFormatError
from kwamz_pipeline.musicbrainz.tags import CORE, unpack

OUTPUT = "artist_styles.parquet"
MB_TABLES = ("artist", "l_artist_url", "url")
# Number of columns of each MusicBrainz table (admin/sql/CreateTables.sql).
MB_COLUMNS = {"artist": 19, "l_artist_url": 9, "url": 5}
_DISCOGS_ARTIST = re.compile(r"^https?://(?:www\.)?discogs\.com/artist/(\d+)")
_ESCAPE = re.compile(r"\\(.)")
_ESCAPES = {"t": "\t", "n": "\n", "r": "\r", "\\": "\\"}

SCHEMA = pa.schema(
    [
        pa.field("artist_mbid", pa.string(), nullable=False),
        pa.field("artist", pa.string(), nullable=False),
        pa.field("name_unique", pa.bool_(), nullable=False),
        pa.field("style", pa.string(), nullable=False),
        pa.field("records", pa.int32(), nullable=False),
        pa.field("artist_records", pa.int32(), nullable=False),
        pa.field("artist_records_specific", pa.int32(), nullable=False),
    ]
)


@dataclass(frozen=True)
class StylesReport:
    linked_artists: int  # MusicBrainz artists linked to a Discogs artist
    masters: int
    releases: int
    lone_releases: int  # releases without a master: each its own record
    artists: int  # MusicBrainz artists with at least one style
    rows: int


@dataclass(frozen=True)
class Record:
    """A master, or a release without one."""

    key: int  # master id, or minus the release id
    artists: frozenset[int]  # main-artist Discogs ids
    styles: tuple[str, ...]


@dataclass(frozen=True)
class Links:
    """MusicBrainz artists linked to Discogs artists."""

    mbids: dict[int, list[str]]  # Discogs artist id -> MusicBrainz artist MBIDs
    names: dict[str, tuple[str, bool]]  # MBID -> (name, no other artist has that name)


def discogs_artist_id(url: str) -> int | None:
    """The Discogs artist id of an artist page URL (http or https, with or without
    www, a name slug, a trailing slash or a query string)."""
    m = _DISCOGS_ARTIST.match(url)
    return int(m.group(1)) if m else None


def _unescape(value: str) -> str:
    return _ESCAPE.sub(lambda m: _ESCAPES.get(m.group(1), m.group(1)), value)


def _rows(path: Path, table: str) -> Iterator[list[str]]:
    """A MusicBrainz COPY-text table, line by line (`url` is ~3 GB)."""
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            fields = line.rstrip("\n").split("\t")
            if i == 0 and len(fields) != MB_COLUMNS[table]:
                raise DumpFormatError(
                    f"{table}: {len(fields)} columns in the dump, expected {MB_COLUMNS[table]}"
                )
            yield fields


def discogs_links(tables: Path) -> Links:
    urls: dict[str, int] = {}
    for f in _rows(tables / "url", "url"):
        if "discogs.com/artist/" in f[2] and (discogs_id := discogs_artist_id(f[2])):
            urls[f[0]] = discogs_id
    by_artist: dict[str, list[int]] = defaultdict(list)
    for f in _rows(tables / "l_artist_url", "l_artist_url"):
        if f[3] in urls:
            by_artist[f[2]].append(urls[f[3]])
    mbids: dict[int, list[str]] = defaultdict(list)
    linked: dict[str, str] = {}
    name_counts: Counter[str] = Counter()
    for f in _rows(tables / "artist", "artist"):
        name = _unescape(f[2])
        name_counts[name.lower()] += 1
        for discogs_id in by_artist.get(f[0], ()):
            linked[f[1]] = name
            if f[1] not in mbids[discogs_id]:
                mbids[discogs_id].append(f[1])
    names = {m: (n, name_counts[n.lower()] == 1) for m, n in linked.items()}
    return Links(dict(mbids), names)


def _main_artists(el: ET.Element) -> frozenset[int]:
    ids = (a.findtext("id") or "" for a in el.findall("artists/artist"))
    return frozenset(int(i) for i in ids if i.isdigit() and int(i) > 0)


def _styles(el: ET.Element) -> tuple[str, ...]:
    return tuple(dict.fromkeys(s.text for s in el.findall("styles/style") if s.text))


def _stream(path: Path, tag: str) -> Iterator[ET.Element]:
    """Each top-level `tag` element, cleared once used: memory stays flat."""
    with gzip.open(path) as f:
        context = ET.iterparse(f, events=("start", "end"))
        _, root = next(context)
        for event, el in context:
            if event == "end" and el.tag == tag:
                yield el
                root.clear()


def masters(path: Path) -> Iterator[Record]:
    for el in _stream(path, "master"):
        yield Record(int(el.get("id", "0")), _main_artists(el), _styles(el))


def lone_releases(path: Path, counts: dict[str, int] | None = None) -> Iterator[Record]:
    """Releases without a master (`master_id` missing or 0): each is its own record.
    Releases with one are counted by their master instead."""
    for el in _stream(path, "release"):
        if counts is not None:
            counts["releases"] = counts.get("releases", 0) + 1
        master = (el.findtext("master_id") or "").strip()
        if master and master != "0":
            continue
        if counts is not None:
            counts["lone"] = counts.get("lone", 0) + 1
        yield Record(-int(el.get("id", "0")), _main_artists(el), _styles(el))


@dataclass
class Counts:
    """Per MusicBrainz artist: records per style, records with any style, records with a
    style that isn't broad."""

    styles: dict[str, dict[str, int]]
    records: dict[str, int]
    specific: dict[str, int]

    @classmethod
    def empty(cls) -> "Counts":
        return cls(defaultdict(lambda: defaultdict(int)), defaultdict(int), defaultdict(int))


def count_styles(records: Iterator[Record], mbids: dict[int, list[str]], into: Counts) -> int:
    """Adds each record once to every MusicBrainz artist its main artists link to;
    returns how many records were read."""
    n = 0
    for record in records:
        n += 1
        if not record.styles:
            continue
        artists = {m for a in record.artists for m in mbids.get(a, ())}
        specific = any(s not in BROAD_STYLES for s in record.styles)
        for mbid in artists:
            into.records[mbid] += 1
            into.specific[mbid] += specific
            for style in record.styles:
                into.styles[mbid][style] += 1
    return n


def _write(table: pa.Table, out: Path) -> None:
    """Written next to `out`, then renamed into place: never left half-written."""
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{out.name}-", dir=out.parent)
    os.close(fd)
    try:
        pq.write_table(table, tmp, compression="zstd")
        os.chmod(tmp, 0o644)  # mkstemp makes it private
        os.replace(tmp, out)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def build(releases: Path, masters_path: Path, links: Links, out: Path) -> StylesReport:
    counts = Counts.empty()
    seen: dict[str, int] = {}
    n_masters = count_styles(masters(masters_path), links.mbids, counts)
    count_styles(lone_releases(releases, seen), links.mbids, counts)

    rows = sorted(
        (
            (mbid, *links.names[mbid], style, n, counts.records[mbid], counts.specific[mbid])
            for mbid, styles in counts.styles.items()
            for style, n in styles.items()
        ),
        key=lambda r: (r[0], -r[4], r[3]),
    )
    columns = list(zip(*rows, strict=True)) if rows else [[] for _ in SCHEMA.names]
    _write(pa.table(dict(zip(SCHEMA.names, columns, strict=True)), schema=SCHEMA), out)
    return StylesReport(
        linked_artists=len(links.names),
        masters=n_masters,
        releases=seen.get("releases", 0),
        lone_releases=seen.get("lone", 0),
        artists=len(counts.styles),
        rows=len(rows),
    )


def _one(folder: Path, kind: str) -> Path:
    found = sorted(folder.glob(f"discogs_*_{kind}.xml.gz"))
    if len(found) != 1:
        raise FileNotFoundError(f"{folder}: expected one discogs_*_{kind}.xml.gz, got {found}")
    return found[0]


def extract_styles(folder: Path, musicbrainz: Path, out: Path | None = None) -> StylesReport:
    """`folder` holds one month's Discogs dump (releases + masters), `musicbrainz` the
    MusicBrainz core dump (mbdump.tar.bz2, only read). Writes artist_styles.parquet into
    `folder` unless `out` is given."""
    releases, masters_path = _one(folder, "releases"), _one(folder, "masters")
    if not (musicbrainz / CORE).exists():
        raise FileNotFoundError(musicbrainz / CORE)
    out = out or folder / OUTPUT
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".mblinks-", dir=out.parent))
    try:
        links = discogs_links(unpack(musicbrainz / CORE, MB_TABLES, work))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return build(releases, masters_path, links, out)
