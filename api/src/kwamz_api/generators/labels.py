"""Label filter: drop neighbours whose artist's genres don't fit the seed artist's.

item2vec neighbours can drift across genres (a grime seed into Afrobeats). The labels
are MusicBrainz artist tags (`python -m kwamz_pipeline.musicbrainz tags`, CC BY-NC-SA:
the app credits MusicBrainz), only those on MusicBrainz's genre list, minus the broad
ones in `lookups.GENERIC_TAGS`. A tag ending in another genre ("deep house") also
counts, at half its votes, as that genre ("house").

Optionally, an artist without MusicBrainz labels (no genre tags, or only generic ones)
falls back to its Discogs styles (`python -m kwamz_pipeline.discogs styles`, CC0): the
number of the artist's records with each style, minus `BROAD_STYLES`, only for artists
with at least `discogs_min_records` records that have a style not in that list. Discogs
never overrides or mixes with MusicBrainz: an artist's labels come from one source.

A candidate is kept when the cosine between its artist's labels and the seed artist's is
at least `min_similarity`. The two sources use different words ("uk drill" vs "Drill"),
so labels are only compared within one source: a candidate whose labels come from the
other source than the seed's counts as untagged. Candidates whose artist has no labels
are kept: most small artists have none, and dropping them would undo the discovery.
When the seed artist has no labels, nothing is filtered. A filtered radio is never
topped up.

The seed artist is the seed's artist MBID, else the one the database has for its name,
else, only when neither gives an MBID, the one MusicBrainz artist with that exact name
(among the artists with labels from either source).
A collaboration credit without an MBID ("A & B", "A feat. B") matches no artist by
name, so such a seed isn't filtered.
"""

import logging
import math
from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Literal

import psycopg
import pyarrow.compute as _pc
import pyarrow.parquet as pq

from kwamz_api.generators.lookups import GENERIC_TAGS, artist_mbid_by_name
from kwamz_core.discogs import BROAD_STYLES
from kwamz_core.songs import Song

# pyarrow.compute's functions are generated at import time: pyright can't see them.
pc: Any = _pc
log = logging.getLogger(__name__)

PARENT_WEIGHT = 0.5

type Tags = dict[str, float]
type Source = Literal["musicbrainz", "discogs"]
# What the filter did for a radio: "labels" filtered (model_version gets "+labels");
# "labels-none" the seed artist has no tags or is unknown; "labels-nodata" no tag file.
type LabelOutcome = Literal["labels", "labels-none", "labels-nodata"]


@dataclass(frozen=True)
class Labels:
    """An artist's labels and where they come from."""

    source: Source
    tags: Tags


def tag_vector(votes: dict[str, int], genres: frozenset[str]) -> Tags:
    """Votes per tag, each tag also adding half its votes to its parent genre (its
    longest trailing words that are a genre), generic tags dropped."""
    vector: dict[str, float] = defaultdict(float)
    for tag, n in votes.items():
        vector[tag] += n
        words = tag.split(" ")
        for i in range(1, len(words)):
            parent = " ".join(words[i:])
            if parent in genres:
                vector[parent] += PARENT_WEIGHT * n
                break
    return {t: w for t, w in vector.items() if t not in GENERIC_TAGS}


def style_vector(records: dict[str, int]) -> Tags:
    """Records per Discogs style, broad styles dropped."""
    return {s: float(n) for s, n in records.items() if s not in BROAD_STYLES}


def similarity(a: Tags, b: Tags) -> float:
    dot = sum(w * b.get(t, 0.0) for t, w in a.items())
    if dot == 0:
        return 0.0
    return dot / math.sqrt(sum(w * w for w in a.values()) * sum(w * w for w in b.values()))


def load_discogs(path: Path, min_records: int) -> tuple[dict[str, Tags], dict[str, str]]:
    """Style vectors of the artists with at least `min_records` records with a style
    that isn't broad, and lower-cased name -> MBID for the names only one MusicBrainz
    artist has."""
    columns = ["artist_mbid", "artist", "name_unique", "style", "records"]
    table = pq.read_table(path, columns=[*columns, "artist_records_specific"])
    table = table.filter(pc.greater_equal(table["artist_records_specific"], min_records))
    records: dict[str, dict[str, int]] = defaultdict(dict)
    names: dict[str, str] = {}
    for mbid, name, unique, style, n in zip(*(table[c].to_pylist() for c in columns), strict=True):
        records[mbid][style] = n
        if unique:
            names[name.lower()] = mbid
    return {m: v for m, r in records.items() if (v := style_vector(r))}, names


class ArtistTags:
    """Every labelled artist's vector, by artist MBID: MusicBrainz genre tags, else
    (when loaded) Discogs styles."""

    def __init__(
        self,
        vectors: dict[str, Tags],
        names: dict[str, str],
        discogs: dict[str, Tags] | None = None,
    ) -> None:
        self.vectors = vectors  # MusicBrainz
        # Discogs, only for artists MusicBrainz gives no labels; None: not loaded
        self.uses_discogs = discogs is not None
        self.discogs = {m: v for m, v in (discogs or {}).items() if m not in vectors}
        # lower-cased name -> MBID, for names only one MusicBrainz artist has
        self._names = names

    @classmethod
    def load(
        cls,
        path: Path,
        min_votes: int = 1,
        discogs_path: Path | None = None,
        discogs_min_records: int = 2,
    ) -> "ArtistTags":
        columns = ["artist_mbid", "artist", "name_unique", "tag", "votes", "genre"]
        table = pq.read_table(path, columns=columns)
        table = table.filter(pc.and_(table["genre"], pc.greater_equal(table["votes"], min_votes)))
        genres = frozenset(pc.unique(table["tag"]).to_pylist())
        votes: dict[str, dict[str, int]] = defaultdict(dict)
        names: dict[str, str] = {}
        for mbid, name, unique, tag, n in zip(
            *(table[c].to_pylist() for c in columns[:5]), strict=True
        ):
            votes[mbid][tag] = n
            if unique:
                names[name.lower()] = mbid
        vectors = {m: v for m, t in votes.items() if (v := tag_vector(t, genres))}
        discogs = None
        if discogs_path is not None:
            discogs, discogs_names = load_discogs(discogs_path, discogs_min_records)
            names = discogs_names | names
        tags = cls(vectors, {}, discogs)
        tags._names = {n: m for n, m in names.items() if tags.labels(m) is not None}
        return tags

    def get(self, artist_mbid: str | None) -> Tags | None:
        """MusicBrainz tags only."""
        return self.vectors.get(artist_mbid) if artist_mbid else None

    def labels(self, artist_mbid: str | None) -> Labels | None:
        if not artist_mbid:
            return None
        if (tags := self.vectors.get(artist_mbid)) is not None:
            return Labels("musicbrainz", tags)
        if (styles := self.discogs.get(artist_mbid)) is not None:
            return Labels("discogs", styles)
        return None

    def mbid_named(self, name: str) -> str | None:
        return self._names.get(name.lower())


@cache
def load_tags(
    path: Path,
    min_votes: int,
    discogs_path: Path | None = None,
    discogs_min_records: int = 2,
) -> ArtistTags:
    """Once per process (~10 MB file, a few seconds; the Discogs one ~the same)."""
    tags = ArtistTags.load(path, min_votes, discogs_path, discogs_min_records)
    log.info(
        "label filter: %d artists with genre tags, %d more with Discogs styles",
        len(tags.vectors),
        len(tags.discogs),
    )
    return tags


@dataclass(frozen=True)
class LabelFilter:
    tags: ArtistTags | None  # None: no tag file configured
    min_similarity: float

    @property
    def uses_discogs(self) -> bool:
        """Discogs styles are loaded as the fallback (model_version: '+labels-dc')."""
        return self.tags is not None and self.tags.uses_discogs

    def seed_tags(self, conn: psycopg.Connection, seed: Song) -> tuple[LabelOutcome, Labels | None]:
        """The seed artist's labels (see the module docstring for how it is found)."""
        if self.tags is None:
            return "labels-nodata", None
        by_mbid = seed.artist_mbid or artist_mbid_by_name(conn, seed.artist)
        mbid = str(by_mbid) if by_mbid else self.tags.mbid_named(seed.artist)
        found = self.tags.labels(mbid)
        return ("labels", found) if found else ("labels-none", None)

    def keeps(self, seed_labels: Labels, artist_mbid: str | None) -> bool:
        if self.tags is None or (theirs := self.tags.labels(artist_mbid)) is None:
            return True  # no labels: nothing says it doesn't fit
        if theirs.source != seed_labels.source:
            return True  # not comparable: as if untagged
        return similarity(seed_labels.tags, theirs.tags) >= self.min_similarity
