"""Label filter: drop neighbours whose artist's genres don't fit the seed artist's.

item2vec neighbours can drift across genres (a grime seed into Afrobeats). The labels
are MusicBrainz artist tags (`python -m kwamz_pipeline.musicbrainz tags`, CC BY-NC-SA:
the app credits MusicBrainz), only those on MusicBrainz's genre list, minus the broad
ones in `lookups.GENERIC_TAGS`. A tag ending in another genre ("deep house") also
counts, at half its votes, as that genre ("house").

A candidate is kept when the cosine between its artist's tag votes and the seed
artist's is at least `min_similarity`. Candidates whose artist has no tags are kept:
most small artists have none, and dropping them would undo the discovery. When the seed
artist has no tags, nothing is filtered. A filtered radio is never topped up.

The seed artist is the seed's artist MBID, else the one the database has for its name,
else, only when neither gives an MBID, the one MusicBrainz artist with that exact name.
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
from kwamz_core.songs import Song

# pyarrow.compute's functions are generated at import time: pyright can't see them.
pc: Any = _pc
log = logging.getLogger(__name__)

PARENT_WEIGHT = 0.5

type Tags = dict[str, float]
# What the filter did for a radio: "labels" filtered (model_version gets "+labels");
# "labels-none" the seed artist has no tags or is unknown; "labels-nodata" no tag file.
type LabelOutcome = Literal["labels", "labels-none", "labels-nodata"]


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


def similarity(a: Tags, b: Tags) -> float:
    dot = sum(w * b.get(t, 0.0) for t, w in a.items())
    if dot == 0:
        return 0.0
    return dot / math.sqrt(sum(w * w for w in a.values()) * sum(w * w for w in b.values()))


class ArtistTags:
    """Every tagged artist's genre-tag vector, by artist MBID."""

    def __init__(self, vectors: dict[str, Tags], names: dict[str, str]) -> None:
        self.vectors = vectors
        # lower-cased name -> MBID, for names only one MusicBrainz artist has
        self._names = names

    @classmethod
    def load(cls, path: Path, min_votes: int = 1) -> "ArtistTags":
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
        return cls(vectors, {n: m for n, m in names.items() if m in vectors})

    def get(self, artist_mbid: str | None) -> Tags | None:
        return self.vectors.get(artist_mbid) if artist_mbid else None

    def mbid_named(self, name: str) -> str | None:
        return self._names.get(name.lower())


@cache
def load_tags(path: Path, min_votes: int) -> ArtistTags:
    """Once per process (~10 MB file, a few seconds)."""
    tags = ArtistTags.load(path, min_votes)
    log.info("label filter: %d artists with genre tags", len(tags.vectors))
    return tags


@dataclass(frozen=True)
class LabelFilter:
    tags: ArtistTags | None  # None: no tag file configured
    min_similarity: float

    def seed_tags(self, conn: psycopg.Connection, seed: Song) -> tuple[LabelOutcome, Tags | None]:
        """The seed artist's tags (see the module docstring for how it is found)."""
        if self.tags is None:
            return "labels-nodata", None
        by_mbid = seed.artist_mbid or artist_mbid_by_name(conn, seed.artist)
        mbid = str(by_mbid) if by_mbid else self.tags.mbid_named(seed.artist)
        found = self.tags.get(mbid)
        return ("labels", found) if found else ("labels-none", None)

    def keeps(self, seed_tags: Tags, artist_mbid: str | None) -> bool:
        if self.tags is None or (theirs := self.tags.get(artist_mbid)) is None:
            return True  # no tags: nothing says it doesn't fit
        return similarity(seed_tags, theirs) >= self.min_similarity
