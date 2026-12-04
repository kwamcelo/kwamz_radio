"""Seed finders: how the local index gets a query vector for a seed.

Each finder is one step, in its own module, tried in `DEFAULT_FINDERS` order until one
returns a vector. A new way to find a seed (by name, by Apple search, from the user's
playlists, ...) is a new module plus one line in that list.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol
from uuid import UUID

import psycopg

from kwamz_api.generators.lookups import artist_mbid_by_name
from kwamz_core.personal import PersonalPlaylists
from kwamz_core.radio import SeedStrategy
from kwamz_core.song_index import SongIndex, Vector
from kwamz_core.songs import Song


@dataclass(frozen=True)
class Fallbacks:
    artists: int  # fallback query vectors are averaged over at most this many artists
    songs: int  # ... or songs (database Apple-genre fallback)


@dataclass(frozen=True)
class Personal:
    """The owner's playlists (`kwamz_core.personal`), used only for the owner's radios."""

    owner: UUID  # the owner's app user id
    playlists: PersonalPlaylists
    group: int  # the stand-in averages at most this many songs
    min_artist_similarity: float  # else it is too far from the seed artist's songs


@dataclass(frozen=True)
class FoundSeed:
    strategy: SeedStrategy
    vector: Vector


@dataclass
class SeedContext:
    conn: psycopg.Connection
    seed: Song
    index: SongIndex
    fallbacks: Fallbacks
    user_id: UUID | None = None  # whose radio it is
    personal: Personal | None = None
    _artist_mbid: UUID | None = field(default=None, init=False)
    _artist_looked_up: bool = field(default=False, init=False)

    def artist_mbid(self) -> UUID | None:
        """The seed's artist MBID, else one found by name (looked up once)."""
        if self.seed.artist_mbid is not None:
            return self.seed.artist_mbid
        if not self._artist_looked_up:
            self._artist_looked_up = True
            self._artist_mbid = artist_mbid_by_name(self.conn, self.seed.artist)
        return self._artist_mbid


class SeedFinder(Protocol):
    def __call__(self, ctx: SeedContext) -> FoundSeed | None: ...


def find_seed(ctx: SeedContext, finders: Sequence[SeedFinder]) -> FoundSeed | None:
    for finder in finders:
        if (found := finder(ctx)) is not None:
            return found
    return None


def _default_finders() -> tuple[SeedFinder, ...]:
    from kwamz_api.generators.seeds import artist, by_name, genre, known, personal

    return (
        known.in_index,
        by_name.in_index,
        personal.playlist_stand_in,
        artist.same_artist,
        artist.similar_artists,
        artist.artists_sharing_tags,
        genre.apple_genres,
    )


DEFAULT_FINDERS: tuple[SeedFinder, ...] = _default_finders()
