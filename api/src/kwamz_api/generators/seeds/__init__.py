"""Seed finders: how the local index gets a query vector for a seed.

Each finder is one step, in its own module, tried in `DEFAULT_FINDERS` order until one
returns a vector. A new way to find a seed (by name, by Apple search, from the user's
playlists, ...) is a new module plus one line in that list.

`STAND_IN_FINDERS` are the ones left once the finders that find the seed itself are
skipped: what a radio starts from when the model doesn't know the seed. A finder that
finds the seed itself (by ID, by name, ...) is marked with `@finds_seed_itself`.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol
from uuid import UUID

import numpy as np
import psycopg

from kwamz_api.generators.apple_release import AppleReleases
from kwamz_api.generators.lookups import artist_mbid_by_name
from kwamz_core.personal import PersonalPlaylists
from kwamz_core.radio import SeedStrategy
from kwamz_core.song_index import IndexItem, Rows, SongIndex, Vector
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
    # The artist MBID on the seed's own index row, when the model knows the seed (even if
    # a forced stand-in made the vector): for the label filter. Set by `LocalNeighbours`.
    artist_mbid: str | None = None


@dataclass
class SeedContext:
    conn: psycopg.Connection
    seed: Song
    index: SongIndex
    fallbacks: Fallbacks
    user_id: UUID | None = None  # whose radio it is
    personal: Personal | None = None
    releases: AppleReleases | None = None  # Apple Music, for the same-release stand-in
    _artist_mbid: UUID | None = field(default=None, init=False)
    _artist_looked_up: bool = field(default=False, init=False)
    _named_rows: Rows | None = field(default=None, init=False)
    _own_row: int | None = field(default=None, init=False)
    _own_row_looked_up: bool = field(default=False, init=False)
    _own_rows: Rows | None = field(default=None, init=False)

    def artist_mbid(self) -> UUID | None:
        """The seed's artist MBID, else one found by name (looked up once)."""
        if self.seed.artist_mbid is not None:
            return self.seed.artist_mbid
        if not self._artist_looked_up:
            self._artist_looked_up = True
            self._artist_mbid = artist_mbid_by_name(self.conn, self.seed.artist)
        return self._artist_mbid

    def named_rows(self) -> Rows:
        """Rows with the seed's title and artist (`SongIndex.rows_named`), looked up once."""
        if self._named_rows is None:
            self._named_rows = self.index.rows_named(self.seed.title, self.seed.artist)
        return self._named_rows

    def named_copies(self) -> list[IndexItem]:
        """The songs with the seed's title and artist and about its length."""
        from kwamz_api.generators.seeds.by_name import copies

        return copies(self.seed, self.index.items(self.named_rows()))

    def own_row(self) -> int | None:
        """The model song the seed is (by MBID, Apple ID or ISRC, else by title and
        artist, as `known` and `by_name` find it), if the model knows it."""
        if not self._own_row_looked_up:
            from kwamz_api.generators.seeds.by_name import best_copy

            self._own_row_looked_up = True
            seed = self.seed
            mbid = str(seed.mbid) if seed.mbid else None
            row = self.index.row_for(mbid=mbid, apple_id=seed.apple_id, isrc=seed.isrc)
            if row is None and (best := best_copy(seed, self.named_copies())) is not None:
                row = best.row
            self._own_row = row
        return self._own_row

    def own_artist_mbid(self) -> str | None:
        """The artist MBID on the seed's own row, if the model knows the seed."""
        if (own := self.own_row()) is None:
            return None
        [item] = self.index.items([own])
        return item.artist_mbid

    def own_rows(self) -> Rows:
        """Every row that is the seed: its own row plus any sharing its (or the seed's)
        MBID, Apple ID or ISRC (merged recordings, other releases) and its copies by
        title and artist. Empty when the model doesn't know the seed, so a radio for an
        unknown seed averages exactly what it did before."""
        if self._own_rows is None:
            rows = np.empty(0, dtype=np.int64)
            if (own := self.own_row()) is not None:
                [item] = self.index.items([own])
                seed = self.seed
                matching = self.index.rows_matching(
                    apple_ids=_present(seed.apple_id, item.apple_id),
                    mbids=_present(str(seed.mbid) if seed.mbid else None, item.key, item.mbid),
                    isrcs=_present(seed.isrc, item.isrc),
                )
                named = [i.row for i in self.named_copies()]
                rows = np.union1d(np.union1d([own], matching), named).astype(np.int64)
            self._own_rows = rows
        return self._own_rows

    def is_own(self, row: int) -> bool:
        return bool(np.isin(row, self.own_rows()))

    def mean(self, rows: Rows) -> Vector | None:
        """The mean of these songs, never the seed's own: a stand-in for a seed the model
        knows must not be built from the seed itself. (Only a forced stand-in gets here
        for a known seed: otherwise the seed was found directly.)"""
        return self.index.mean_vector(np.setdiff1d(rows, self.own_rows()))


def _present(*values: str | None) -> list[str]:
    return [v for v in values if v]


class SeedFinder(Protocol):
    def __call__(self, ctx: SeedContext) -> FoundSeed | None: ...


def finds_seed_itself[F: SeedFinder](finder: F) -> F:
    """Marks a finder that finds the seed's own vector: forced stand-ins skip it."""
    setattr(finder, "finds_seed_itself", True)  # noqa: B010
    return finder


def is_seed_itself(finder: Any) -> bool:
    return getattr(finder, "finds_seed_itself", False) is True


def find_seed(ctx: SeedContext, finders: Sequence[SeedFinder]) -> FoundSeed | None:
    for finder in finders:
        if (found := finder(ctx)) is not None:
            return found
    return None


def _default_finders() -> tuple[SeedFinder, ...]:
    from kwamz_api.generators.seeds import artist, by_name, genre, known, personal, release

    return (
        known.in_index,
        by_name.in_index,
        personal.playlist_stand_in,
        release.same_release,
        artist.same_artist,
        artist.similar_artists,
        artist.artists_sharing_tags,
        genre.apple_genres,
    )


DEFAULT_FINDERS: tuple[SeedFinder, ...] = _default_finders()
STAND_IN_FINDERS: tuple[SeedFinder, ...] = tuple(
    f for f in DEFAULT_FINDERS if not is_seed_itself(f)
)


@dataclass(frozen=True)
class StandIn:
    strategy: SeedStrategy | None  # None: these finders found no stand-in
    closeness: float | None  # cosine to the seed's own vector; None if the model lacks it


def measure_stand_in(ctx: SeedContext, finders: Sequence[SeedFinder]) -> StandIn:
    """The stand-in these finders make, and how close it is to the seed's own vector."""
    if (found := find_seed(ctx, finders)) is None:
        return StandIn(None, None)
    return StandIn(found.strategy, closeness_to_seed(ctx, found.vector))


def closeness_to_seed(ctx: SeedContext, vector: Vector) -> float | None:
    """Cosine similarity of `vector` to the seed's own; None if the model lacks the seed."""
    if (own := ctx.own_row()) is None:
        return None
    a = ctx.index.vector(own)
    norms = float(np.linalg.norm(a) * np.linalg.norm(vector))
    return float(np.dot(a, vector) / norms) if norms > 0 else None
