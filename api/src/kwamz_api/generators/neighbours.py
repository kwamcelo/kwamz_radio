"""Where Item2VecGenerator finds songs near a seed: the database or the local index.

- `PgNeighbours`: embeddings in `songs.embedding` (pgvector), written by `item2vec
  publish`. Only songs that already have a `songs` row can be found.
- `LocalNeighbours`: the local song index (`kwamz_core.song_index`) with every model
  song. A picked song gets its `songs` row only when a radio uses it, so the database
  stays small however many songs the model knows. Its query vector comes from the
  seed finders in `kwamz_api.generators.seeds`, tried in order (with the owner's
  playlists, when loaded, for the owner's radios; with `AppleReleases`, the seed's
  release on Apple Music). With an `AppleSearch`, the nearest
  songs the index has no Apple ID for are looked up on Apple Music by artist + title,
  and those found join the candidates.

Both answer the same three questions: the query vector for a seed (its own, else a
fallback), the playable songs nearest to a vector, and the `songs` ids of the picks.
Nothing here ranks by popularity: fallbacks average over artists or genres as a whole.
"""

import math
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Protocol
from uuid import UUID

import numpy as np
import psycopg

from kwamz_api.generators import lookups
from kwamz_api.generators.apple_release import AppleReleases
from kwamz_api.generators.apple_search import AppleSearch, SearchQuery
from kwamz_api.generators.lookups import parse_uuid
from kwamz_api.generators.seeds import (
    DEFAULT_FINDERS,
    Fallbacks,
    FoundSeed,
    Personal,
    SeedContext,
    SeedFinder,
    StandIn,
    closeness_to_seed,
    find_seed,
    measure_stand_in,
)
from kwamz_core.embeddings import active_model, parse_pgvector, to_pgvector
from kwamz_core.radio import SeedStrategy
from kwamz_core.resolver import ResolvedSong, upsert_resolved_song
from kwamz_core.song_index import Rows, SongIndex, Vector
from kwamz_core.songs import AppleSong, Song, SongId
from kwamz_core.titles import INSTRUMENTAL_PG, LIVE_PG, Versions

NO_MODEL = "item2vec-none"

# Whether a song by this artist MBID (None: unknown) may join the radio (label filter).
type ArtistFilter = Callable[[str | None], bool]
# pgvector caps hnsw.ef_search at 1000.
MAX_EF_SEARCH = 1000


@dataclass(frozen=True)
class Candidate:
    id: SongId  # for a local candidate without a `songs` row yet, a stand-in until stored
    title: str
    artist: str
    similarity: float  # cosine similarity to the query vector, in [-1, 1]
    listen_count: int
    row: int | None = None  # local index row, None for database candidates
    apple_id: str | None = None  # local candidates: the Apple song it plays as
    apple: AppleSong | None = None  # found by Apple search: the index has no Apple ID
    artist_mbid: str | None = None  # first credited artist, when known (label filter)
    # Distinct ListenBrainz users who played it (local index with listeners.parquet);
    # None when unknown.
    listeners: int | None = None


class Neighbours(Protocol):
    @property
    def has_listeners(self) -> bool:
        """Whether candidates carry their distinct listeners (for the trust floor)."""
        ...

    def model_version(self, conn: psycopg.Connection) -> str: ...

    def query_vector(
        self,
        conn: psycopg.Connection,
        seed: Song,
        fallbacks: Fallbacks,
        user_id: UUID | None = None,
    ) -> FoundSeed | None:
        """The query vector for a seed: its own, else a fallback. On the local index it
        also carries the seed's artist MBID from its own row (`FoundSeed.artist_mbid`)."""
        ...

    def nearest(
        self,
        conn: psycopg.Connection,
        vector: Vector,
        exclude: frozenset[SongId],
        k: int,
        artists: frozenset[str] | None = None,
        versions: Versions | None = None,
    ) -> list[Candidate]:
        """The k nearest playable songs; with `artists`, only songs whose (first credited)
        artist MBID is one of them; with `versions`, only the versions it allows, by title
        (`kwamz_core.titles`)."""
        ...

    def searched(
        self,
        conn: psycopg.Connection,
        vector: Vector,
        exclude: frozenset[SongId],
        candidates: Sequence[Candidate],
        n: int,
        budget_s: float,
        keep: ArtistFilter | None = None,
        versions: Versions | None = None,
    ) -> list[Candidate]:
        """More candidates, found by searching Apple for close songs it has no Apple ID
        for, waiting at most `budget_s`; with `keep`, only songs by artists it keeps are
        looked up; `versions` as in `nearest`. Asked once per radio."""
        ...

    def store(self, conn: psycopg.Connection, picked: Sequence[Candidate]) -> list[Candidate]:
        """The picks with their `songs` ids (adding rows as needed)."""
        ...


def _vector(text: str | None) -> Vector | None:
    return np.asarray(parse_pgvector(text), dtype=np.float32) if text else None


def _scalar(conn: psycopg.Connection, query: str, params: Sequence[object]) -> str | None:
    row = conn.execute(query, params).fetchone()  # type: ignore[arg-type]
    return row[0] if row else None


# --- database -------------------------------------------------------------------------


class PgNeighbours:
    @property
    def has_listeners(self) -> bool:
        return False

    def model_version(self, conn: psycopg.Connection) -> str:
        return active_model(conn) or NO_MODEL

    def query_vector(
        self,
        conn: psycopg.Connection,
        seed: Song,
        fallbacks: Fallbacks,
        user_id: UUID | None = None,
    ) -> FoundSeed | None:
        direct = _vector(
            _scalar(
                conn,
                "select embedding::text from songs where id = %s and embedding is not null",
                (seed.id,),
            )
        )
        if direct is not None:
            return FoundSeed("direct", direct)

        artist_mbid = seed.artist_mbid or lookups.artist_mbid_by_name(conn, seed.artist)
        same_artist = _vector(
            _scalar(
                conn,
                "select avg(embedding)::text from songs"
                " where embedding is not null and id <> %s"
                "   and (artist_mbid = %s or lower(artist) = lower(%s))",
                (seed.id, artist_mbid, seed.artist),
            )
        )
        if same_artist is not None:
            return FoundSeed("fallback_artist", same_artist)

        if artist_mbid is not None:
            limit = fallbacks.artists
            steps: tuple[tuple[SeedStrategy, list[UUID]], ...] = (
                ("fallback_similar_artist", lookups.similar_artists(conn, artist_mbid, limit)),
                ("fallback_genre", lookups.artists_sharing_tags(conn, artist_mbid, limit)),
            )
            for strategy, artists in steps:
                mean = self._artists_mean(conn, artists)
                if mean is not None:
                    return FoundSeed(strategy, mean)

        if genres := lookups.apple_genres(seed):
            by_genre = _vector(
                _scalar(
                    conn,
                    "select avg(embedding)::text from ("
                    "  select embedding from songs"
                    "  where embedding is not null and id <> %s and genres && %s::text[]"
                    "  order by cardinality(array("
                    "    select unnest(genres) intersect select unnest(%s::text[])"
                    "  )) desc, id"
                    "  limit %s"
                    ") x",
                    (seed.id, genres, genres, fallbacks.songs),
                )
            )
            if by_genre is not None:
                return FoundSeed("fallback_genre", by_genre)
        return None

    @staticmethod
    def _artists_mean(conn: psycopg.Connection, artists: list[UUID]) -> Vector | None:
        """The mean over these artists of each artist's mean song."""
        if not artists:
            return None
        return _vector(
            _scalar(
                conn,
                "select avg(m)::text from ("
                "  select avg(embedding) as m from songs"
                "  where artist_mbid = any(%s) and embedding is not null group by artist_mbid"
                ") x",
                (artists,),
            )
        )

    def nearest(
        self,
        conn: psycopg.Connection,
        vector: Vector,
        exclude: frozenset[SongId],
        k: int,
        artists: frozenset[str] | None = None,
        versions: Versions | None = None,
    ) -> list[Candidate]:
        # Filters are applied while scanning the index (pgvector >= 0.8), so excluded and
        # unplayable songs don't eat into the limit.
        conn.execute(
            "select set_config('hnsw.ef_search', %s, true),"
            " set_config('hnsw.iterative_scan', 'relaxed_order', true)",
            (str(min(max(k, 40), MAX_EF_SEARCH)),),
        )
        text = to_pgvector(vector)
        wanted = None if artists is None else [a for a in artists if parse_uuid(a)]
        v = versions or Versions()
        rows = conn.execute(
            "select id, title, artist, 1 - (embedding <=> %s::vector), listen_count,"
            " artist_mbid::text"
            " from songs"
            " where embedding is not null"
            "   and (apple_id is not null or youtube_video_id is not null)"
            "   and id <> all(%s)"
            "   and (%s::uuid[] is null or artist_mbid = any(%s::uuid[]))"
            "   and (%s::boolean is null or (title ~* %s) = %s::boolean)"
            "   and (%s::boolean is null or (title ~* %s) = %s::boolean)"
            " order by embedding <=> %s::vector"
            " limit %s",
            (
                text,
                list(exclude),
                wanted,
                wanted,
                v.instrumental,
                INSTRUMENTAL_PG,
                v.instrumental,
                v.live,
                LIVE_PG,
                v.live,
                text,
                k,
            ),  # fmt: skip
        ).fetchall()
        return [Candidate(r[0], r[1], r[2], float(r[3]), r[4], artist_mbid=r[5]) for r in rows]

    def searched(
        self,
        conn: psycopg.Connection,
        vector: Vector,
        exclude: frozenset[SongId],
        candidates: Sequence[Candidate],
        n: int,
        budget_s: float,
        keep: ArtistFilter | None = None,
        versions: Versions | None = None,
    ) -> list[Candidate]:
        return []

    def store(self, conn: psycopg.Connection, picked: Sequence[Candidate]) -> list[Candidate]:
        return list(picked)


# --- local index ----------------------------------------------------------------------


class LocalNeighbours:
    def __init__(
        self,
        index: SongIndex,
        finders: Sequence[SeedFinder] = DEFAULT_FINDERS,
        search: AppleSearch | None = None,
        search_neighbours: int = 0,
        personal: Personal | None = None,
        releases: AppleReleases | None = None,
    ) -> None:
        """With `search`, up to `search_neighbours` of the nearest songs without an
        Apple ID are looked up per radio (see `searched`). `personal`: the owner's
        playlists, for the owner's radios. `releases`: seeds' releases on Apple Music,
        for the same-release stand-in."""
        self.index = index
        self.finders = finders
        self.search = search
        self.search_neighbours = search_neighbours
        self.personal = personal
        self.releases = releases
        # Stand-in ids for candidates without a `songs` row, stable per index row.
        self._namespace = uuid.uuid5(uuid.NAMESPACE_URL, f"kwamz-index:{index.version}")

    @property
    def has_listeners(self) -> bool:
        return self.index.has_listeners

    def model_version(self, conn: psycopg.Connection) -> str:
        return self.index.version

    def query_vector(
        self,
        conn: psycopg.Connection,
        seed: Song,
        fallbacks: Fallbacks,
        user_id: UUID | None = None,
    ) -> FoundSeed | None:
        ctx = self._context(conn, seed, fallbacks, user_id)
        if (found := find_seed(ctx, self.finders)) is None:
            return None
        return replace(found, artist_mbid=ctx.own_artist_mbid())

    def measure_stand_in(
        self,
        conn: psycopg.Connection,
        seed: Song,
        fallbacks: Fallbacks,
        user_id: UUID | None = None,
    ) -> StandIn:
        """The stand-in these finders make for this seed and user, and how close it is to
        the seed's own vector (`seeds.measure_stand_in`)."""
        return measure_stand_in(self._context(conn, seed, fallbacks, user_id), self.finders)

    def closeness(
        self, conn: psycopg.Connection, seed: Song, vector: Vector, fallbacks: Fallbacks
    ) -> float | None:
        """For radio checks: how close a radio's query vector is to the seed's own."""
        return closeness_to_seed(self._context(conn, seed, fallbacks, None), vector)

    def _context(
        self, conn: psycopg.Connection, seed: Song, fallbacks: Fallbacks, user_id: UUID | None
    ) -> SeedContext:
        return SeedContext(conn, seed, self.index, fallbacks, user_id, self.personal, self.releases)

    def _excluded(
        self, conn: psycopg.Connection, exclude: frozenset[SongId]
    ) -> tuple[Rows, set[str]]:
        """Index rows to skip for these songs, and their Apple IDs."""
        known = conn.execute(
            "select apple_id, mbid::text from songs where id = any(%s)", (list(exclude),)
        ).fetchall()
        apple_ids = {a for a, _ in known if a}
        skip = self.index.rows_matching(apple_ids=apple_ids, mbids=[m for _, m in known if m])
        return skip, apple_ids

    def nearest(
        self,
        conn: psycopg.Connection,
        vector: Vector,
        exclude: frozenset[SongId],
        k: int,
        artists: frozenset[str] | None = None,
        versions: Versions | None = None,
    ) -> list[Candidate]:
        skip, _ = self._excluded(conn, exclude)
        within = None if artists is None else self.index.artists_rows(artists)
        skip, within = self._versions(skip, within, versions)
        found = self.index.nearest(vector, k, exclude=skip, within=within)
        items = self.index.items([row for row, _ in found])
        seen: set[str] = set()
        candidates: list[Candidate] = []
        for (row, similarity), item in zip(found, items, strict=True):
            # A merged recording and its successor share an Apple song: keep the closer.
            if item.apple_id is None or item.apple_id in seen:
                continue
            seen.add(item.apple_id)
            candidates.append(
                Candidate(
                    id=uuid.uuid5(self._namespace, str(row)),
                    title=item.title or "",
                    artist=item.artist or "",
                    similarity=similarity,
                    listen_count=item.listens,
                    listeners=item.listeners,
                    row=row,
                    apple_id=item.apple_id,
                    artist_mbid=item.artist_mbid,
                )
            )
        return candidates

    def searched(
        self,
        conn: psycopg.Connection,
        vector: Vector,
        exclude: frozenset[SongId],
        candidates: Sequence[Candidate],
        n: int,
        budget_s: float,
        keep: ArtistFilter | None = None,
        versions: Versions | None = None,
    ) -> list[Candidate]:
        """Songs without an Apple ID in the index that are closer than the candidate at
        2 x n (the weakest when there are fewer) and that Apple search finds. None to
        look up, none waited for: a radio with enough close playable songs costs no
        lookups. Title and artist stay the index's (artist spacing, likes and bans);
        Apple's data only goes into the stored `songs` row."""
        if self.search is None or self.search_neighbours <= 0:
            return []
        close = candidates[: 2 * n]
        cutoff = close[-1].similarity if close else -math.inf
        skip, excluded_apple_ids = self._excluded(conn, exclude)
        skip, within = self._versions(skip, None, versions)
        found = [
            (row, sim)
            for row, sim in self.index.nearest_unmatched(
                vector, self.search_neighbours, skip, within
            )
            if sim > cutoff
        ]
        if not found:
            return []
        items = self.index.items([row for row, _ in found])
        if keep is not None:
            kept = [(f, i) for f, i in zip(found, items, strict=True) if keep(i.artist_mbid)]
            found, items = [f for f, _ in kept], [i for _, i in kept]
        if not found:
            return []
        queries = [SearchQuery(i.artist or "", i.title or "", i.duration_ms) for i in items]
        answers = self.search.find(queries, budget_s)
        seen = excluded_apple_ids | {c.apple_id for c in candidates if c.apple_id}
        extra: list[Candidate] = []
        for (row, similarity), item, song in zip(found, items, answers, strict=True):
            if song is None or song.apple_id in seen:
                continue
            seen.add(song.apple_id)
            extra.append(
                Candidate(
                    id=uuid.uuid5(self._namespace, str(row)),
                    title=item.title or "",
                    artist=item.artist or "",
                    similarity=similarity,
                    listen_count=item.listens,
                    listeners=item.listeners,
                    row=row,
                    apple_id=song.apple_id,
                    apple=song,
                    artist_mbid=item.artist_mbid,
                )
            )
        return extra

    def _versions(
        self, skip: Rows, within: Rows | None, versions: Versions | None
    ) -> tuple[Rows, Rows | None]:
        """`skip` and `within` narrowed to the versions `versions` allows."""
        if versions is None:
            return skip, within
        for only, rows in (
            (versions.instrumental, self.index.instrumental_rows),
            (versions.live, self.index.live_rows),
        ):
            if only is True:
                within = rows() if within is None else np.intersect1d(within, rows())
            elif only is False:
                skip = np.concatenate([skip, rows()])
        return skip, within

    def store(self, conn: psycopg.Connection, picked: Sequence[Candidate]) -> list[Candidate]:
        """Candidates whose `songs` row can't carry their Apple ID (the MBID's row is
        another one) are given the row that has it."""
        rows = [c.row for c in picked if c.row is not None]
        items = {i.row: i for i in self.index.items(rows)}
        stored: list[Candidate] = []
        for c in picked:
            if c.row is None:
                stored.append(c)
                continue
            item = items[c.row]
            if (apple := c.apple) is not None:  # found by search: Apple's data
                resolved = ResolvedSong(
                    mbid=parse_uuid(item.mbid), isrc=apple.isrc, apple_id=apple.apple_id,
                    title=apple.title, artist=apple.artist,
                    artist_mbid=parse_uuid(item.artist_mbid),
                    duration_ms=apple.duration_ms or item.duration_ms, genres=apple.genres,
                )  # fmt: skip
            else:
                resolved = ResolvedSong(
                    mbid=parse_uuid(item.mbid), isrc=item.isrc, apple_id=item.apple_id,
                    title=item.title or "", artist=item.artist or "",
                    artist_mbid=parse_uuid(item.artist_mbid), duration_ms=item.duration_ms,
                    genres=item.genres,
                )  # fmt: skip
            song = upsert_resolved_song(conn, resolved)
            song_id: SongId | None = song.id
            if resolved.apple_id and song.apple_id != resolved.apple_id:
                row = conn.execute(
                    "select id from songs where apple_id = %s", (resolved.apple_id,)
                ).fetchone()
                song_id = row[0] if row else None
            if song_id is not None:
                stored.append(replace(c, id=song_id))
        return stored
