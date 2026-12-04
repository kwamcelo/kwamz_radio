"""Where Item2VecGenerator finds songs near a seed: the database or the local index.

- `PgNeighbours`: embeddings in `songs.embedding` (pgvector), written by `item2vec
  publish`. Only songs that already have a `songs` row can be found.
- `LocalNeighbours`: the local song index (`kwamz_core.song_index`) with every model
  song. A picked song gets its `songs` row only when a radio uses it, so the database
  stays small however many songs the model knows. Its query vector comes from the
  seed finders in `kwamz_api.generators.seeds`, tried in order (with the owner's
  playlists, when loaded, for the owner's radios).

Both answer the same three questions: the query vector for a seed (its own, else a
fallback), the playable songs nearest to a vector, and the `songs` ids of the picks.
Nothing here ranks by popularity: fallbacks average over artists or genres as a whole.
"""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Protocol
from uuid import UUID

import numpy as np
import psycopg

from kwamz_api.generators import lookups
from kwamz_api.generators.lookups import parse_uuid
from kwamz_api.generators.seeds import (
    DEFAULT_FINDERS,
    Fallbacks,
    Personal,
    SeedContext,
    SeedFinder,
    find_seed,
)
from kwamz_core.embeddings import active_model, parse_pgvector, to_pgvector
from kwamz_core.radio import SeedStrategy
from kwamz_core.resolver import ResolvedSong, upsert_resolved_song
from kwamz_core.song_index import SongIndex, Vector
from kwamz_core.songs import Song, SongId

NO_MODEL = "item2vec-none"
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


class Neighbours(Protocol):
    def model_version(self, conn: psycopg.Connection) -> str: ...

    def query_vector(
        self,
        conn: psycopg.Connection,
        seed: Song,
        fallbacks: Fallbacks,
        user_id: UUID | None = None,
    ) -> tuple[SeedStrategy, Vector] | None: ...

    def nearest(
        self, conn: psycopg.Connection, vector: Vector, exclude: frozenset[SongId], k: int
    ) -> list[Candidate]: ...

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
    def model_version(self, conn: psycopg.Connection) -> str:
        return active_model(conn) or NO_MODEL

    def query_vector(
        self,
        conn: psycopg.Connection,
        seed: Song,
        fallbacks: Fallbacks,
        user_id: UUID | None = None,
    ) -> tuple[SeedStrategy, Vector] | None:
        direct = _vector(
            _scalar(
                conn,
                "select embedding::text from songs where id = %s and embedding is not null",
                (seed.id,),
            )
        )
        if direct is not None:
            return "direct", direct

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
            return "fallback_artist", same_artist

        if artist_mbid is not None:
            limit = fallbacks.artists
            for strategy, artists in (
                ("fallback_similar_artist", lookups.similar_artists(conn, artist_mbid, limit)),
                ("fallback_genre", lookups.artists_sharing_tags(conn, artist_mbid, limit)),
            ):
                mean = self._artists_mean(conn, artists)
                if mean is not None:
                    return strategy, mean  # type: ignore[return-value]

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
                return "fallback_genre", by_genre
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
        self, conn: psycopg.Connection, vector: Vector, exclude: frozenset[SongId], k: int
    ) -> list[Candidate]:
        # Filters are applied while scanning the index (pgvector >= 0.8), so excluded and
        # unplayable songs don't eat into the limit.
        conn.execute(
            "select set_config('hnsw.ef_search', %s, true),"
            " set_config('hnsw.iterative_scan', 'relaxed_order', true)",
            (str(min(max(k, 40), MAX_EF_SEARCH)),),
        )
        text = to_pgvector(vector)
        rows = conn.execute(
            "select id, title, artist, 1 - (embedding <=> %s::vector), listen_count"
            " from songs"
            " where embedding is not null"
            "   and (apple_id is not null or youtube_video_id is not null)"
            "   and id <> all(%s)"
            " order by embedding <=> %s::vector"
            " limit %s",
            (text, list(exclude), text, k),
        ).fetchall()
        return [Candidate(r[0], r[1], r[2], float(r[3]), r[4]) for r in rows]

    def store(self, conn: psycopg.Connection, picked: Sequence[Candidate]) -> list[Candidate]:
        return list(picked)


# --- local index ----------------------------------------------------------------------


class LocalNeighbours:
    def __init__(
        self,
        index: SongIndex,
        finders: Sequence[SeedFinder] = DEFAULT_FINDERS,
        personal: Personal | None = None,
    ) -> None:
        self.index = index
        self.finders = finders
        self.personal = personal
        # Stand-in ids for candidates without a `songs` row, stable per index row.
        self._namespace = uuid.uuid5(uuid.NAMESPACE_URL, f"kwamz-index:{index.version}")

    def model_version(self, conn: psycopg.Connection) -> str:
        return self.index.version

    def query_vector(
        self,
        conn: psycopg.Connection,
        seed: Song,
        fallbacks: Fallbacks,
        user_id: UUID | None = None,
    ) -> tuple[SeedStrategy, Vector] | None:
        ctx = SeedContext(conn, seed, self.index, fallbacks, user_id, self.personal)
        found = find_seed(ctx, self.finders)
        return (found.strategy, found.vector) if found is not None else None

    def nearest(
        self, conn: psycopg.Connection, vector: Vector, exclude: frozenset[SongId], k: int
    ) -> list[Candidate]:
        known = conn.execute(
            "select apple_id, mbid::text from songs where id = any(%s)", (list(exclude),)
        ).fetchall()
        skip = self.index.rows_matching(
            apple_ids=[a for a, _ in known if a], mbids=[m for _, m in known if m]
        )
        found = self.index.nearest(vector, k, exclude=skip)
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
                    row=row,
                )
            )
        return candidates

    def store(self, conn: psycopg.Connection, picked: Sequence[Candidate]) -> list[Candidate]:
        rows = [c.row for c in picked if c.row is not None]
        items = {i.row: i for i in self.index.items(rows)}
        stored: list[Candidate] = []
        for c in picked:
            if c.row is None:
                stored.append(c)
                continue
            item = items[c.row]
            song = upsert_resolved_song(
                conn,
                ResolvedSong(
                    mbid=parse_uuid(item.mbid), isrc=item.isrc, apple_id=item.apple_id,
                    title=item.title or "", artist=item.artist or "",
                    artist_mbid=parse_uuid(item.artist_mbid), duration_ms=item.duration_ms,
                    genres=item.genres,
                ),
            )  # fmt: skip
            stored.append(replace(c, id=song.id))
        return stored
