"""Item2VecGenerator: nearest neighbours of the seed in item2vec space, re-ranked by hand.

1. Query vector. The seed's own embedding ("direct"). Without one, in order:
   - "fallback_artist": the mean of the seed artist's known songs;
   - "fallback_similar_artist": the mean over the seed artist's most similar artists
     (`similar_artists`) of each artist's mean song;
   - "fallback_genre": the artists sharing the most MusicBrainz tags with the seed artist
     (`artists.mb_tags`), or, if the seed artist has no tags, the songs sharing the most
     Apple genres with the seed (`songs.genres`), averaged the same way.
2. Candidates: the ~500 nearest playable songs to that vector (pgvector, cosine), never
   the seed, banned or otherwise excluded songs.
3. Re-ranking: seed similarity + the user's like/ban affinity for the artist + a small
   discovery bonus for less-played songs that still fit, then picked greedily so no
   artist appears twice within `artist_spacing` slots.

If that cannot fill the radio (no embedding anywhere near the seed, or too few
candidates), the rest comes from the DummyGenerator, so a radio never runs short.
Weights and sizes come from ITEM2VEC_* settings (see Item2VecSettings).
"""

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

import psycopg
from psycopg_pool import ConnectionPool
from pydantic_settings import BaseSettings, SettingsConfigDict

from kwamz_api.generators.dummy import DummyGenerator, title_key
from kwamz_core.embeddings import active_model
from kwamz_core.radio import RADIO_LENGTH, GeneratorDeps, RadioGenerator, RadioResult, SeedStrategy
from kwamz_core.songs import Song, SongId, get_songs

log = logging.getLogger(__name__)

RERANKER_VERSION = "hw1"
NO_MODEL = "item2vec-none"
# pgvector caps hnsw.ef_search at 1000.
MAX_EF_SEARCH = 1000
# How many more songs than missing to ask the dummy for, so the fill can be spaced out.
FILL_FACTOR = 3
# Apple adds "Music" to every song's genres; it says nothing about the song.
GENERIC_GENRES = frozenset({"music"})


class Item2VecSettings(BaseSettings):
    """Tuning knobs, from ITEM2VEC_* environment variables."""

    model_config = SettingsConfigDict(env_prefix="ITEM2VEC_", env_file=".env", extra="ignore")

    candidates: int = 500
    similarity_weight: float = 1.0
    # Per artist: (likes + library_add_weight x adds - bans) / (same, all positive, + 1).
    affinity_weight: float = 0.2
    # An "add to Apple Music" counts as this many likes (the design's strongest positive).
    library_add_weight: float = 2.0
    # Bonus for less-played songs, scaled by how well they fit (see `score`). 0 turns it off.
    discovery_weight: float = 0.1
    # No artist twice within this many consecutive slots.
    artist_spacing: int = 3
    # Fallback query vectors are averaged over at most this many artists / songs.
    fallback_artists: int = 10
    fallback_songs: int = 50


@dataclass(frozen=True)
class Candidate:
    id: SongId
    title: str
    artist: str
    similarity: float  # cosine similarity to the query vector, in [-1, 1]
    listen_count: int


def artist_key(artist: str) -> str:
    return artist.casefold().strip()


def novelty(listen_count: int, max_count: int) -> float:
    """1 for the least-played candidate, 0 for the most played (log scale)."""
    if max_count <= 0:
        return 0.0
    return 1.0 - math.log1p(max(listen_count, 0)) / math.log1p(max_count)


def score(
    c: Candidate, affinity: dict[str, float], max_count: int, settings: Item2VecSettings
) -> float:
    fit = max(c.similarity, 0.0)
    return (
        settings.similarity_weight * c.similarity
        + settings.affinity_weight * affinity.get(artist_key(c.artist), 0.0)
        # Only songs that fit get much of the bonus: an obscure but unrelated song gains
        # nothing, an obscure song as close as the hits gains up to the full weight.
        + settings.discovery_weight * fit * novelty(c.listen_count, max_count)
    )


def rerank(
    seed: Song,
    candidates: Sequence[Candidate],
    affinity: dict[str, float],
    settings: Item2VecSettings,
    n: int,
) -> list[SongId]:
    """Best-scoring first, spaced out by artist (see `space_out`)."""
    max_count = max((c.listen_count for c in candidates), default=0)
    ranked = sorted(candidates, key=lambda c: (-score(c, affinity, max_count, settings), str(c.id)))
    return [c.id for c in space_out(seed, ranked, settings.artist_spacing, n)]


def space_out(seed: Song, ranked: Sequence[Candidate], spacing: int, n: int) -> list[Candidate]:
    """Up to n songs, taking the best-ranked one whose artist isn't among the previous
    `spacing - 1` picks. Other versions of the seed or of a picked song are skipped. When
    only recently used artists are left, spacing gives way rather than leaving the radio
    short."""
    seen_titles = {(title_key(seed.title), artist_key(seed.artist))}
    remaining: list[Candidate] = []
    for c in ranked:
        key = (title_key(c.title), artist_key(c.artist))
        if key not in seen_titles:
            seen_titles.add(key)
            remaining.append(c)

    picked: list[Candidate] = []
    recent = max(spacing - 1, 0)
    while remaining and len(picked) < n:
        blocked = {artist_key(p.artist) for p in picked[-recent:]} if recent else set()
        index = next((i for i, c in enumerate(remaining) if artist_key(c.artist) not in blocked), 0)
        picked.append(remaining.pop(index))
    return picked


class Item2VecGenerator:
    def __init__(
        self,
        deps: GeneratorDeps,
        settings: Item2VecSettings | None = None,
        fill: RadioGenerator | None = None,
    ) -> None:
        self._pool: ConnectionPool = deps.pool
        self._settings = settings or Item2VecSettings()
        self._fill = fill or DummyGenerator(deps)
        # The active item2vec model plus the re-ranker, e.g. 'item2vec-2026-11-25+hw1'.
        # Read from model_versions on every generate (a publish switches it while the API
        # runs), so it names the model behind the latest radio.
        self.version = f"{NO_MODEL}+{RERANKER_VERSION}"

    @staticmethod
    def _version(conn: psycopg.Connection) -> str:
        return f"{active_model(conn) or NO_MODEL}+{RERANKER_VERSION}"

    def generate(
        self,
        user_id: UUID,
        seed: Song,
        n: int = RADIO_LENGTH,
        exclude: frozenset[SongId] = frozenset(),
    ) -> RadioResult:
        strategy: SeedStrategy | None = None
        picked: list[Candidate] = []
        with self._pool.connection() as conn:
            self.version = version = self._version(conn)
            found = self._query_vector(conn, seed)
            if found is not None:
                strategy, vector = found
                candidates = self._candidates(conn, vector, exclude | {seed.id})
                ranked = rerank(seed, candidates, self._affinity(conn, user_id), self._settings, n)
                by_id = {c.id: c for c in candidates}
                picked = [by_id[i] for i in ranked]
        tracks = [c.id for c in picked]
        if len(tracks) < n:
            tracks = self._fill_up(user_id, seed, n, exclude, picked)
        # Nothing in item2vec space to go on: the radio is the dummy's, which starts from
        # the seed's artist.
        return RadioResult(
            tracks=tracks, seed_strategy=strategy or "fallback_artist", model_version=version
        )

    def _fill_up(
        self,
        user_id: UUID,
        seed: Song,
        n: int,
        exclude: frozenset[SongId],
        picked: list[Candidate],
    ) -> list[SongId]:
        """The item2vec picks first, then dummy songs, spaced out by artist like the rest.

        The dummy is asked for FILL_FACTOR times the missing songs: it returns the seed
        artist's songs first, and the extra ones (similar artists, charts) are what lets
        spacing mix them in instead of ending the radio on a block of one artist."""
        missing = n - len(picked)
        log.info("item2vec found %d of %d songs; filling from the dummy", len(picked), n)
        more = self._fill.generate(
            user_id, seed, missing * FILL_FACTOR, exclude | {seed.id} | {c.id for c in picked}
        )
        with self._pool.connection() as conn:
            songs = get_songs(conn, more.tracks)
        extra = [
            Candidate(s.id, s.title, s.artist, 0.0, 0) for i in more.tracks if (s := songs.get(i))
        ]
        spaced = space_out(seed, [*picked, *extra], self._settings.artist_spacing, n)
        return [c.id for c in spaced]

    # --- query vector ----------------------------------------------------------------

    def _query_vector(
        self, conn: psycopg.Connection, seed: Song
    ) -> tuple[SeedStrategy, str] | None:
        """The first strategy that yields a vector, as pgvector text."""
        s = self._settings
        direct = _scalar(
            conn,
            "select embedding::text from songs where id = %s and embedding is not null",
            (seed.id,),
        )
        if direct:
            return "direct", direct

        artist_mbid = seed.artist_mbid or _artist_mbid(conn, seed.artist)
        same_artist = _scalar(
            conn,
            "select avg(embedding)::text from songs"
            " where embedding is not null and id <> %s"
            "   and (artist_mbid = %s or lower(artist) = lower(%s))",
            (seed.id, artist_mbid, seed.artist),
        )
        if same_artist:
            return "fallback_artist", same_artist

        if artist_mbid is not None:
            similar = _scalar(
                conn,
                "select avg(m)::text from ("
                "  select avg(s.embedding) as m from similar_artists sa"
                "  join songs s on s.artist_mbid = sa.similar_artist_mbid"
                "  where sa.artist_mbid = %s and s.embedding is not null"
                "  group by sa.similar_artist_mbid"
                "  order by min(sa.rank), sa.similar_artist_mbid limit %s"
                ") x",
                (artist_mbid, s.fallback_artists),
            )
            if similar:
                return "fallback_similar_artist", similar

            by_tags = _scalar(
                conn,
                "with seed as (select mb_tags from artists where mbid = %s)"
                " select avg(m)::text from ("
                "  select avg(s.embedding) as m from artists a"
                "  join songs s on s.artist_mbid = a.mbid"
                "  where a.mbid <> %s and s.embedding is not null"
                "    and a.mb_tags && (select mb_tags from seed)"
                "  group by a.mbid"
                "  order by cardinality(array("
                "    select unnest(a.mb_tags) intersect select unnest((select mb_tags from seed))"
                "  )) desc, count(*) desc, a.mbid"
                "  limit %s"
                ") x",
                (artist_mbid, artist_mbid, s.fallback_artists),
            )
            if by_tags:
                return "fallback_genre", by_tags

        genres = [g for g in seed.genres if g.casefold() not in GENERIC_GENRES]
        if genres:
            by_genre = _scalar(
                conn,
                "select avg(embedding)::text from ("
                "  select embedding from songs"
                "  where embedding is not null and id <> %s and genres && %s::text[]"
                "  order by cardinality(array("
                "    select unnest(genres) intersect select unnest(%s::text[])"
                "  )) desc, listen_count desc, id"
                "  limit %s"
                ") x",
                (seed.id, genres, genres, s.fallback_songs),
            )
            if by_genre:
                return "fallback_genre", by_genre
        return None

    # --- candidates and affinity -----------------------------------------------------

    def _candidates(
        self, conn: psycopg.Connection, vector: str, exclude: frozenset[SongId]
    ) -> list[Candidate]:
        limit = self._settings.candidates
        # Filters are applied while scanning the index (pgvector >= 0.8), so excluded and
        # unplayable songs don't eat into the limit.
        conn.execute(
            "select set_config('hnsw.ef_search', %s, true),"
            " set_config('hnsw.iterative_scan', 'relaxed_order', true)",
            (str(min(max(limit, 40), MAX_EF_SEARCH)),),
        )
        rows = conn.execute(
            "select id, title, artist, 1 - (embedding <=> %s::vector), listen_count"
            " from songs"
            " where embedding is not null"
            "   and (apple_id is not null or youtube_video_id is not null)"
            "   and id <> all(%s)"
            " order by embedding <=> %s::vector"
            " limit %s",
            (vector, list(exclude), vector, limit),
        ).fetchall()
        return [Candidate(r[0], r[1], r[2], float(r[3]), r[4]) for r in rows]

    def _affinity(self, conn: psycopg.Connection, user_id: UUID) -> dict[str, float]:
        """Per artist: (positive - bans) / (positive + bans + 1), in (-1, 1), where
        positive = likes + `library_add_weight` x songs added to Apple Music."""
        rows = conn.execute(
            "select s.artist, x.kind from ("
            "  select song_id, 'like' as kind from likes where user_id = %s"
            "  union all select song_id, 'ban' from bans where user_id = %s"
            "  union all select distinct song_id, 'add' from events"
            "    where user_id = %s and type = 'add_to_library'"
            ") x join songs s on s.id = x.song_id",
            (user_id, user_id, user_id),
        ).fetchall()
        weights = {"like": 1.0, "add": self._settings.library_add_weight}
        positive: dict[str, float] = {}
        bans: dict[str, float] = {}
        for artist, kind in rows:
            key = artist_key(artist)
            if kind == "ban":
                bans[key] = bans.get(key, 0) + 1
            else:
                positive[key] = positive.get(key, 0) + weights[kind]
        return {
            a: (positive.get(a, 0) - bans.get(a, 0)) / (positive.get(a, 0) + bans.get(a, 0) + 1)
            for a in positive.keys() | bans.keys()
        }


def _scalar(conn: psycopg.Connection, query: str, params: Sequence[object]) -> str | None:
    row = conn.execute(query, params).fetchone()  # type: ignore[arg-type]
    return row[0] if row else None


def _artist_mbid(conn: psycopg.Connection, artist: str) -> UUID | None:
    """For seeds without an artist MBID (e.g. Apple-only songs): a unique `artists` name
    match, else the MBID most of that artist's known songs carry."""
    rows = conn.execute(
        "select mbid from artists where lower(name) = lower(%s) limit 2", (artist,)
    ).fetchall()
    if len(rows) == 1:
        return rows[0][0]
    row = conn.execute(
        "select artist_mbid from songs where lower(artist) = lower(%s) and artist_mbid is not null"
        " group by artist_mbid order by count(*) desc, artist_mbid limit 1",
        (artist,),
    ).fetchone()
    return row[0] if row else None


def build(deps: GeneratorDeps) -> Item2VecGenerator:
    return Item2VecGenerator(deps)
