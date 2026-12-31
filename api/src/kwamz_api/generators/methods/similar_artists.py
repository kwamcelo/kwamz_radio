"""The baseline radio limited to songs by the seed artist's similar artists: the same
query vector and re-ranking, but candidates only from those artists, closest to the seed
first (never by popularity). A radio that comes up short stays short.

Similar artists are two lists merged, the seed's own artist left out:
- ListenBrainz (`similar_artists`, co-listening, filled by `kwamz_pipeline.listenbrainz
  artists`): the seed artist's top `LISTENBRAINZ_ARTISTS`;
- Apple Music: the seed artist's similar artists (top `APPLE_ARTISTS`), each matched to
  the model's artist MBID through its top songs' Apple IDs (the MBID most of the matched
  songs carry), so no artist is guessed by name.
The seed's artist MBID is its own, else the one on its index row, else found by name,
else the one its Apple top songs carry. Left out of checks without the local index."""

import logging
from collections import Counter
from collections.abc import Callable
from uuid import UUID

import psycopg

from kwamz_api.generators import lookups
from kwamz_api.generators.item2vec import Item2VecGenerator, Item2VecSettings, neighbours_from
from kwamz_api.generators.methods import NoFill, RadioMethod, has_local_index
from kwamz_api.generators.neighbours import LocalNeighbours
from kwamz_core.radio import Catalog, GeneratorDeps, RadioGenerator
from kwamz_core.song_index import SongIndex
from kwamz_core.songs import Song

log = logging.getLogger(__name__)

LISTENBRAINZ_ARTISTS = 25
APPLE_ARTISTS = 10


class SimilarArtists:
    """An `ArtistScope`: the seed artist's similar artists (ListenBrainz + Apple)."""

    version = "similar"

    def __init__(self, index: SongIndex, catalog: Catalog | None) -> None:
        self._index = index
        self._catalog = catalog

    def artists(
        self, conn: psycopg.Connection, seed: Song, own_artist: str | None
    ) -> frozenset[str]:
        apple_ids = self._apple_artist_ids(seed)
        seed_artist = self._seed_artist(conn, seed, own_artist, apple_ids[:1])
        found: set[str] = set()
        if seed_artist is not None:
            found.update(
                str(a) for a in lookups.similar_artists(conn, seed_artist, LISTENBRAINZ_ARTISTS)
            )
        if apple_ids and self._catalog is not None:
            catalog = self._catalog
            similar = _call(lambda: catalog.similar_artists(apple_ids[0]), [])
            for other in similar[:APPLE_ARTISTS]:
                if (mbid := self._model_artist(other)) is not None:
                    found.add(mbid)
        found.discard(str(seed_artist))
        log.info("similar artists for %r: %d in the model", seed.artist, len(found))
        return frozenset(found)

    def _apple_artist_ids(self, seed: Song) -> list[str]:
        if self._catalog is None or not seed.apple_id:
            return []
        catalog, apple_id = self._catalog, seed.apple_id
        context = _call(lambda: catalog.song_context(apple_id), None)
        return context.artist_ids if context is not None else []

    def _seed_artist(
        self, conn: psycopg.Connection, seed: Song, own_artist: str | None, apple_ids: list[str]
    ) -> UUID | None:
        if seed.artist_mbid is not None:
            return seed.artist_mbid
        if (mbid := lookups.parse_uuid(own_artist)) is not None:
            return mbid
        if (mbid := lookups.artist_mbid_by_name(conn, seed.artist)) is not None:
            return mbid
        for apple_id in apple_ids:
            if (found := lookups.parse_uuid(self._model_artist(apple_id))) is not None:
                return found
        return None

    def _model_artist(self, apple_artist_id: str) -> str | None:
        """The model's artist MBID for an Apple artist: the one most of its top songs in
        the model carry (features credit someone else first, so take the majority)."""
        if self._catalog is None:
            return None
        catalog = self._catalog
        songs = _call(lambda: catalog.artist_top_songs(apple_artist_id), [])
        rows = self._index.rows_matching(apple_ids=[s.apple_id for s in songs if s.apple_id])
        counts = Counter(i.artist_mbid for i in self._index.items(rows) if i.artist_mbid)
        return counts.most_common(1)[0][0] if counts else None


def _call[T](fn: Callable[[], T], default: T) -> T:
    """A failing Apple call skips that source instead of failing the radio."""
    try:
        return fn()
    except Exception:
        log.warning("Apple call failed; skipping it", exc_info=True)
        return default


def build(deps: GeneratorDeps) -> RadioGenerator:
    settings = Item2VecSettings()
    neighbours = neighbours_from(settings, deps.catalog)
    if not isinstance(neighbours, LocalNeighbours):  # `available` makes this unreachable
        raise RuntimeError("the similar_artists method needs the local index")
    scope = SimilarArtists(neighbours.index, deps.catalog)
    return Item2VecGenerator(deps, settings, fill=NoFill(), neighbours=neighbours, scope=scope)


METHOD = RadioMethod(
    "similar_artists",
    "item2vec neighbours by the seed artist's similar artists only, re-ranked, no fill",
    build,
    available=has_local_index,
)
