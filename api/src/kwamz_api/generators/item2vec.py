"""Item2VecGenerator: nearest neighbours of the seed in item2vec space, re-ranked by hand.

1. Query vector. The seed's own ("direct"): from `songs.embedding`, or with the local
   index (ITEM2VEC_INDEX_DIR) the model song with the seed's MBID, Apple ID or ISRC (an
   Apple-only seed is linked to that MBID on the way), else the most-listened one with
   its title and artist. Without one, in order:
   - "fallback_personal" (the owner's radios, local index only): the weighted mean of
     the songs sharing the most of the owner's playlists with the seed;
   - "fallback_release" (local index and Apple Music): the mean of the model songs on
     the seed's own release (`seeds.release`);
   - "fallback_artist": the mean of the seed artist's songs;
   - "fallback_similar_artist": the mean over the seed artist's most similar artists
     (`similar_artists`) of each artist's mean song;
   - "fallback_genre": the artists sharing the most MusicBrainz tags with the seed artist
     (`artists.mb_tags`), else the songs sharing the most Apple genres with the seed.
   None of these ranks by popularity (see `neighbours`).
2. Candidates: the ~500 nearest playable songs to that vector (~2,000 if those can't fill
   the radio), never the seed, banned or otherwise excluded songs. With the local index
   they come from every song the model knows, and only the picks get a `songs` row; the
   nearest songs it has no Apple ID for are searched on Apple Music by artist + title
   (`apple_search`, at most ITEM2VEC_APPLE_SEARCH_BUDGET_S per radio).
   With the label filter on (ITEM2VEC_LABELS, or the `baseline_labels` radio method),
   candidates whose artist's MusicBrainz genre tags (or, for artists without any,
   Discogs styles when configured) don't fit the seed artist's are dropped first,
   before Apple search too (`labels`). When it filters, model_version ends in "+labels"
   ("+labels-dc" with Discogs) and a short radio is not topped up. A seed without an
   artist MBID that the model knows (local index) gets the one on its own index row,
   even when a forced stand-in made the query vector; otherwise its artist is found by
   name.
3. Re-ranking: seed similarity + the user's like/ban affinity for the artist + a small
   discovery bonus for less-played songs that still fit (optionally only for songs with
   enough distinct listeners to trust), then picked greedily so no artist appears twice
   within `artist_spacing` slots. For the owner, with ITEM2VEC_REPLAYS (or the
   `baseline_replays` radio method), songs they play to the end on many days count as
   half a like for their artist (`replays`); model_version then ends in "+replays".

If that cannot fill the radio (no embedding anywhere near the seed, or too few
candidates), the rest comes from the DummyGenerator without its chart sources, so a
radio never runs short and never fills up with hits.
Weights and sizes come from ITEM2VEC_* settings (see Item2VecSettings).
"""

import logging
import math
import threading
from collections import Counter
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Protocol
from uuid import UUID

import psycopg
from psycopg_pool import ConnectionPool
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from kwamz_api.generators.apple_release import AppleReleases, ReleaseCache, ReleaseCatalog
from kwamz_api.generators.apple_release import cache_path as release_cache_path
from kwamz_api.generators.apple_search import (
    ApplePause,
    AppleSearch,
    SearchCache,
    SongSearch,
    cache_path,
    wait_for,
)
from kwamz_api.generators.dummy import DummyGenerator, title_key
from kwamz_api.generators.labels import LabelFilter, load_tags
from kwamz_api.generators.lookups import parse_uuid
from kwamz_api.generators.neighbours import (
    NO_MODEL,
    ArtistFilter,
    Candidate,
    Fallbacks,
    LocalNeighbours,
    Neighbours,
    PgNeighbours,
)
from kwamz_api.generators.replays import OwnerReplays, replayed_artists
from kwamz_api.generators.seeds import DEFAULT_FINDERS, FoundSeed, Personal, SeedFinder
from kwamz_api.generators.seeds.personal import MIN_GROUP
from kwamz_core.personal import PersonalPlaylists
from kwamz_core.radio import (
    RADIO_LENGTH,
    Catalog,
    GeneratorDeps,
    RadioGenerator,
    RadioResult,
    SeedStrategy,
)
from kwamz_core.replays import Replays
from kwamz_core.song_index import SongIndex, credit_parts
from kwamz_core.songs import Song, SongId, get_songs
from kwamz_core.titles import matching

log = logging.getLogger(__name__)

# hw2: fallbacks and the fill no longer rank by popularity.
RERANKER_VERSION = "hw2"
# How many more songs than missing to ask the dummy for, so the fill can be spaced out.
FILL_FACTOR = 3

__all__ = ["Candidate", "Item2VecGenerator", "Item2VecSettings", "novelty", "rerank"]


class Item2VecSettings(BaseSettings):
    """Tuning knobs, from ITEM2VEC_* environment variables."""

    model_config = SettingsConfigDict(env_prefix="ITEM2VEC_", env_file=".env", extra="ignore")

    # The local song index folder (`python -m kwamz_ml.item2vec index`), e.g.
    # data/item2vec-index/item2vec-2026-12-02. Unset: neighbours come from songs.embedding.
    index_dir: Path | None = None

    candidates: int = 500
    # When `candidates` can't fill the radio, look this far down before giving up.
    widen_to: int = 2000
    similarity_weight: float = 1.0
    # Per artist: (likes + library_add_weight x adds - bans) / (same, all positive, + 1).
    affinity_weight: float = 0.2
    # An "add to Apple Music" counts as this many likes (the design's strongest positive).
    library_add_weight: float = 2.0
    # Bonus for less-played songs, scaled by how well they fit (see `score`). 0 turns it off.
    discovery_weight: float = 0.1
    # Trust floor: only songs with at least this many distinct ListenBrainz listeners get
    # the discovery bonus (fewer, or unknown, can look obscure from one person's habits).
    # They can still be picked, on similarity. 0 turns the floor off.
    discovery_min_listeners: int = Field(default=0, ge=0)
    # No artist twice within this many consecutive slots.
    artist_spacing: int = 3
    # Fallback query vectors are averaged over at most this many artists / songs.
    fallback_artists: int = 10
    fallback_songs: int = 50
    # With the local index and Apple Music set up: how many of the nearest songs without
    # an Apple ID to look up on Apple by artist + title per radio (0 turns it off), and
    # how long a radio waits for those answers (late ones are cached for the next radio).
    apple_search_neighbours: int = 40
    apple_search_budget_s: float = 3.0
    # With the local index and Apple Music set up: how long a radio waits for the seed's
    # release ("fallback_release"); a late answer is cached for the next radio. 0: off.
    apple_release_budget_s: float = 2.0

    # The owner's playlists (`python -m kwamz_pipeline.personal playlists`), e.g.
    # data/personal, and the owner's app user id: only the owner's radios use them, for
    # seeds outside the model ("fallback_personal"). Needs index_dir. Unset: not used.
    personal_dir: Path | None = None
    personal_owner: UUID | None = None
    # The stand-in averages the songs sharing the most playlists with the seed, at most
    # this many, and is dropped if its cosine to the seed artist's songs is below this.
    personal_group: int = Field(default=25, ge=MIN_GROUP)
    personal_min_artist_similarity: float = 0.5
    # Replays (`python -m kwamz_pipeline.personal replays`, replays.json in personal_dir):
    # each song the owner played to the end on at least 5 days counts as this much of a
    # like for its artist, in the owner's radios only. Off unless `replays`; the
    # `baseline_replays` radio method always has it. Needs index_dir and personal_owner.
    replays: bool = False
    replays_weight: float = 0.5

    # Label filter (MusicBrainz artist genre tags, see kwamz_api.generators.labels): off
    # for normal radios unless `labels`; the `baseline_labels` radio method always has it.
    # `labels_path`: artist_tags.parquet from `python -m kwamz_pipeline.musicbrainz tags`.
    labels: bool = False
    labels_path: Path | None = None
    # Version match, by title (kwamz_core.titles): an instrumental seed gets only
    # instrumentals and any other seed none; live versions only when the seed is one. Off
    # for normal radios unless set; the `baseline_versions` radio method always has it.
    # A radio it makes short stays short.
    versions: bool = False
    labels_min_votes: int = Field(default=1, ge=1)
    labels_min_similarity: float = 0.15
    # Discogs styles for artists without MusicBrainz genre tags: artist_styles.parquet
    # from `python -m kwamz_pipeline.discogs styles`. Unset (or missing): MusicBrainz only.
    # An artist needs at least `labels_discogs_min_records` records with a style.
    labels_discogs_path: Path | None = None
    labels_discogs_min_records: int = Field(default=2, ge=1)


def artist_key(artist: str) -> str:
    return artist.casefold().strip()


def novelty(listen_count: int, max_count: int) -> float:
    """1 for the least-played candidate, 0 for the most played (log scale)."""
    if max_count <= 0:
        return 0.0
    return 1.0 - math.log1p(max(listen_count, 0)) / math.log1p(max_count)


def reranker_version(settings: Item2VecSettings, has_listeners: bool = True) -> str:
    """RERANKER_VERSION, plus the trust floor when it's on (e.g. 'hw2-floor10'), marked
    '-nodata' when no song's listeners are known (then no song gets the bonus)."""
    floor = settings.discovery_min_listeners
    if floor <= 0:
        return RERANKER_VERSION
    return f"{RERANKER_VERSION}-floor{floor}" + ("" if has_listeners else "-nodata")


def radio_version(
    base: str,
    *,
    labels: bool = False,
    discogs: bool = False,
    replays: bool = False,
    versions: bool = False,
    scope: str | None = None,
) -> str:
    """The model and re-ranker (`base`), then what else shaped this radio, always in
    this order: e.g. 'item2vec-2026-12-02+hw2-floor10+labels+replays'. The label filter
    is 'labels-dc' when Discogs styles were loaded as the fallback (`discogs`); an
    artist scope (`ArtistScope.version`, e.g. 'similar') comes last."""
    steps = (
        ("labels-dc" if discogs else "labels", labels),
        ("replays", replays),
        ("versions", versions),
        (scope or "", scope is not None),
    )
    return base + "".join(f"+{name}" for name, on in steps if on)


class ArtistScope(Protocol):
    """Limits a radio to songs by some artists (a radio method's, e.g. similar artists).
    Candidates then come only from those artists, and a short radio stays short."""

    version: str  # added to model_version, e.g. 'similar'

    def artists(
        self, conn: psycopg.Connection, seed: Song, own_artist: str | None
    ) -> frozenset[str]:
        """The artist MBIDs this seed's radio may use (empty: none). `own_artist`: the
        artist MBID on the seed's own index row, when the model knows the seed."""
        ...


def trusted(c: Candidate, min_listeners: int) -> bool:
    """Whether enough people played it for its obscurity to mean something."""
    return min_listeners <= 0 or (c.listeners is not None and c.listeners >= min_listeners)


def score(
    c: Candidate, affinity: dict[str, float], max_count: int, settings: Item2VecSettings
) -> float:
    fit = max(c.similarity, 0.0)
    # Only songs that fit get much of the bonus: an obscure but unrelated song gains
    # nothing, an obscure song as close as the hits gains up to the full weight. Songs
    # too few people played (below the trust floor) get none.
    discovery = (
        settings.discovery_weight * fit * novelty(c.listen_count, max_count)
        if trusted(c, settings.discovery_min_listeners)
        else 0.0
    )
    return (
        settings.similarity_weight * c.similarity
        + settings.affinity_weight * affinity.get(artist_key(c.artist), 0.0)
        + discovery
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


@cache
def _load_index(folder: Path, unmatched: bool = False) -> SongIndex:
    """Once per process: the index takes a few seconds and ~1.5 GB to load (plus ~1.1 GB
    with the unmatched songs' vectors, for Apple search)."""
    index = SongIndex.load(folder, unmatched=unmatched)
    log.info("song index %s: %d songs, %d playable", index.version, len(index), index.playable)
    return index


@cache
def _load_personal(folder: Path) -> PersonalPlaylists:
    playlists = PersonalPlaylists.load(folder)
    log.info("personal: %d playlists, %d songs", len(playlists.sizes), len(playlists.songs))
    return playlists


def personal_from(settings: Item2VecSettings) -> Personal | None:
    if settings.personal_dir is None:
        return None
    if settings.personal_owner is None:
        log.warning("ITEM2VEC_PERSONAL_DIR is set without ITEM2VEC_PERSONAL_OWNER: not used")
        return None
    return Personal(
        owner=settings.personal_owner,
        playlists=_load_personal(settings.personal_dir.resolve()),
        group=settings.personal_group,
        min_artist_similarity=settings.personal_min_artist_similarity,
    )


_replays_lock = threading.Lock()


@cache
def _find_replays(replays: Replays, index: SongIndex) -> Counter[str]:
    artists = replayed_artists(replays, index)
    log.info(
        "replays: %d songs, %d in the model, %d artists",
        len(replays.songs),
        artists.total(),
        len(artists),
    )
    return artists


def _replayed_artists(replays: Replays, index: SongIndex) -> Counter[str]:
    """Once per process and index (~10 s for thousands of songs), on the owner's first
    radio; other owner radios wait for it, nothing else does."""
    with _replays_lock:
        return _find_replays(replays, index)


def replays_from(settings: Item2VecSettings, neighbours: Neighbours) -> OwnerReplays | None:
    """The owner's replayed songs' artists, when `replays` is on and it can work. The
    file is read here (quick); its songs are found in the index on first use."""
    if not settings.replays:
        return None
    if settings.personal_dir is None or settings.personal_owner is None:
        log.warning("ITEM2VEC_REPLAYS needs ITEM2VEC_PERSONAL_DIR and _OWNER: not used")
        return None
    if not isinstance(neighbours, LocalNeighbours):
        log.warning("ITEM2VEC_REPLAYS needs ITEM2VEC_INDEX_DIR: not used")
        return None
    try:
        replays = Replays.load(settings.personal_dir.resolve())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log.warning("ITEM2VEC_REPLAYS: %s: not used", exc)
        return None
    index = neighbours.index
    return OwnerReplays(settings.personal_owner, lambda: _replayed_artists(replays, index))


def replayed_keys(artists: Counter[str]) -> Counter[str]:
    """Per artist key, how many replayed songs credit them: the whole credit and each
    name in it ("A feat. B" counts for "a feat. b", "a" and "b"), once per song."""
    keys: Counter[str] = Counter()
    for credit, songs in artists.items():
        for key in {artist_key(credit), *(artist_key(p) for p in credit_parts(credit))}:
            keys[key] += songs
    return keys


_searches: dict[tuple[Path, int], AppleSearch] = {}
_searches_lock = threading.Lock()
# One per catalog: a 429 from any radio-time lookup pauses them all.
_pauses: dict[int, ApplePause] = {}


def _pause(catalog: object) -> ApplePause:
    return _pauses.setdefault(id(catalog), ApplePause())


def _apple_search(path: Path, catalog: SongSearch) -> AppleSearch:
    """Once per process (and catalog): its thread pool and cache are shared by radios."""
    with _searches_lock:
        key = (path, id(catalog))
        if key not in _searches:
            _searches[key] = AppleSearch(catalog, SearchCache(path), pause=_pause(catalog))
        return _searches[key]


_releases: dict[tuple[Path, int], AppleReleases] = {}


def _apple_releases(path: Path, catalog: ReleaseCatalog, budget_s: float) -> AppleReleases:
    """Once per process (and catalog), like `_apple_search`."""
    with _searches_lock:
        key = (path, id(catalog))
        if key not in _releases:
            _releases[key] = AppleReleases(
                catalog, ReleaseCache(path), budget_s, pause=_pause(catalog)
            )
        return _releases[key]


def close_searches() -> None:
    """On API shutdown: drop queued Apple lookups."""
    with _searches_lock:
        for search in _searches.values():
            search.close()
        _searches.clear()
        for releases in _releases.values():
            releases.close()
        _releases.clear()
        _pauses.clear()


def labels_from(settings: Item2VecSettings) -> LabelFilter:
    """Without the tag file (unset or missing), nothing is filtered."""
    path = settings.labels_path
    tags = None
    if path is None:
        log.warning("label filter on without ITEM2VEC_LABELS_PATH: nothing is filtered")
    elif not path.is_file():
        log.warning("label filter: %s not found, nothing is filtered", path)
    else:
        discogs = settings.labels_discogs_path
        if discogs is not None and not discogs.is_file():
            log.warning("label filter: %s not found, MusicBrainz tags only", discogs)
            discogs = None
        tags = load_tags(
            path.resolve(),
            settings.labels_min_votes,
            discogs.resolve() if discogs else None,
            settings.labels_discogs_min_records,
        )
    return LabelFilter(tags, settings.labels_min_similarity)


def neighbours_from(
    settings: Item2VecSettings,
    catalog: Catalog | SongSearch | ReleaseCatalog | None = None,
    finders: Sequence[SeedFinder] | None = None,
) -> Neighbours:
    """The local index when there is one, else the database. Seed finders other than
    the default ones (`finders`) need the local index."""
    if settings.index_dir is None:
        if finders is not None:
            raise ValueError("these seed finders need the local song index (ITEM2VEC_INDEX_DIR)")
        if settings.personal_dir is not None:
            log.warning("ITEM2VEC_PERSONAL_DIR needs ITEM2VEC_INDEX_DIR: not used")
        return PgNeighbours()
    folder = settings.index_dir.resolve()
    search = None
    if isinstance(catalog, SongSearch) and settings.apple_search_neighbours > 0:
        path = cache_path(folder, catalog.storefront)
        search = _apple_search(path, catalog)
    releases = None
    if isinstance(catalog, ReleaseCatalog) and settings.apple_release_budget_s > 0:
        path = release_cache_path(folder, catalog.storefront)
        releases = _apple_releases(path, catalog, settings.apple_release_budget_s)
    return LocalNeighbours(
        _load_index(folder, unmatched=search is not None),
        finders=DEFAULT_FINDERS if finders is None else finders,
        search=search,
        search_neighbours=settings.apple_search_neighbours,
        personal=personal_from(settings),
        releases=releases,
    )


class Item2VecGenerator:
    def __init__(
        self,
        deps: GeneratorDeps,
        settings: Item2VecSettings | None = None,
        fill: RadioGenerator | None = None,
        neighbours: Neighbours | None = None,
        labels: LabelFilter | None = None,
        replays: OwnerReplays | None = None,
        scope: ArtistScope | None = None,
    ) -> None:
        self._pool: ConnectionPool = deps.pool
        self._scope = scope
        self._settings = settings or Item2VecSettings()
        self._labels = labels or (labels_from(self._settings) if self._settings.labels else None)
        # Charts are what everyone plays: never the way to fill a discovery radio.
        self._fill = fill or DummyGenerator(deps, charts=False)
        self._neighbours = neighbours or neighbours_from(self._settings, deps.catalog)
        self._replays = replays or replays_from(self._settings, self._neighbours)
        # The item2vec model plus the re-ranker, e.g. 'item2vec-2026-11-25+hw2'. Read on
        # every generate (a publish switches the active model while the API runs), so it
        # names the model behind the latest radio.
        has_listeners = self._neighbours.has_listeners
        if self._settings.discovery_min_listeners > 0 and not has_listeners:
            log.warning(
                "ITEM2VEC_DISCOVERY_MIN_LISTENERS=%d but no listener counts (needs the local"
                " index with a current listeners.parquet): no song gets the discovery bonus",
                self._settings.discovery_min_listeners,
            )
        self._reranker = reranker_version(self._settings, has_listeners)
        self.version = f"{NO_MODEL}+{self._reranker}"

    @property
    def neighbours(self) -> Neighbours:
        return self._neighbours

    @property
    def fallbacks(self) -> Fallbacks:
        return Fallbacks(self._settings.fallback_artists, self._settings.fallback_songs)

    def generate(
        self,
        user_id: UUID,
        seed: Song,
        n: int = RADIO_LENGTH,
        exclude: frozenset[SongId] = frozenset(),
    ) -> RadioResult:
        return self.generate_traced(user_id, seed, n, exclude)[0]

    def generate_traced(
        self,
        user_id: UUID,
        seed: Song,
        n: int = RADIO_LENGTH,
        exclude: frozenset[SongId] = frozenset(),
    ) -> tuple[RadioResult, FoundSeed | None]:
        """`generate`, plus the query vector the radio started from (None: none found)."""
        strategy: SeedStrategy | None = None
        query: FoundSeed | None = None
        picked: list[Candidate] = []
        filtered = False  # by the label filter, an artist scope or the version match
        s = self._settings
        exclude = exclude | {seed.id}
        with self._pool.connection() as conn:
            base = f"{self._neighbours.model_version(conn)}+{self._reranker}"
            version = self.version = base
            query = self._neighbours.query_vector(conn, seed, self.fallbacks, user_id)
            if query is not None:
                strategy, vector = query.strategy, query.vector
                keep = self._label_filter(conn, seed, query.artist_mbid)
                affinity, replayed = self._affinity(conn, user_id)
                labelled = keep is not None
                artists: frozenset[str] | None = None
                if self._scope is not None:
                    artists = self._scope.artists(conn, seed, query.artist_mbid)
                    keep = _both(keep, artists)
                kind = matching(seed.title) if s.versions else None
                filtered = keep is not None or kind is not None
                version = self.version = radio_version(
                    base,
                    labels=labelled,
                    discogs=labelled and self._labels is not None and self._labels.uses_discogs,
                    replays=replayed,
                    versions=s.versions,
                    scope=self._scope.version if self._scope is not None else None,
                )
                candidates = _kept(
                    keep,
                    self._neighbours.nearest(
                        conn, vector, exclude, s.candidates, artists, versions=kind
                    ),
                )
                # Once per radio: the widened pass below reuses what Apple search found.
                budget = wait_for(s.apple_search_budget_s)
                found = self._neighbours.searched(
                    conn, vector, exclude, candidates, n, budget, keep, versions=kind
                )
                ranked = rerank(seed, [*candidates, *found], affinity, s, n)
                if len(ranked) < n and s.widen_to > s.candidates:
                    # Too few close songs left (bans, a strict method): look further down.
                    candidates = _kept(
                        keep,
                        self._neighbours.nearest(
                            conn, vector, exclude, s.widen_to, artists, versions=kind
                        ),
                    )
                    ranked = rerank(seed, [*candidates, *found], affinity, s, n)
                by_id = {c.id: c for c in [*candidates, *found]}
                picked = self._neighbours.store(conn, [by_id[i] for i in ranked])
                picked = _unique(picked, exclude)
        tracks = [c.id for c in picked]
        # A radio the label filter, a scope or the version match made short stays
        # short: the fill isn't filtered.
        if len(tracks) < n and not filtered:
            tracks = self._fill_up(user_id, seed, n, exclude, picked)
        # Nothing in item2vec space to go on: the radio is the dummy's, which starts from
        # the seed's artist.
        result = RadioResult(
            tracks=tracks, seed_strategy=strategy or "fallback_artist", model_version=version
        )
        return result, query

    def _label_filter(
        self, conn: psycopg.Connection, seed: Song, own_artist: str | None
    ) -> ArtistFilter | None:
        """Whether a candidate's artist fits the seed's labels; None when nothing is
        filtered (labels off, no tag file, the seed artist has no tags). `own_artist`:
        the artist MBID on the seed's own index row, used when the seed has none (its
        name may be shared by several MusicBrainz artists)."""
        if self._labels is None:
            return None
        if seed.artist_mbid is None and (mbid := parse_uuid(own_artist)) is not None:
            seed = seed.model_copy(update={"artist_mbid": mbid})
        outcome, seed_labels = self._labels.seed_tags(conn, seed)
        if seed_labels is None:
            log.info("label filter: %s for %r, nothing filtered", outcome, seed.artist)
            return None
        labels = self._labels
        return lambda artist_mbid: labels.keeps(seed_labels, artist_mbid)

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
        artist's songs first, and the extra ones (similar artists) are what lets spacing
        mix them in instead of ending the radio on a block of one artist."""
        missing = n - len(picked)
        log.info("item2vec found %d of %d songs; filling from the dummy", len(picked), n)
        more = self._fill.generate(
            user_id, seed, missing * FILL_FACTOR, exclude | {c.id for c in picked}
        )
        with self._pool.connection() as conn:
            songs = get_songs(conn, more.tracks)
        extra = [
            Candidate(s.id, s.title, s.artist, 0.0, 0) for i in more.tracks if (s := songs.get(i))
        ]
        spaced = space_out(seed, [*picked, *extra], self._settings.artist_spacing, n)
        return [c.id for c in spaced]

    def _affinity(self, conn: psycopg.Connection, user_id: UUID) -> tuple[dict[str, float], bool]:
        """Per artist: (positive - bans) / (positive + bans + 1), in (-1, 1), where
        positive = likes + `library_add_weight` x songs added to Apple Music, plus for
        the owner with replays on, `replays_weight` x their songs played on many days
        (`replayed_keys`: every credited name). Also whether replays counted."""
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
        replays = self._replays
        keys = replayed_keys(replays.load()) if replays and replays.owner == user_id else {}
        for key, songs in keys.items():
            positive[key] = positive.get(key, 0) + self._settings.replays_weight * songs
        affinity = {
            a: (positive.get(a, 0) - bans.get(a, 0)) / (positive.get(a, 0) + bans.get(a, 0) + 1)
            for a in positive.keys() | bans.keys()
        }
        return affinity, bool(keys)


def _both(keep: ArtistFilter | None, artists: frozenset[str]) -> ArtistFilter:
    """The label filter (if any) and the scope's artists."""
    if keep is None:
        return lambda artist_mbid: artist_mbid in artists
    labels = keep
    return lambda artist_mbid: artist_mbid in artists and labels(artist_mbid)


def _kept(keep: ArtistFilter | None, candidates: list[Candidate]) -> list[Candidate]:
    return candidates if keep is None else [c for c in candidates if keep(c.artist_mbid)]


def _unique(picked: Sequence[Candidate], exclude: frozenset[SongId]) -> list[Candidate]:
    """Stored picks can land on one `songs` row (MusicBrainz duplicates sharing an Apple
    song) or on an excluded one: keep each row once, never an excluded one."""
    seen: set[SongId] = set()
    kept: list[Candidate] = []
    for c in picked:
        if c.id not in seen and c.id not in exclude:
            seen.add(c.id)
            kept.append(c)
    return kept


def build(deps: GeneratorDeps) -> Item2VecGenerator:
    return Item2VecGenerator(deps)
