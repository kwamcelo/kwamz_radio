"""Item2VecGenerator: the shared contract, neighbours, every fallback branch, the re-ranker.

Embeddings are synthetic: each test draws its own random "cluster centres" (random
directions in 64-d are nearly orthogonal) and puts songs close to them, so tests sharing
the session database don't pick each other's songs.
"""

import math
import random
import uuid
from collections.abc import Iterator
from dataclasses import dataclass

import psycopg
import pytest
from psycopg_pool import ConnectionPool

from kwamz_api.generators import load_generator
from kwamz_api.generators.item2vec import (
    Candidate,
    Item2VecGenerator,
    Item2VecSettings,
    novelty,
    rerank,
    score,
)
from kwamz_api.settings import Settings
from kwamz_core.embeddings import EMBEDDING_DIM, to_pgvector
from kwamz_core.radio import GeneratorDeps
from kwamz_core.songs import Song, SongId, get_songs
from kwamz_core.testing.generator_contract import GeneratorCase, GeneratorContract

type Vector = list[float]


def direction(rng: random.Random) -> Vector:
    v = [rng.gauss(0, 1) for _ in range(EMBEDDING_DIM)]
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v]


def near(centre: Vector, rng: random.Random, noise: float = 0.05) -> Vector:
    return [x + rng.gauss(0, noise / math.sqrt(EMBEDDING_DIM)) for x in centre]


@dataclass
class Data:
    """Arranges songs, artists and a model in the test database."""

    db: psycopg.Connection
    rng: random.Random
    tag: str

    def song(
        self,
        title: str,
        artist: str,
        embedding: Vector | None = None,
        *,
        playable: bool = True,
        artist_mbid: uuid.UUID | None = None,
        genres: list[str] | None = None,
        listen_count: int = 0,
    ) -> Song:
        row = self.db.execute(
            "insert into songs (title, artist, apple_id, artist_mbid, genres, embedding,"
            " listen_count) values (%s, %s, %s, %s, %s, %s::vector, %s) returning id",
            (
                f"{title} {self.tag}",
                f"{artist} {self.tag}",
                f"a{uuid.uuid4().hex[:12]}" if playable else None,
                artist_mbid,
                genres or [],
                to_pgvector(embedding) if embedding is not None else None,
                listen_count,
            ),
        ).fetchone()
        assert row is not None
        return get_songs(self.db, [row[0]])[row[0]]

    def cluster(
        self,
        name: str,
        centre: Vector,
        count: int,
        artists: int = 5,
        *,
        playable: bool = True,
        genres: list[str] | None = None,
    ) -> list[Song]:
        return [
            self.song(
                f"{name} {i}",
                f"{name} Artist {i % artists}",
                near(centre, self.rng),
                playable=playable,
                genres=genres,
            )
            for i in range(count)
        ]

    def artist(self, name: str, tags: list[str] | None = None) -> uuid.UUID:
        mbid = uuid.uuid4()
        self.db.execute(
            "insert into artists (mbid, name, mb_tags) values (%s, %s, %s)",
            (mbid, f"{name} {self.tag}", [f"{t} {self.tag}" for t in tags or []]),
        )
        return mbid

    def similar(self, artist: uuid.UUID, other: uuid.UUID, rank: int = 0) -> None:
        self.db.execute(
            "insert into similar_artists (artist_mbid, similar_artist_mbid, source, score, rank)"
            " values (%s, %s, 'listenbrainz', 1, %s)",
            (artist, other, rank),
        )

    def user(self) -> uuid.UUID:
        user_id = uuid.uuid4()
        self.db.execute("insert into auth.users (id) values (%s)", (user_id,))
        self.db.execute("insert into users (id) values (%s)", (user_id,))
        return user_id


@pytest.fixture
def pool(db_url: str) -> Iterator[ConnectionPool]:
    with ConnectionPool[psycopg.Connection](db_url, min_size=1, max_size=4) as p:
        yield p


@pytest.fixture
def db(db_url: str) -> Iterator[psycopg.Connection]:
    with psycopg.connect(db_url, autocommit=True) as conn:
        yield conn


@pytest.fixture
def data(db: psycopg.Connection) -> Data:
    return Data(db, random.Random(), uuid.uuid4().hex[:6])


@pytest.fixture
def model(db: psycopg.Connection) -> Iterator[str]:
    """A freshly activated item2vec model version, deactivated afterwards."""
    version = f"item2vec-test-{uuid.uuid4().hex[:6]}"
    with db.transaction():
        db.execute("update model_versions set is_active = false where kind = 'item2vec'")
        db.execute(
            "insert into model_versions (id, kind, is_active) values (%s, 'item2vec', true)",
            (version,),
        )
    yield version
    db.execute("update model_versions set is_active = false where id = %s", (version,))


@pytest.fixture
def generator(pool: ConnectionPool) -> Item2VecGenerator:
    return Item2VecGenerator(GeneratorDeps(pool=pool, catalog=None))


def titles(pool: ConnectionPool, tracks: list[SongId]) -> list[str]:
    with pool.connection() as conn:
        found = get_songs(conn, tracks)
    return [found[t].title for t in tracks]


# --- the shared contract ---------------------------------------------------------------


class TestItem2VecContract(GeneratorContract):
    @pytest.fixture
    def case(
        self, db_url: str, data: Data, model: str, generator: Item2VecGenerator
    ) -> GeneratorCase:
        centre = direction(data.rng)
        data.cluster("Near", centre, 30)
        seed = data.song("Seed", "Seed Artist", near(centre, data.rng))
        return GeneratorCase(generator, seed, db_url)


def test_version_names_the_active_model(
    data: Data, model: str, generator: Item2VecGenerator
) -> None:
    assert generator.version == "item2vec-none+hw2"  # until the first radio
    generator.generate(uuid.uuid4(), data.song("Seed", "Seed Artist"))
    assert generator.version == f"{model}+hw2"


# --- direct: nearest neighbours --------------------------------------------------------


def test_neighbours_of_the_seed_come_from_its_cluster(
    data: Data, model: str, generator: Item2VecGenerator, pool: ConnectionPool
) -> None:
    a, b = direction(data.rng), direction(data.rng)
    data.cluster("A", a, 25, artists=10)
    data.cluster("B", b, 25, artists=10)
    seed = data.song("Seed", "Seed Artist", near(a, data.rng))

    result = generator.generate(uuid.uuid4(), seed)

    assert result.seed_strategy == "direct"
    assert result.model_version == f"{model}+hw2"
    assert len(result.tracks) == 20
    assert all(t.startswith("A ") for t in titles(pool, result.tracks))


def test_skips_unplayable_and_excluded_songs(
    data: Data, model: str, generator: Item2VecGenerator, pool: ConnectionPool
) -> None:
    centre = direction(data.rng)
    unplayable = data.cluster("Unplayable", centre, 10, playable=False)
    playable = data.cluster("Playable", centre, 30)
    seed = data.song("Seed", "Seed Artist", near(centre, data.rng))
    banned = frozenset(s.id for s in playable[:5])

    result = generator.generate(uuid.uuid4(), seed, exclude=banned)

    assert not {s.id for s in unplayable} & set(result.tracks)
    assert not banned & set(result.tracks)
    assert all(t.startswith("Playable ") for t in titles(pool, result.tracks))


# --- fallbacks -------------------------------------------------------------------------


def test_fallback_artist_uses_the_mean_of_the_artists_songs(
    data: Data, model: str, generator: Item2VecGenerator, pool: ConnectionPool
) -> None:
    a, b = direction(data.rng), direction(data.rng)
    data.song("Own 1", "Seed Artist", near(a, data.rng))
    data.song("Own 2", "Seed Artist", near(a, data.rng))
    data.cluster("A", a, 25, artists=10)
    data.cluster("B", b, 25, artists=10)
    seed = data.song("Seed", "Seed Artist")  # no embedding

    result = generator.generate(uuid.uuid4(), seed)

    assert result.seed_strategy == "fallback_artist"
    picked = titles(pool, result.tracks)
    assert {t for t in picked if t.startswith("Own")} == {f"Own 1 {data.tag}", f"Own 2 {data.tag}"}
    assert all(t.startswith(("A ", "Own ")) for t in picked)


def test_fallback_similar_artist(
    data: Data, model: str, generator: Item2VecGenerator, pool: ConnectionPool
) -> None:
    a, b = direction(data.rng), direction(data.rng)
    seed_artist = data.artist("Seed Artist")
    similar = data.artist("Similar Artist")
    data.similar(seed_artist, similar)
    data.song("Similar 1", "Similar Artist", near(b, data.rng), artist_mbid=similar)
    data.cluster("A", a, 25, artists=10)
    data.cluster("B", b, 25, artists=10)
    seed = data.song("Seed", "Seed Artist", artist_mbid=seed_artist)

    result = generator.generate(uuid.uuid4(), seed)

    assert result.seed_strategy == "fallback_similar_artist"
    assert all(t.startswith(("B ", "Similar ")) for t in titles(pool, result.tracks))


def test_fallback_similar_artist_finds_the_artist_mbid_by_name(
    data: Data, model: str, generator: Item2VecGenerator
) -> None:
    """Apple-only seeds have no artist MBID; the `artists` row with that name supplies it."""
    b = direction(data.rng)
    seed_artist = data.artist("Seed Artist")
    similar = data.artist("Similar Artist")
    data.similar(seed_artist, similar)
    data.song("Similar 1", "Similar Artist", near(b, data.rng), artist_mbid=similar)
    data.cluster("B", b, 25, artists=10)
    seed = data.song("Seed", "Seed Artist")

    assert generator.generate(uuid.uuid4(), seed).seed_strategy == "fallback_similar_artist"


def test_fallback_genre_from_musicbrainz_tags(
    data: Data, model: str, generator: Item2VecGenerator, pool: ConnectionPool
) -> None:
    a, b = direction(data.rng), direction(data.rng)
    seed_artist = data.artist("Seed Artist", tags=["shoegaze", "dream pop", "rock"])
    closest = data.artist("Tag Twin", tags=["shoegaze", "dream pop"])
    loose = data.artist("Rock Band", tags=["rock"])
    for i in range(3):
        data.song(f"Twin {i}", "Tag Twin", near(a, data.rng), artist_mbid=closest)
    data.song("Rock 1", "Rock Band", near(b, data.rng), artist_mbid=loose)
    data.cluster("A", a, 25, artists=10)
    seed = data.song("Seed", "Seed Artist", artist_mbid=seed_artist)

    settings = Item2VecSettings(fallback_artists=1)  # only the artist sharing most tags
    gen = Item2VecGenerator(GeneratorDeps(pool=pool, catalog=None), settings)
    result = gen.generate(uuid.uuid4(), seed)

    assert result.seed_strategy == "fallback_genre"
    assert all(t.startswith(("A ", "Twin ")) for t in titles(pool, result.tracks))


def test_fallback_genre_from_apple_genres(
    data: Data, model: str, generator: Item2VecGenerator, pool: ConnectionPool
) -> None:
    a, b = direction(data.rng), direction(data.rng)
    jazz = f"Jazz {data.tag}"
    data.cluster("A", a, 25, artists=10, genres=[jazz, "Music"])
    data.cluster("B", b, 25, artists=10, genres=["Music"])
    seed = data.song("Seed", "Seed Artist", genres=[jazz, "Music"])

    result = generator.generate(uuid.uuid4(), seed)

    assert result.seed_strategy == "fallback_genre"
    assert all(t.startswith("A ") for t in titles(pool, result.tracks))


def artists_of(pool: ConnectionPool, tracks: list[SongId]) -> list[str]:
    with pool.connection() as conn:
        found = get_songs(conn, tracks)
    return [found[t].artist for t in tracks]


def assert_spaced(artists: list[str], spacing: int = 3) -> None:
    for i in range(len(artists) - spacing + 1):
        window = artists[i : i + spacing]
        assert len(set(window)) == spacing, f"artist repeated within {spacing} slots: {window}"


def test_no_vector_at_all_fills_from_the_dummy_spaced_out(
    data: Data, model: str, generator: Item2VecGenerator, pool: ConnectionPool
) -> None:
    for i in range(10):
        data.song(f"Own {i}", "Seed Artist")  # known songs, none with an embedding
    for i in range(20):
        data.song(f"Other {i}", f"Other Artist {i % 5}")
    seed = data.song("Seed", "Seed Artist")

    result = generator.generate(uuid.uuid4(), seed)

    assert result.seed_strategy == "fallback_artist"
    assert result.model_version == f"{model}+hw2"
    assert len(result.tracks) == len(set(result.tracks)) == 20
    artists = artists_of(pool, result.tracks)
    # The dummy returns the seed artist's 10 songs first; spaced out, they are mixed in
    # with other artists' songs instead of forming a block.
    assert artists[0] == f"Seed Artist {data.tag}"
    assert artists.count(f"Seed Artist {data.tag}") == 7  # slots 0, 3, 6, ... 18
    assert_spaced(artists)


def test_too_few_neighbours_are_topped_up(
    data: Data, model: str, generator: Item2VecGenerator, pool: ConnectionPool
) -> None:
    centre = direction(data.rng)
    near_songs = data.cluster("Near", centre, 3)
    seed = data.song("Seed", "Seed Artist", near(centre, data.rng))
    settings = Item2VecSettings(candidates=3)
    gen = Item2VecGenerator(GeneratorDeps(pool=pool, catalog=None), settings)

    result = gen.generate(uuid.uuid4(), seed)

    assert result.seed_strategy == "direct"
    assert len(result.tracks) == len(set(result.tracks)) == 20
    assert set(result.tracks[:3]) == {s.id for s in near_songs}
    assert_spaced(artists_of(pool, result.tracks))


def test_spacing_holds_across_item2vec_picks_and_the_fill(
    data: Data, model: str, pool: ConnectionPool
) -> None:
    """Item2vec's last picks and the dummy's first songs share an artist: the fill is
    reordered so they don't end up next to each other."""
    centre = direction(data.rng)
    for i in range(2):
        data.song(f"Near {i}", "Seed Artist", near(centre, data.rng))
    for i in range(10):
        data.song(f"Own {i}", "Seed Artist")
    for i in range(20):
        data.song(f"Other {i}", f"Other Artist {i % 5}")
    seed = data.song("Seed", "Seed Artist", near(centre, data.rng))
    gen = Item2VecGenerator(GeneratorDeps(pool=pool, catalog=None), Item2VecSettings(candidates=2))

    result = gen.generate(uuid.uuid4(), seed)

    assert len(result.tracks) == 20
    picked = titles(pool, result.tracks)
    assert {picked[0], picked[3]} == {f"Near 0 {data.tag}", f"Near 1 {data.tag}"}
    assert_spaced(artists_of(pool, result.tracks))


# --- the re-ranker against the database: like/ban affinity -----------------------------


def test_banned_artists_sink_and_liked_artists_rise(
    data: Data, db: psycopg.Connection, model: str, generator: Item2VecGenerator
) -> None:
    centre = direction(data.rng)
    songs = data.cluster("Song", centre, 40, artists=10)
    seed = data.song("Seed", "Seed Artist", near(centre, data.rng))
    user = data.user()
    liked = data.song("Liked", "Song Artist 3")
    banned = data.song("Banned", "Song Artist 7")
    db.execute("insert into likes (user_id, song_id) values (%s, %s)", (user, liked.id))
    db.execute("insert into bans (user_id, song_id) values (%s, %s)", (user, banned.id))

    tracks = generator.generate(user, seed, n=10).tracks
    by_id = {s.id: s.artist for s in songs}
    artists = [by_id[t] for t in tracks]

    assert f"Song Artist 3 {data.tag}" in artists[:2]
    assert f"Song Artist 7 {data.tag}" not in artists


def test_adding_to_apple_music_counts_as_a_stronger_like(
    data: Data, db: psycopg.Connection, model: str, pool: ConnectionPool
) -> None:
    centre = direction(data.rng)
    songs = data.cluster("Song", centre, 40, artists=10)
    seed = data.song("Seed", "Seed Artist", near(centre, data.rng))
    user = data.user()
    liked = data.song("Liked", "Song Artist 3")
    added = data.song("Added", "Song Artist 5")
    db.execute("insert into likes (user_id, song_id) values (%s, %s)", (user, liked.id))
    for _ in range(2):  # a retried upload: still one song added
        db.execute(
            "insert into events (user_id, song_id, type, client_ts)"
            " values (%s, %s, 'add_to_library', now())",
            (user, added.id),
        )
    by_id = {s.id: s.artist for s in songs}

    def first_two(settings: Item2VecSettings) -> list[str]:
        gen = Item2VecGenerator(GeneratorDeps(pool=pool, catalog=None), settings)
        return [by_id[t] for t in gen.generate(user, seed, n=2).tracks]

    # like: 1 / 2 = 0.5; add (2 likes' worth): 2 / 3 = 0.67
    assert first_two(Item2VecSettings()) == [
        f"Song Artist 5 {data.tag}",
        f"Song Artist 3 {data.tag}",
    ]
    assert first_two(Item2VecSettings(library_add_weight=0))[0] == f"Song Artist 3 {data.tag}"


# --- the re-ranker on its own ----------------------------------------------------------

SEED = Song(id=uuid.uuid4(), title="Seed", artist="Seed Artist")


def cand(
    title: str,
    artist: str,
    similarity: float = 0.8,
    listen_count: int = 100,
    listeners: int | None = None,
) -> Candidate:
    return Candidate(uuid.uuid4(), title, artist, similarity, listen_count, listeners=listeners)


def picked_titles(
    candidates: list[Candidate],
    settings: Item2VecSettings | None = None,
    affinity: dict[str, float] | None = None,
    n: int = 20,
) -> list[str]:
    by_id = {c.id: c.title for c in candidates}
    tracks = rerank(SEED, candidates, affinity or {}, settings or Item2VecSettings(), n)
    return [by_id[t] for t in tracks]


def test_orders_by_similarity() -> None:
    cands = [cand("Low", "A", 0.5), cand("High", "B", 0.9), cand("Mid", "C", 0.7)]
    assert picked_titles(cands) == ["High", "Mid", "Low"]


def test_no_artist_twice_within_three_slots() -> None:
    cands = (
        [cand(f"A{i}", "A", 0.9 - i / 100) for i in range(4)]
        + [cand(f"B{i}", "B", 0.8 - i / 100) for i in range(4)]
        + [cand(f"C{i}", "C", 0.7 - i / 100) for i in range(4)]
    )
    picked = picked_titles(cands)
    artists = [t[0] for t in picked]
    assert picked[:6] == ["A0", "B0", "C0", "A1", "B1", "C1"]
    for i in range(len(artists) - 2):
        assert len(set(artists[i : i + 3])) == 3


def test_spacing_gives_way_rather_than_running_short() -> None:
    cands = [cand(f"A{i}", "A", 0.9 - i / 100) for i in range(5)]
    assert picked_titles(cands) == ["A0", "A1", "A2", "A3", "A4"]


def test_spacing_is_configurable() -> None:
    cands = [cand(f"A{i}", "A", 0.9 - i / 100) for i in range(2)] + [cand("B0", "B", 0.5)]
    assert picked_titles(cands, Item2VecSettings(artist_spacing=1)) == ["A0", "A1", "B0"]


def test_skips_other_versions_of_the_seed_and_of_picked_songs() -> None:
    cands = [
        cand("Seed (Live)", "Seed Artist", 0.99),
        cand("Hit", "A", 0.9),
        cand("Hit - Single Version", "A", 0.89),
        cand("Hit", "B", 0.5),  # same title, other artist: a different song
    ]
    assert picked_titles(cands) == ["Hit", "Hit"]


def test_affinity_moves_artists() -> None:
    cands = [cand("Liked", "Fave", 0.70), cand("Plain", "Other", 0.75), cand("Bad", "Ban", 0.8)]
    affinity = {"fave": 0.5, "ban": -0.5}
    assert picked_titles(cands, affinity=affinity) == ["Liked", "Plain", "Bad"]


def test_discovery_favours_less_played_songs_that_fit() -> None:
    hit = cand("Hit", "A", similarity=0.80, listen_count=100_000)
    gem = cand("Gem", "B", similarity=0.78, listen_count=10)
    assert picked_titles([hit, gem], Item2VecSettings(discovery_weight=0)) == ["Hit", "Gem"]
    assert picked_titles([hit, gem]) == ["Gem", "Hit"]


def test_discovery_does_not_rescue_songs_that_do_not_fit() -> None:
    hit = cand("Hit", "A", similarity=0.80, listen_count=100_000)
    unrelated = cand("Unrelated", "B", similarity=0.20, listen_count=1)
    assert picked_titles([hit, unrelated], Item2VecSettings(discovery_weight=1.0)) == [
        "Hit",
        "Unrelated",
    ]


def test_trust_floor_keeps_the_bonus_from_songs_too_few_people_played() -> None:
    floor = Item2VecSettings(discovery_min_listeners=10)
    hit = cand("Hit", "A", similarity=0.80, listen_count=100_000, listeners=5_000)
    gem = cand("Gem", "B", similarity=0.78, listen_count=10, listeners=10)
    fluke = cand("Fluke", "C", similarity=0.78, listen_count=10, listeners=9)
    unknown = cand("Unknown", "D", similarity=0.77, listen_count=10)
    # Off (the default): every less-played song that fits gets the bonus.
    assert picked_titles([hit, gem, fluke, unknown])[-1] == "Hit"
    # On: only songs with enough listeners; the rest are still picked, on similarity.
    assert picked_titles([hit, fluke, unknown], floor) == ["Hit", "Fluke", "Unknown"]
    assert picked_titles([hit, gem], floor) == ["Gem", "Hit"]


def test_without_listener_data_the_floor_warns_and_says_so_in_the_version(
    pool: ConnectionPool, caplog: pytest.LogCaptureFixture
) -> None:
    deps = GeneratorDeps(pool=pool, catalog=None)  # database neighbours: no listeners
    plain = Item2VecGenerator(deps, Item2VecSettings())
    assert plain.version.endswith("+hw2")
    assert "no listener counts" not in caplog.text

    floored = Item2VecGenerator(deps, Item2VecSettings(discovery_min_listeners=10))

    assert floored.version.endswith("+hw2-floor10-nodata")
    assert "no listener counts" in caplog.text


def test_scores_without_the_floor_are_unchanged() -> None:
    settings = Item2VecSettings()
    for c in [cand("A", "A", 0.83, 7), cand("B", "B", -0.2, 3), cand("C", "C", 0.61, 90_000)]:
        fit = max(c.similarity, 0.0)
        before = (
            settings.similarity_weight * c.similarity
            + settings.affinity_weight * 0.3
            + settings.discovery_weight * fit * novelty(c.listen_count, 100_000)
        )
        assert score(c, {"a": 0.3, "b": 0.3, "c": 0.3}, 100_000, settings) == before


def test_baseline_floor10_builds_with_a_floor_of_10(pool: ConnectionPool) -> None:
    from kwamz_api.generators.methods import METHODS

    gen = METHODS["baseline_floor10"].build(GeneratorDeps(pool=pool, catalog=None))

    assert isinstance(gen, Item2VecGenerator)
    assert gen._settings.discovery_min_listeners == 10  # pyright: ignore[reportPrivateUsage]
    assert (
        METHODS["baseline"].build(GeneratorDeps(pool=pool, catalog=None)).version.endswith("+hw2")
    )


def test_novelty_is_log_scaled() -> None:
    assert novelty(100_000, 100_000) == 0
    assert novelty(0, 100_000) == 1
    assert 0.5 < novelty(100, 100_000) < 0.65
    assert novelty(5, 0) == 0


def test_settings_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ITEM2VEC_DISCOVERY_WEIGHT", "0.3")
    monkeypatch.setenv("ITEM2VEC_ARTIST_SPACING", "4")
    monkeypatch.setenv("ITEM2VEC_DISCOVERY_MIN_LISTENERS", "10")
    settings = Item2VecSettings()
    assert (settings.discovery_weight, settings.artist_spacing) == (0.3, 4)
    assert settings.discovery_min_listeners == 10
    monkeypatch.delenv("ITEM2VEC_DISCOVERY_MIN_LISTENERS")
    assert Item2VecSettings().discovery_min_listeners == 0


# --- config ----------------------------------------------------------------------------


def test_switchable_by_config_and_dummy_stays_default(pool: ConnectionPool) -> None:
    deps = GeneratorDeps(pool=pool, catalog=None)
    assert isinstance(load_generator("item2vec", deps), Item2VecGenerator)
    assert Settings.model_fields["radio_generator"].default == "dummy"
