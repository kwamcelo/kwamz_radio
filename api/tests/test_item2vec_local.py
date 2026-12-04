"""Item2VecGenerator over the local song index: songs outside `songs` become playable
picks, seeds are found by Apple ID or ISRC (and linked), nothing ranks by popularity.

Index rows are synthetic clusters (see test_item2vec_generator); each test writes its
own index and uses its own Apple IDs, so tests sharing the database stay apart.
"""

import math
import random
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
import pytest
from psycopg import sql
from psycopg_pool import ConnectionPool

from kwamz_api.generators.item2vec import Item2VecGenerator, Item2VecSettings, neighbours_from
from kwamz_api.generators.methods import NoFill, baseline, has_local_index, stand_in
from kwamz_api.generators.neighbours import LocalNeighbours, PgNeighbours
from kwamz_api.generators.seeds import (
    DEFAULT_FINDERS,
    STAND_IN_FINDERS,
    Fallbacks,
    FoundSeed,
    SeedContext,
    SeedFinder,
    StandIn,
    known,
    measure_stand_in,
)
from kwamz_core.embeddings import EMBEDDING_DIM
from kwamz_core.radio import GeneratorDeps, RadioGenerator, RadioResult
from kwamz_core.song_index import SongIndex
from kwamz_core.songs import Song, SongId, get_songs
from kwamz_core.testing.generator_contract import GeneratorCase, GeneratorContract
from kwamz_core.testing.song_index import write_index


def direction(rng: random.Random) -> list[float]:
    v = [rng.gauss(0, 1) for _ in range(EMBEDDING_DIM)]
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v]


def near(centre: list[float], rng: random.Random, noise: float = 0.05) -> list[float]:
    return [x + rng.gauss(0, noise / math.sqrt(EMBEDDING_DIM)) for x in centre]


class World:
    """Builds an index; `songs` rows only for what a test says exists in the app."""

    def __init__(self, tmp_path: Path, db: psycopg.Connection) -> None:
        self.tmp_path = tmp_path
        self.db = db
        self.rng = random.Random(7)
        self.tag = uuid.uuid4().hex[:6]
        self.items: list[dict[str, Any]] = []
        self.vectors: list[list[float]] = []

    def item(self, name: str, artist: str, vector: list[float], **extra: Any) -> int:
        row = len(self.items)
        self.items.append(
            {
                "key": str(uuid.uuid4()),
                "mbid": None,
                "title": f"{name} {self.tag}",
                "artist": f"{artist} {self.tag}",
                "apple_id": f"{self.tag}-{row}",
                "listens": 10,
            }
            | extra
        )
        self.items[row]["mbid"] = self.items[row]["mbid"] or self.items[row]["key"]
        self.vectors.append(vector)
        return row

    def cluster(self, name: str, centre: list[float], count: int, artists: int = 5, **extra: Any):
        return [
            self.item(
                f"{name} {i}", f"{name} Artist {i % artists}", near(centre, self.rng), **extra
            )
            for i in range(count)
        ]

    def generator(
        self, pool: ConnectionPool, fill: RadioGenerator | None = None, **settings: Any
    ) -> Item2VecGenerator:
        folder = write_index(
            self.tmp_path / "index", self.items, self.vectors, version=f"item2vec-{self.tag}"
        )
        return Item2VecGenerator(
            GeneratorDeps(pool=pool, catalog=None),
            Item2VecSettings(**settings),
            fill=fill,
            neighbours=LocalNeighbours(SongIndex.load(folder)),
        )

    def app_song(self, title: str, artist: str, **columns: Any) -> Song:
        """A `songs` row, as in-app search creates them (Apple data, no MBID)."""
        cols = {"title": f"{title} {self.tag}", "artist": f"{artist} {self.tag}"} | columns
        query = sql.SQL("insert into songs ({}) values ({}) returning id").format(
            sql.SQL(", ").join(map(sql.Identifier, cols)),
            sql.SQL(", ").join(sql.Placeholder() * len(cols)),
        )
        row = self.db.execute(query, list(cols.values())).fetchone()
        assert row is not None
        return get_songs(self.db, [row[0]])[row[0]]


@pytest.fixture
def pool(db_url: str) -> Iterator[ConnectionPool]:
    with ConnectionPool[psycopg.Connection](db_url, min_size=1, max_size=4) as p:
        yield p


@pytest.fixture
def db(db_url: str) -> Iterator[psycopg.Connection]:
    with psycopg.connect(db_url, autocommit=True) as conn:
        yield conn


@pytest.fixture
def world(tmp_path: Path, db: psycopg.Connection) -> World:
    return World(tmp_path, db)


def stored(db: psycopg.Connection, tracks: list[SongId]) -> list[Song]:
    found = get_songs(db, tracks)
    return [found[t] for t in tracks]


class TestLocalItem2VecContract(GeneratorContract):
    @pytest.fixture
    def case(self, db_url: str, world: World, pool: ConnectionPool) -> GeneratorCase:
        centre = direction(world.rng)
        world.cluster("Near", centre, 40)
        seed_row = world.item("Seed", "Seed Artist", near(centre, world.rng))
        seed = world.app_song("Seed", "Seed Artist", apple_id=world.items[seed_row]["apple_id"])
        return GeneratorCase(world.generator(pool), seed, db_url)


def test_an_apple_only_seed_is_found_linked_and_its_neighbours_get_rows(
    world: World, pool: ConnectionPool, db: psycopg.Connection
) -> None:
    a, b = direction(world.rng), direction(world.rng)
    near_rows = world.cluster("Near", a, 25)
    world.cluster("Far", b, 25)
    seed_row = world.item("Composure 2", "Odeal", near(a, world.rng), isrc="QZHN51943257")
    seed = world.app_song("Composure 2", "Odeal", apple_id=world.items[seed_row]["apple_id"])
    gen = world.generator(pool)

    result = gen.generate(uuid.uuid4(), seed)

    assert result.seed_strategy == "direct"
    assert result.model_version == f"item2vec-{world.tag}+hw2"
    songs = stored(db, result.tracks)
    assert all(s.title.startswith("Near ") for s in songs)
    by_apple = {world.items[r]["apple_id"]: world.items[r] for r in near_rows}
    for s in songs:  # rows made from the index, with the model's MBID
        item = by_apple[s.apple_id or ""]
        assert (s.title, str(s.mbid)) == (item["title"], item["mbid"])
    # the seed row now carries the MBID the model knows it by
    assert str(get_songs(db, [seed.id])[seed.id].mbid) == world.items[seed_row]["mbid"]


def test_a_seed_is_found_by_isrc_when_its_apple_id_differs(
    world: World, pool: ConnectionPool, db: psycopg.Connection
) -> None:
    a = direction(world.rng)
    world.cluster("Near", a, 25)
    world.item("Seed", "Seed Artist", near(a, world.rng), isrc=f"QZ{world.tag.upper()}0001")
    seed = world.app_song(
        "Seed (Mixed)", "Seed Artist", apple_id=f"other-{world.tag}", isrc=f"qz{world.tag}0001"
    )

    result = world.generator(pool).generate(uuid.uuid4(), seed)

    assert result.seed_strategy == "direct"
    assert all(s.title.startswith("Near ") for s in stored(db, result.tracks))


def test_banned_and_unplayable_songs_never_come_back(
    world: World, pool: ConnectionPool, db: psycopg.Connection
) -> None:
    a = direction(world.rng)
    near_rows = world.cluster("Near", a, 30)
    world.cluster("Hidden", a, 10, apple_id=None)  # not on Apple
    seed_row = world.item("Seed", "Seed Artist", near(a, world.rng))
    seed = world.app_song("Seed", "Seed Artist", apple_id=world.items[seed_row]["apple_id"])
    banned_item = world.items[near_rows[0]]
    banned = world.app_song("Banned", "Someone", apple_id=banned_item["apple_id"])

    result = world.generator(pool).generate(
        uuid.uuid4(), seed, exclude=frozenset({banned.id, seed.id})
    )

    apple_ids = {s.apple_id for s in stored(db, result.tracks)}
    assert banned_item["apple_id"] not in apple_ids
    assert seed.apple_id not in apple_ids
    assert all(t.startswith("Near ") for t in (s.title for s in stored(db, result.tracks)))


def test_a_merged_recording_and_its_successor_play_once(
    world: World, pool: ConnectionPool, db: psycopg.Connection
) -> None:
    a = direction(world.rng)
    world.cluster("Near", a, 25)
    dup = world.item("Twice", "Dup Artist", near(a, world.rng, 0.001), apple_id=f"dup-{world.tag}")
    world.item("Twice", "Dup Artist", near(a, world.rng, 0.001), apple_id=f"dup-{world.tag}",
               mbid=world.items[dup]["mbid"])  # fmt: skip
    seed_row = world.item("Seed", "Seed Artist", a)
    seed = world.app_song("Seed", "Seed Artist", apple_id=world.items[seed_row]["apple_id"])

    result = world.generator(pool).generate(uuid.uuid4(), seed)

    apple_ids = [s.apple_id for s in stored(db, result.tracks)]
    assert apple_ids.count(f"dup-{world.tag}") == 1


def test_unknown_seed_falls_back_to_its_artist_by_name(
    world: World, pool: ConnectionPool, db: psycopg.Connection
) -> None:
    a, b = direction(world.rng), direction(world.rng)
    world.cluster("Own", a, 5, artists=1)  # "Own Artist 0 <tag>"
    world.cluster("Near", a, 25)
    world.cluster("Far", b, 25)
    seed = world.app_song("New Single", "Own Artist 0", apple_id=f"new-{world.tag}")

    result = world.generator(pool).generate(uuid.uuid4(), seed)

    assert result.seed_strategy == "fallback_artist"
    assert not [s for s in stored(db, result.tracks) if s.title.startswith("Far ")]


def test_genre_fallback_averages_the_genre_not_its_hits(
    world: World, pool: ConnectionPool, db: psycopg.Connection
) -> None:
    a, b = direction(world.rng), direction(world.rng)
    genre = f"UK Afroswing {world.tag}"
    world.cluster("Niche", a, 30, genres=[genre], listens=5)
    # A few huge hits share the genre but sit elsewhere: they must not steer the radio.
    world.cluster("Hit", b, 3, genres=[genre], listens=1_000_000)
    world.cluster("Other", b, 25, genres=["Pop"])
    seed = world.app_song("Unknown", "Nobody", apple_id=f"u-{world.tag}", genres=[genre, "Music"])

    result = world.generator(pool).generate(uuid.uuid4(), seed)

    assert result.seed_strategy == "fallback_genre"
    titles = [s.title for s in stored(db, result.tracks)]
    assert sum(t.startswith("Niche ") for t in titles) >= 15


def test_index_is_loaded_from_settings(world: World, pool: ConnectionPool) -> None:
    world.cluster("Near", direction(world.rng), 3)
    world.generator(pool)  # writes the folder
    neighbours = neighbours_from(Item2VecSettings(index_dir=world.tmp_path / "index"))
    assert isinstance(neighbours, LocalNeighbours)
    assert neighbours.index.version == f"item2vec-{world.tag}"
    assert isinstance(neighbours_from(Item2VecSettings(index_dir=None)), PgNeighbours)


def test_too_few_close_songs_makes_it_look_further_before_coming_up_short(
    world: World, pool: ConnectionPool, db: psycopg.Connection
) -> None:
    a = direction(world.rng)
    world.cluster("Near", a, 30)
    seed_row = world.item("Seed", "Seed Artist", a)
    seed = world.app_song("Seed", "Seed Artist", apple_id=world.items[seed_row]["apple_id"])

    wider = world.generator(pool, fill=NoFill(), candidates=5, widen_to=50)
    assert len(wider.generate(uuid.uuid4(), seed).tracks) == 20

    # nothing further to look: a method without fill shows the radio short
    short = world.generator(pool, fill=NoFill(), candidates=5, widen_to=0)
    tracks = short.generate(uuid.uuid4(), seed).tracks
    assert len(tracks) == 5
    assert all(s.title.startswith("Near ") for s in stored(db, tracks))


def test_a_new_seed_finder_slots_in_before_the_fallbacks(
    world: World, pool: ConnectionPool, db: psycopg.Connection, tmp_path: Path
) -> None:
    a, b = direction(world.rng), direction(world.rng)
    world.cluster("Near", a, 25)
    world.cluster("Artist", b, 25, artists=1)  # every song by "Artist Artist 0"
    seed = world.app_song("Unknown", "Artist Artist 0", apple_id=f"unknown-{world.tag}")
    folder = write_index(tmp_path / "index", world.items, world.vectors, version="item2vec-x")
    index = SongIndex.load(folder)

    def stand_in(ctx: SeedContext) -> FoundSeed | None:
        return FoundSeed("fallback_artist", np.asarray(a, dtype=np.float32))

    gen = Item2VecGenerator(
        GeneratorDeps(pool=pool, catalog=None),
        neighbours=LocalNeighbours(index, finders=(known.in_index, stand_in, *DEFAULT_FINDERS)),
    )

    tracks = gen.generate(uuid.uuid4(), seed).tracks

    assert all(s.title.startswith("Near ") for s in stored(db, tracks))


def test_a_forced_stand_in_never_uses_the_seed_it_knows(
    world: World, pool: ConnectionPool, db: psycopg.Connection, tmp_path: Path
) -> None:
    a, c = direction(world.rng), direction(world.rng)
    own = world.cluster("Own", a, 5, artists=1)  # "Own Artist 0 <tag>"
    world.cluster("Near", a, 25)
    world.cluster("Odd", c, 25)
    seed_row = world.item("Seed", "Own Artist 0", c)  # sounds unlike the artist's others
    seed = world.app_song("Seed", "Own Artist 0", apple_id=world.items[seed_row]["apple_id"])
    folder = write_index(tmp_path / "index", world.items, world.vectors, version="item2vec-x")
    index = SongIndex.load(folder)

    def radio(finders: tuple[SeedFinder, ...]) -> RadioResult:
        neighbours = LocalNeighbours(index, finders=finders)
        gen = Item2VecGenerator(GeneratorDeps(pool=pool, catalog=None), neighbours=neighbours)
        return gen.generate(uuid.uuid4(), seed)

    known_radio, forced = radio(DEFAULT_FINDERS), radio(STAND_IN_FINDERS)

    assert known_radio.seed_strategy == "direct"
    assert forced.seed_strategy == "fallback_artist"
    # the artist's other songs, not the seed, make the stand-in: it sounds like them
    assert not [s for s in stored(db, forced.tracks) if s.title.startswith("Odd ")]
    measured = measure_stand_in(SeedContext(db, seed, index, FALLBACKS), STAND_IN_FINDERS)
    assert measured.strategy == "fallback_artist"
    assert measured.closeness == pytest.approx(cosine(c, index.mean_vector(np.asarray(own))))
    assert measured.closeness is not None and measured.closeness < 0.5

    unknown = world.app_song("Unknown", "Own Artist 0", apple_id=f"unknown-{world.tag}")
    measured = measure_stand_in(SeedContext(db, unknown, index, FALLBACKS), STAND_IN_FINDERS)
    assert measured == StandIn("fallback_artist", None)

    nobody = world.app_song("Lost", "Nobody", apple_id=f"lost-{world.tag}")
    measured = measure_stand_in(SeedContext(db, nobody, index, FALLBACKS), STAND_IN_FINDERS)
    assert measured == StandIn(None, None)


FALLBACKS = Fallbacks(10, 50)


def cosine(a: Any, b: Any) -> float:
    assert b is not None
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_a_stand_in_leaves_out_every_row_that_is_the_seed(
    world: World, db: psycopg.Connection, tmp_path: Path
) -> None:
    a, c = direction(world.rng), direction(world.rng)
    own = world.cluster("Own", a, 5, artists=1)  # "Own Artist 0 <tag>"
    isrc = f"QZ{world.tag}".upper()
    seed_row = world.item("Seed", "Own Artist 0", c, isrc=isrc)
    apple_id = world.items[seed_row]["apple_id"]
    # a merged recording on the same Apple song, and another release with the same ISRC
    merged = world.item("Seed", "Own Artist 0", c, apple_id=apple_id)
    twin = world.item("Seed (Remaster)", "Own Artist 0", c, isrc=isrc)
    seed = world.app_song("Seed", "Own Artist 0", mbid=world.items[seed_row]["key"])
    index = SongIndex.load(write_index(tmp_path / "index", world.items, world.vectors))

    ctx = SeedContext(db, seed, index, FALLBACKS)
    measured = measure_stand_in(ctx, STAND_IN_FINDERS)

    assert sorted(ctx.own_rows().tolist()) == [seed_row, merged, twin]
    assert measured.closeness == pytest.approx(cosine(c, index.mean_vector(np.asarray(own))))


def test_a_normal_fallback_radio_uses_the_same_vector_as_before(
    world: World, db: psycopg.Connection, tmp_path: Path
) -> None:
    a = direction(world.rng)
    world.cluster("Own", a, 5, artists=1)
    seed = world.app_song("New Single", "Own Artist 0", apple_id=f"new-{world.tag}")
    index = SongIndex.load(write_index(tmp_path / "index", world.items, world.vectors))

    found = LocalNeighbours(index).query_vector(db, seed, FALLBACKS)

    assert found is not None
    strategy, vector = found
    assert strategy == "fallback_artist"
    expected = index.mean_vector(index.artist_rows(artist=f"Own Artist 0 {world.tag}"))
    np.testing.assert_array_equal(vector, expected)


def test_the_stand_in_method_builds_with_the_stand_in_finders(
    world: World, pool: ConnectionPool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.cluster("Near", direction(world.rng), 3)
    folder = write_index(tmp_path / "index", world.items, world.vectors)
    monkeypatch.setenv("ITEM2VEC_INDEX_DIR", str(folder))
    deps = GeneratorDeps(pool=pool, catalog=None)

    forced, plain = stand_in.METHOD.build(deps), baseline.METHOD.build(deps)

    assert has_local_index()
    assert isinstance(forced, Item2VecGenerator) and isinstance(plain, Item2VecGenerator)
    assert isinstance(forced._neighbours, LocalNeighbours)
    assert forced._neighbours.finders == STAND_IN_FINDERS
    assert isinstance(plain._neighbours, LocalNeighbours)
    assert plain._neighbours.finders == DEFAULT_FINDERS


def test_other_seed_finders_need_the_local_index() -> None:
    with pytest.raises(ValueError, match="ITEM2VEC_INDEX_DIR"):
        neighbours_from(Item2VecSettings(index_dir=None), STAND_IN_FINDERS)
