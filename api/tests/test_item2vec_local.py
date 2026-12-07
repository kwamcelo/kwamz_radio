"""Item2VecGenerator over the local song index: songs outside `songs` become playable
picks, seeds are found by Apple ID or ISRC (and linked), nothing ranks by popularity.

Index rows are synthetic clusters (see test_item2vec_generator); each test writes its
own index and uses its own Apple IDs, so tests sharing the database stay apart.
"""

import json
import math
import random
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
import pytest
from psycopg import sql
from psycopg_pool import ConnectionPool

from kwamz_api.generators.apple_search import AppleSearch, SearchCache
from kwamz_api.generators.item2vec import (
    Item2VecGenerator,
    Item2VecSettings,
    close_searches,
    neighbours_from,
)
from kwamz_api.generators.labels import ArtistTags, LabelFilter
from kwamz_api.generators.methods import (
    NoFill,
    RadioMethod,
    baseline,
    forced_stand_in,
    has_local_index,
    has_personal,
    stand_in,
    stand_in_personal,
)
from kwamz_api.generators.neighbours import LocalNeighbours, PgNeighbours
from kwamz_api.generators.seeds import (
    DEFAULT_FINDERS,
    STAND_IN_FINDERS,
    Fallbacks,
    FoundSeed,
    SeedContext,
    SeedFinder,
    StandIn,
    by_name,
    is_seed_itself,
    known,
    measure_stand_in,
)
from kwamz_api.generators.seeds import personal as personal_finder
from kwamz_api.radio_checks import RadioChecks
from kwamz_core.embeddings import EMBEDDING_DIM
from kwamz_core.personal import PersonalPlaylists
from kwamz_core.radio import GeneratorDeps, RadioGenerator, RadioResult
from kwamz_core.song_index import SongIndex
from kwamz_core.songs import AppleSong, Song, SongId, get_songs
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

    def cluster(
        self,
        name: str,
        centre: list[float],
        count: int,
        artists: int = 5,
        noise: float = 0.05,
        **extra: Any,
    ) -> list[int]:
        return [
            self.item(
                f"{name} {i}",
                f"{name} Artist {i % artists}",
                near(centre, self.rng, noise),
                **extra,
            )
            for i in range(count)
        ]

    def generator(
        self,
        pool: ConnectionPool,
        fill: RadioGenerator | None = None,
        search: AppleSearch | None = None,
        labels: LabelFilter | None = None,
        listeners: list[int | None] | None = None,
        **settings: Any,
    ) -> Item2VecGenerator:
        folder = write_index(
            self.tmp_path / "index",
            self.items,
            self.vectors,
            version=f"item2vec-{self.tag}",
            listeners=listeners,
        )
        index = SongIndex.load(folder, unmatched=search is not None)
        config = Item2VecSettings(**settings)
        self.neighbours = LocalNeighbours(
            index, search=search, search_neighbours=config.apple_search_neighbours
        )
        return Item2VecGenerator(
            GeneratorDeps(pool=pool, catalog=None),
            config,
            fill=fill,
            neighbours=self.neighbours,
            labels=labels,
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


def test_a_seed_missed_by_id_is_found_by_name_and_its_most_listened_copy_wins(
    world: World, pool: ConnectionPool, db: psycopg.Connection
) -> None:
    a, b = direction(world.rng), direction(world.rng)
    world.cluster("Near", a, 25)
    world.cluster("Far", b, 25)
    # two copies in the model (no ISRC, so not playable), the album one far more listened
    world.item("Composure 2", "Odeal", near(b, world.rng), apple_id=None, listens=5)
    world.item("Composure 2 (feat. X)", "Odeal", near(a, world.rng), apple_id=None, listens=90)
    seed = world.app_song("Composure 2", "Odeal", apple_id=f"other-{world.tag}")

    result = world.generator(pool).generate(uuid.uuid4(), seed)

    assert result.seed_strategy == "direct"
    assert all(s.title.startswith("Near ") for s in stored(db, result.tracks))
    # a name match may be another recording: the seed row is not linked to it
    assert get_songs(db, [seed.id])[seed.id].mbid is None


def test_by_name_the_same_artists_beat_a_famous_credit_only_containing_them(
    world: World, pool: ConnectionPool, db: psycopg.Connection
) -> None:
    a, b = direction(world.rng), direction(world.rng)
    world.cluster("Near", a, 25)
    world.cluster("Far", b, 25)
    world.item("Stay", "Justin Bieber", near(b, world.rng), apple_id=None, listens=10_000)
    world.item("Stay", "The Kid LAROI & Justin Bieber", near(a, world.rng), apple_id=None,
               listens=50)  # fmt: skip
    seed = world.app_song("Stay", "The Kid LAROI & Justin Bieber", apple_id=f"s-{world.tag}")

    result = world.generator(pool).generate(uuid.uuid4(), seed)

    assert result.seed_strategy == "direct"
    assert all(s.title.startswith("Near ") for s in stored(db, result.tracks))


def test_by_name_a_copy_of_a_far_off_length_is_dropped(
    world: World, pool: ConnectionPool, db: psycopg.Connection
) -> None:
    a, b = direction(world.rng), direction(world.rng)
    world.cluster("Near", a, 25)
    world.cluster("Far", b, 25)
    world.item("Composure 2", "Odeal", near(b, world.rng), apple_id=None, listens=1000,
               duration_ms=400_000)  # an extended mix  # fmt: skip
    world.item("Composure 2", "Odeal", near(a, world.rng), apple_id=None, listens=5,
               duration_ms=209_000)  # fmt: skip
    seed = world.app_song("Composure 2", "Odeal", apple_id=f"c-{world.tag}", duration_ms=200_000)

    result = world.generator(pool).generate(uuid.uuid4(), seed)

    assert result.seed_strategy == "direct"
    assert all(s.title.startswith("Near ") for s in stored(db, result.tracks))


def test_a_by_name_miss_falls_through_to_the_artist(
    world: World, pool: ConnectionPool, db: psycopg.Connection
) -> None:
    a, b = direction(world.rng), direction(world.rng)
    world.cluster("Own", a, 5, artists=1)  # "Own Artist 0 <tag>"
    world.cluster("Near", a, 25)
    world.cluster("Far", b, 25)
    world.item("Composure 2", "Someone Else", near(b, world.rng), apple_id=None)
    seed = world.app_song("Composure 2", "Own Artist 0", apple_id=f"m-{world.tag}")

    result = world.generator(pool).generate(uuid.uuid4(), seed)

    assert result.seed_strategy == "fallback_artist"
    assert not any(s.title.startswith("Far ") for s in stored(db, result.tracks))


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


@pytest.mark.usefixtures("no_local_config")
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
    strategy, vector = found.strategy, found.vector
    assert strategy == "fallback_artist"
    expected = index.mean_vector(index.artist_rows(artist=f"Own Artist 0 {world.tag}"))
    np.testing.assert_array_equal(vector, expected)


def test_every_check_method_builds_with_its_finders_apple_search_and_playlists(
    world: World, pool: ConnectionPool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.cluster("Near", direction(world.rng), 3)
    folder = write_index(tmp_path / "index", world.items, world.vectors)
    personal = PersonalPlaylists.from_playlists([["1", "2"]]).save(tmp_path / "p").parent
    monkeypatch.setenv("ITEM2VEC_INDEX_DIR", str(folder))
    assert has_local_index()
    monkeypatch.setenv("ITEM2VEC_PERSONAL_DIR", str(personal))
    monkeypatch.setenv("ITEM2VEC_PERSONAL_OWNER", str(uuid.uuid4()))
    assert has_personal()
    deps = GeneratorDeps(pool=pool, catalog=FakeApple({}))  # type: ignore[arg-type]

    built = {
        name: m.build(deps)
        for name, m in (
            ("baseline", baseline.METHOD),
            ("stand_in", stand_in.METHOD),
            ("stand_in_personal", stand_in_personal.METHOD),
        )
    }

    finders = {}
    searches = set()
    for name, gen in built.items():
        assert isinstance(gen, Item2VecGenerator)
        assert isinstance(gen.neighbours, LocalNeighbours)
        assert gen.neighbours.personal is not None
        assert gen.neighbours.search is not None
        finders[name] = gen.neighbours.finders
        searches.add(id(gen.neighbours.search))
    assert len(searches) == 1  # one shared Apple search, so all radios see the same answers
    assert finders["baseline"] == DEFAULT_FINDERS
    assert finders["stand_in"] == stand_in.FINDERS
    assert personal_finder.playlist_stand_in not in stand_in.FINDERS
    assert finders["stand_in_personal"] == (personal_finder.playlist_stand_in, *stand_in.FINDERS)
    close_searches()


def test_a_forced_stand_in_skips_a_seed_found_by_name(
    world: World, db: psycopg.Connection, tmp_path: Path
) -> None:
    a, c = direction(world.rng), direction(world.rng)
    own = world.cluster("Own", a, 5, artists=1)  # "Own Artist 0 <tag>"
    named = world.item("Seed", "Own Artist 0", c)
    # In the app under an Apple ID the index doesn't have: found only by title + artist.
    seed = world.app_song("Seed", "Own Artist 0", apple_id=f"other-{world.tag}")
    neighbours = LocalNeighbours(
        SongIndex.load(write_index(tmp_path / "index", world.items, world.vectors))
    )
    index = neighbours.index

    found = neighbours.query_vector(db, seed, FALLBACKS)
    ctx = SeedContext(db, seed, index, FALLBACKS)
    measured = measure_stand_in(ctx, STAND_IN_FINDERS)

    assert found is not None and found.strategy == "direct"
    assert is_seed_itself(by_name.in_index)
    assert by_name.in_index not in STAND_IN_FINDERS
    assert ctx.own_row() == named
    assert measured.strategy == "fallback_artist"
    assert measured.closeness == pytest.approx(cosine(c, index.mean_vector(np.asarray(own))))


def test_other_seed_finders_need_the_local_index() -> None:
    with pytest.raises(ValueError, match="ITEM2VEC_INDEX_DIR"):
        neighbours_from(Item2VecSettings(index_dir=None), finders=STAND_IN_FINDERS)


class SpyNeighbours(LocalNeighbours):
    """Records every query vector a radio starts from."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.used: list[FoundSeed] = []

    def query_vector(self, *args: Any, **kwargs: Any) -> Any:
        found = super().query_vector(*args, **kwargs)
        if found is not None:
            self.used.append(found)
        return found


def check_service(
    folder: Path, pool: ConnectionPool, index: SongIndex, with_baseline: bool
) -> tuple[RadioChecks, list[SpyNeighbours]]:
    """A check with a real forced stand-in radio (and a real baseline one first in the
    shuffled order, when asked), on this index."""
    spies: list[SpyNeighbours] = []

    def forced(deps: GeneratorDeps, finders: Any) -> RadioGenerator:
        spies.append(SpyNeighbours(index, finders=finders))
        return Item2VecGenerator(deps, Item2VecSettings(), fill=NoFill(), neighbours=spies[-1])

    def plain(deps: GeneratorDeps) -> RadioGenerator:
        neighbours = LocalNeighbours(index)
        return Item2VecGenerator(deps, Item2VecSettings(), fill=NoFill(), neighbours=neighbours)

    methods = {"forced": forced_stand_in("forced", "test", forced, available=lambda: True)}
    if with_baseline:
        methods = {"baseline": RadioMethod("baseline", "test", plain), **methods}
    deps = GeneratorDeps(pool=pool, catalog=None)
    return RadioChecks(folder, deps, methods, shuffle=lambda _names: None), spies


def forced_radio(folder: Path, check: Any) -> dict[str, Any]:
    record = json.loads((folder / f"{check.id}.json").read_text())
    return next(r for r in record["radios"] if r["method"] == "forced")


def test_a_check_records_the_stand_in_its_radio_started_from(
    world: World, pool: ConnectionPool, db: psycopg.Connection, tmp_path: Path
) -> None:
    a, c = direction(world.rng), direction(world.rng)
    world.cluster("Own", a, 5, artists=1)
    world.cluster("Near", a, 25)
    seed_row = world.item("Seed", "Own Artist 0", c)
    seed = world.app_song("Seed", "Own Artist 0", apple_id=world.items[seed_row]["apple_id"])
    index = SongIndex.load(write_index(tmp_path / "index", world.items, world.vectors))
    service, spies = check_service(tmp_path / "checks", pool, index, with_baseline=False)

    check = service.create(db, uuid.uuid4(), seed, 20, frozenset())

    radio = forced_radio(tmp_path / "checks", check)
    [used] = spies[0].used
    strategy, vector = used.strategy, used.vector
    assert radio["seed_strategy"] == strategy == "fallback_artist"
    assert radio["stand_in_closeness"] == round(cosine(c, vector), 4)


def test_a_stand_in_radio_is_the_same_whether_or_not_baseline_ran(
    world: World, pool: ConnectionPool, db: psycopg.Connection, tmp_path: Path
) -> None:
    a, b = direction(world.rng), direction(world.rng)
    mbid = str(uuid.uuid4())
    # The seed artist's songs: by MBID they sound like "Near", by name also like "Far".
    world.cluster("Own", a, 5, artists=1, artist_mbid=mbid, apple_id=None)
    world.cluster("Own", b, 5, artists=1, apple_id=None)
    world.cluster("Near", a, 25)
    world.cluster("Far", b, 25)
    seed_row = world.item("Seed", "Own Artist 0", direction(world.rng), artist_mbid=mbid)
    # As the app has it: an Apple ID, no MBIDs. A baseline radio links the model's MBIDs
    # onto this row, after which the artist is found by MBID instead of by name.
    seed = world.app_song("Seed", "Own Artist 0", apple_id=world.items[seed_row]["apple_id"])
    index = SongIndex.load(write_index(tmp_path / "index", world.items, world.vectors))
    folder = tmp_path / "checks"

    def forced_songs(with_baseline: bool) -> list[str]:
        service, _ = check_service(folder, pool, index, with_baseline)
        return forced_radio(folder, service.create(db, uuid.uuid4(), seed, 20, frozenset()))[
            "songs"
        ]

    alone = forced_songs(with_baseline=False)
    with_baseline = forced_songs(with_baseline=True)  # baseline is "Radio 1"
    after_the_link = forced_songs(with_baseline=False)

    assert with_baseline == alone
    assert after_the_link != alone  # the link does change a stand-in: order matters


class FakeApple:
    """Apple search from a dict of term -> songs; never the network. While `gate` is
    clear, every search blocks on it (a slow Apple)."""

    storefront = "ca"

    def __init__(self, results: dict[str, list[AppleSong]]) -> None:
        self.results = results
        self.asked: list[str] = []
        self.gate = threading.Event()
        self.gate.set()

    def search_songs(self, term: str, limit: int = 25, offset: int = 0) -> list[AppleSong]:
        self.asked.append(term)
        self.gate.wait(5)
        return self.results.get(term, [])


def term(world: World, row: int) -> str:
    return f"{world.items[row]['artist']} {world.items[row]['title']}"


def on_apple(world: World, row: int, apple_id: str, duration_ms: int = 201_000) -> AppleSong:
    """How Apple spells the index song at `row` (artist in capitals)."""
    item = world.items[row]
    return AppleSong(
        apple_id=apple_id,
        title=item["title"],
        artist=item["artist"].upper(),
        duration_ms=duration_ms,
        isrc=f"QZ{row:010d}",
        genres=["Afrobeats"],
    )


@pytest.fixture
def searching(tmp_path: Path) -> Iterator[Callable[[FakeApple], AppleSearch]]:
    made: list[AppleSearch] = []

    def make(fake: FakeApple) -> AppleSearch:
        made.append(AppleSearch(fake, SearchCache(tmp_path / f"apple-search-{len(made)}.sqlite")))
        return made[-1]

    yield make
    for s in made:
        s.close()


def test_neighbours_without_an_apple_id_become_playable_through_apple_search(
    world: World,
    pool: ConnectionPool,
    db: psycopg.Connection,
    searching: Callable[[FakeApple], AppleSearch],
) -> None:
    a = direction(world.rng)
    world.cluster("Near", a, 30, noise=0.3)
    # Closest to the seed, but MusicBrainz has no ISRC for them: no Apple ID in the index.
    hidden = world.cluster("Hidden", a, 8, apple_id=None, duration_ms=200_000)
    seed_row = world.item("Seed", "Seed Artist", a)
    seed = world.app_song("Seed", "Seed Artist", apple_id=world.items[seed_row]["apple_id"])
    banned = world.app_song("Banned", "Someone", apple_id=f"found-{world.tag}-0")
    results = {
        term(world, r): [on_apple(world, r, f"found-{world.tag}-{i}")]
        for i, r in enumerate(hidden[:6])
    }
    too_long = on_apple(world, hidden[5], "too-long", duration_ms=260_000)
    results[term(world, hidden[5])] = [too_long]  # not a match
    # hidden[0] turns out to be the banned song; Apple doesn't know hidden[6:].
    fake = FakeApple(results)
    gen = world.generator(pool, search=searching(fake))

    result = gen.generate(uuid.uuid4(), seed, exclude=frozenset({banned.id}))

    songs = stored(db, result.tracks)
    found = {s.apple_id: s for s in songs if s.title.startswith("Hidden ")}
    assert set(found) == {f"found-{world.tag}-{i}" for i in range(1, 5)}
    assert set(fake.asked) == {term(world, r) for r in hidden}
    for i, row in enumerate(hidden[1:5], start=1):
        s = found[f"found-{world.tag}-{i}"]
        assert str(s.mbid) == world.items[row]["mbid"]
        # the songs row has Apple's data
        assert s.artist == world.items[row]["artist"].upper()
        assert (s.isrc, s.duration_ms, s.genres) == (f"QZ{row:010d}", 201_000, ["Afrobeats"])
    assert banned.apple_id not in {s.apple_id for s in songs}
    assert len(songs) == 20

    # Candidates keep the index's spelling (artist spacing, likes and bans go by it).
    neighbours = world.neighbours
    extra = neighbours.searched(db, np.asarray(a, np.float32), frozenset(), [], 20, 1.0)
    assert {c.artist for c in extra} <= {world.items[r]["artist"] for r in hidden}


def test_no_lookups_when_the_radio_has_enough_close_playable_songs(
    world: World,
    pool: ConnectionPool,
    db: psycopg.Connection,
    searching: Callable[[FakeApple], AppleSearch],
) -> None:
    a = direction(world.rng)
    world.cluster("Near", a, 60, noise=0.05)
    world.cluster("Hidden", a, 8, apple_id=None, noise=0.6)  # further than the 40th
    seed_row = world.item("Seed", "Seed Artist", a)
    seed = world.app_song("Seed", "Seed Artist", apple_id=world.items[seed_row]["apple_id"])
    fake = FakeApple({})

    world.generator(pool, search=searching(fake)).generate(uuid.uuid4(), seed)

    assert fake.asked == []


def test_one_wait_per_radio_even_when_it_looks_further_down(
    world: World,
    pool: ConnectionPool,
    db: psycopg.Connection,
    searching: Callable[[FakeApple], AppleSearch],
) -> None:
    a = direction(world.rng)
    world.cluster("Near", a, 30, noise=0.3)
    hidden = world.cluster("Hidden", a, 8, apple_id=None)
    seed_row = world.item("Seed", "Seed Artist", a)
    seed = world.app_song("Seed", "Seed Artist", apple_id=world.items[seed_row]["apple_id"])
    fake = FakeApple({})
    fake.gate.clear()  # Apple never answers in time
    gen = world.generator(
        pool,
        fill=NoFill(),
        search=searching(fake),
        candidates=5,
        widen_to=50,
        apple_search_budget_s=0.6,
    )

    start = time.monotonic()
    tracks = gen.generate(uuid.uuid4(), seed).tracks
    elapsed = time.monotonic() - start
    fake.gate.set()

    assert len(tracks) == 20  # widened to the playable songs
    assert 0.5 <= elapsed < 1.1  # one budget, not one per pass
    assert sorted(fake.asked) == sorted(term(world, r) for r in hidden)  # each asked once


def test_a_found_song_whose_mbid_row_cant_take_the_apple_id_plays_as_the_row_that_has_it(
    world: World,
    pool: ConnectionPool,
    db: psycopg.Connection,
    searching: Callable[[FakeApple], AppleSearch],
) -> None:
    a = direction(world.rng)
    world.cluster("Near", a, 30, noise=0.3)
    row = world.item("Hidden", "Hidden Artist", near(a, world.rng, 0.01), apple_id=None)
    mbid_only = world.app_song("Hidden", "Hidden Artist", mbid=world.items[row]["mbid"])
    owner = world.app_song("Hidden", "Hidden Artist", apple_id=f"owned-{world.tag}")
    seed_row = world.item("Seed", "Seed Artist", a)
    seed = world.app_song("Seed", "Seed Artist", apple_id=world.items[seed_row]["apple_id"])
    fake = FakeApple({term(world, row): [on_apple(world, row, f"owned-{world.tag}")]})

    tracks = world.generator(pool, search=searching(fake)).generate(uuid.uuid4(), seed).tracks

    assert owner.id in tracks
    assert mbid_only.id not in tracks


@pytest.mark.usefixtures("no_local_config")
def test_apple_search_is_on_when_apple_music_is_set_up(world: World, pool: ConnectionPool) -> None:
    world.cluster("Near", direction(world.rng), 3)
    world.generator(pool)  # writes the folder
    index_dir = world.tmp_path / "index"

    on = neighbours_from(Item2VecSettings(index_dir=index_dir), FakeApple({}))
    assert isinstance(on, LocalNeighbours) and on.search is not None
    assert on.search_neighbours == Item2VecSettings().apple_search_neighbours
    off = neighbours_from(
        Item2VecSettings(index_dir=index_dir, apple_search_neighbours=0), FakeApple({})
    )
    assert isinstance(off, LocalNeighbours) and off.search is None
    assert (world.tmp_path / "apple-search-ca.sqlite").exists()
    close_searches()


def test_candidates_carry_their_artist_mbid_for_the_label_filter(
    world: World, pool: ConnectionPool, db: psycopg.Connection
) -> None:
    centre = direction(world.rng)
    artist = str(uuid.uuid4())
    world.cluster("Near", centre, 3, artist_mbid=artist)
    world.generator(pool)

    found = world.neighbours.nearest(db, np.asarray(centre, np.float32), frozenset(), 3)

    assert [c.artist_mbid for c in found] == [artist] * 3


def test_the_label_filter_runs_before_apple_search_and_never_tops_up(
    world: World,
    pool: ConnectionPool,
    db: psycopg.Connection,
    searching: Callable[[FakeApple], AppleSearch],
) -> None:
    seed_artist, fits, other = (str(uuid.uuid4()) for _ in range(3))
    a = direction(world.rng)
    world.cluster("Fits", a, 5, noise=0.3, artist_mbid=fits)
    world.cluster("Other", a, 5, noise=0.3, artist_mbid=other)
    # Closer than any playable song, but without an Apple ID: Apple search territory.
    hidden_fits = world.cluster(
        "HiddenFits", a, 3, apple_id=None, duration_ms=200_000, artist_mbid=fits
    )
    hidden_other = world.cluster(
        "HiddenOther", a, 3, apple_id=None, duration_ms=200_000, artist_mbid=other
    )
    seed_row = world.item("Seed", "Seed Artist", a, artist_mbid=seed_artist)
    seed = world.app_song(
        "Seed", "Seed Artist", apple_id=world.items[seed_row]["apple_id"], artist_mbid=seed_artist
    )
    fake = FakeApple(
        {
            term(world, r): [on_apple(world, r, f"found-{world.tag}-{r}")]
            for r in [*hidden_fits, *hidden_other]
        }
    )
    tags = ArtistTags(
        {seed_artist: {"reggaeton": 1}, fits: {"reggaeton": 2}, other: {"afrobeats": 1}}, {}
    )
    gen = world.generator(
        pool,
        search=searching(fake),
        labels=LabelFilter(tags, 0.15),
        candidates=50,
        widen_to=50,
        apple_search_neighbours=40,
    )

    result = gen.generate(uuid.uuid4(), seed)

    assert result.model_version.endswith("+labels")
    assert sorted(fake.asked) == sorted(term(world, r) for r in hidden_fits)
    titles = [s.title for s in stored(db, result.tracks)]
    assert len(titles) == 8  # 5 + 3 found on Apple; short, and not topped up
    assert all(t.startswith(("Fits ", "HiddenFits ")) for t in titles)


def test_candidates_carry_their_distinct_listeners(
    world: World, db: psycopg.Connection, tmp_path: Path
) -> None:
    a = direction(world.rng)
    rows = world.cluster("Near", a, 3)
    listeners = [25, None, 3]
    folder = write_index(tmp_path / "index", world.items, world.vectors, listeners=listeners)
    neighbours = LocalNeighbours(SongIndex.load(folder))

    found = neighbours.nearest(db, np.asarray(a, np.float32), frozenset(), 3)

    assert {c.row: c.listeners for c in found} == dict(zip(rows, listeners, strict=True))


def test_with_listener_data_the_floor_is_named_without_nodata(
    world: World, pool: ConnectionPool, tmp_path: Path
) -> None:
    world.cluster("Near", direction(world.rng), 2)
    with_data = write_index(tmp_path / "a", world.items, world.vectors, listeners=[10, 3])
    without = write_index(tmp_path / "b", world.items, world.vectors)
    deps = GeneratorDeps(pool=pool, catalog=None)
    floor = Item2VecSettings(discovery_min_listeners=10)

    on = Item2VecGenerator(deps, floor, neighbours=LocalNeighbours(SongIndex.load(with_data)))
    off = Item2VecGenerator(deps, floor, neighbours=LocalNeighbours(SongIndex.load(without)))

    assert on.version.endswith("+hw2-floor10")
    assert off.version.endswith("+hw2-floor10-nodata")


def test_baseline_floor10_is_only_available_with_listener_data(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kwamz_api.generators.methods import METHODS
    from kwamz_core.song_index import LISTENERS_FILE

    available = METHODS["baseline_floor10"].available
    monkeypatch.delenv("ITEM2VEC_INDEX_DIR", raising=False)
    monkeypatch.chdir(tmp_path)  # no .env
    assert not available()  # no local index: database neighbours have no listeners

    world.cluster("Near", direction(world.rng), 2)
    folder = write_index(tmp_path / "index", world.items, world.vectors, version="item2vec-a")
    monkeypatch.setenv("ITEM2VEC_INDEX_DIR", str(folder))
    assert not available()  # no listeners.parquet

    write_index(folder, world.items, world.vectors, version="item2vec-a", listeners=[10, 3])
    assert available()
    assert SongIndex.load(folder).has_listeners

    stale = tmp_path / "stale"
    write_index(stale, world.items, world.vectors, version="item2vec-b", listeners=[10, 3])
    (folder / LISTENERS_FILE).write_bytes((stale / LISTENERS_FILE).read_bytes())
    assert not available()  # made for another model


def test_the_floor_and_the_label_filter_work_together(
    world: World, pool: ConnectionPool, db: psycopg.Connection
) -> None:
    seed_artist, fits, other = (str(uuid.uuid4()) for _ in range(3))
    a = direction(world.rng)
    world.cluster("Fits", a, 6, noise=0.3, artist_mbid=fits)
    world.cluster("Other", a, 6, noise=0.3, artist_mbid=other)
    seed_row = world.item("Seed", "Seed Artist", a, artist_mbid=seed_artist)
    seed = world.app_song(
        "Seed", "Seed Artist", apple_id=world.items[seed_row]["apple_id"], artist_mbid=seed_artist
    )
    tags = ArtistTags(
        {seed_artist: {"reggaeton": 1}, fits: {"reggaeton": 2}, other: {"afrobeats": 1}}, {}
    )
    listeners: list[int | None] = [50, 2, 50, None, 50, 2, *[50] * 6, 50]
    gen = world.generator(
        pool,
        labels=LabelFilter(tags, 0.15),
        listeners=listeners,
        discovery_min_listeners=10,
        candidates=50,
        widen_to=50,
    )

    result = gen.generate(uuid.uuid4(), seed)

    # floor first (part of the re-ranker), then the label filter
    assert result.model_version == f"item2vec-{world.tag}+hw2-floor10+labels"
    titles = [s.title for s in stored(db, result.tracks)]
    assert len(titles) == 6 and all(t.startswith("Fits ") for t in titles)


# --- the label filter's seed artist from the seed's own index row ----------------------


def label_world(world: World) -> tuple[str, str, str, int]:
    """Fitting and other neighbours, and a seed row whose artist only the index knows
    by MBID."""
    seed_artist, fits, other = (str(uuid.uuid4()) for _ in range(3))
    a = direction(world.rng)
    world.cluster("Fits", a, 5, noise=0.3, artist_mbid=fits)
    world.cluster("Other", a, 5, noise=0.3, artist_mbid=other)
    seed_row = world.item("Seed", "Seed Artist", a, artist_mbid=seed_artist)
    return seed_artist, fits, other, seed_row


def label_tags(
    seed_artist: str, fits: str, other: str, names: dict[str, str] | None = None
) -> LabelFilter:
    """No unique names by default: like "The Internet" (two MusicBrainz artists), the
    seed artist can't be found by name."""
    vectors = {seed_artist: {"reggaeton": 1.0}, fits: {"reggaeton": 2.0}, other: {"afrobeats": 1.0}}
    return LabelFilter(ArtistTags(vectors, names or {}), 0.15)


@pytest.mark.parametrize("found_by", ["apple_id", "mbid", "name"])
def test_a_seed_without_an_artist_mbid_is_filtered_by_its_index_rows_artist(
    world: World, pool: ConnectionPool, db: psycopg.Connection, found_by: str
) -> None:
    seed_artist, fits, other, seed_row = label_world(world)
    item = world.items[seed_row]
    ids = {
        "apple_id": {"apple_id": item["apple_id"]},
        # linked to the model's recording earlier, but never to its artist
        "mbid": {"apple_id": f"x-{world.tag}", "mbid": item["mbid"]},
        "name": {"apple_id": f"x-{world.tag}"},
    }[found_by]
    seed = world.app_song("Seed", "Seed Artist", **ids)
    assert seed.artist_mbid is None
    labels = label_tags(seed_artist, fits, other)
    gen = world.generator(pool, fill=NoFill(), labels=labels, candidates=50)

    result = gen.generate(uuid.uuid4(), seed)

    assert result.seed_strategy == "direct"
    assert result.model_version.endswith("+labels")
    titles = [s.title for s in stored(db, result.tracks)]
    assert len(titles) == 5 and all(t.startswith("Fits ") for t in titles)


def test_the_index_rows_artist_can_be_labelled_by_discogs(
    world: World, pool: ConnectionPool, db: psycopg.Connection
) -> None:
    seed_artist, fits, other, seed_row = label_world(world)
    seed = world.app_song("Seed", "Seed Artist", apple_id=world.items[seed_row]["apple_id"])
    styles = {seed_artist: {"Grime": 3.0}, fits: {"Grime": 2.0}, other: {"Afrobeat": 4.0}}
    labels = LabelFilter(ArtistTags({}, {}, discogs=styles), 0.15)
    gen = world.generator(pool, fill=NoFill(), labels=labels, candidates=50)

    result = gen.generate(uuid.uuid4(), seed)

    assert result.model_version.endswith("+labels-dc")
    titles = [s.title for s in stored(db, result.tracks)]
    assert len(titles) == 5 and all(t.startswith("Fits ") for t in titles)


def test_a_seeds_own_artist_mbid_still_comes_first(
    world: World, pool: ConnectionPool, db: psycopg.Connection
) -> None:
    seed_artist, fits, other, seed_row = label_world(world)
    # The app says the seed is by `other`: that wins over the index row's artist.
    seed = world.app_song(
        "Seed", "Seed Artist", apple_id=world.items[seed_row]["apple_id"], artist_mbid=other
    )
    labels = label_tags(seed_artist, fits, other)
    gen = world.generator(pool, fill=NoFill(), labels=labels, candidates=50)

    result = gen.generate(uuid.uuid4(), seed)

    assert result.model_version.endswith("+labels")
    titles = [s.title for s in stored(db, result.tracks)]
    assert len(titles) == 5 and all(t.startswith("Other ") for t in titles)


@pytest.mark.parametrize("unique_name", [False, True])
def test_a_seed_the_model_doesnt_know_is_still_found_by_name_only(
    world: World, pool: ConnectionPool, db: psycopg.Connection, unique_name: bool
) -> None:
    seed_artist, fits, other, _ = label_world(world)
    # Not in the model (another title): the radio starts from its artist's songs.
    seed = world.app_song("New Single", "Seed Artist", apple_id=f"new-{world.tag}")
    names = {f"seed artist {world.tag}": seed_artist} if unique_name else None
    labels = label_tags(seed_artist, fits, other, names)
    gen = world.generator(pool, fill=NoFill(), labels=labels, candidates=50)

    result = gen.generate(uuid.uuid4(), seed)

    assert result.seed_strategy == "fallback_artist"
    titles = [s.title for s in stored(db, result.tracks)]
    if unique_name:  # as before: found by its unique name
        assert result.model_version.endswith("+labels")
        # "Seed" is another song by the seed's artist here, so it fits too
        assert not any(t.startswith("Other ") for t in titles)
        assert sum(t.startswith("Fits ") for t in titles) == 5
    else:  # as before: not found, nothing filtered
        assert not result.model_version.endswith("+labels")
        assert any(t.startswith("Other ") for t in titles)


def test_a_forced_stand_in_filters_by_the_seed_rows_artist_but_never_uses_its_vector(
    world: World, db: psycopg.Connection, tmp_path: Path
) -> None:
    seed_artist, _, _, seed_row = label_world(world)
    other_song = world.item("Other Song", "Seed Artist", direction(world.rng))
    seed = world.app_song("Seed", "Seed Artist", apple_id=world.items[seed_row]["apple_id"])
    index = SongIndex.load(write_index(tmp_path / "index", world.items, world.vectors))

    found = LocalNeighbours(index, finders=stand_in.FINDERS).query_vector(db, seed, FALLBACKS)

    assert found is not None and found.strategy == "fallback_artist"
    np.testing.assert_array_equal(found.vector, index.vector(other_song))
    assert found.artist_mbid == seed_artist
