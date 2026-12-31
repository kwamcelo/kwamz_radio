"""The version match (`baseline_versions`), by title: instrumental seeds get instrumentals
and other seeds none; live versions only for live seeds. Local index and database
neighbours."""

import uuid
from collections.abc import Callable

import numpy as np
import psycopg
from psycopg_pool import ConnectionPool

from kwamz_api.generators.apple_search import AppleSearch
from kwamz_api.generators.item2vec import Item2VecGenerator, Item2VecSettings
from kwamz_api.generators.methods import METHODS
from kwamz_api.generators.neighbours import PgNeighbours
from kwamz_core.radio import GeneratorDeps
from kwamz_core.titles import Versions
from tests.test_item2vec_generator import Data, data, model
from tests.test_item2vec_local import (
    FakeApple,
    World,
    db,
    direction,
    near,
    on_apple,
    pool,
    searching,
    stored,
    term,
    world,
)

__all__ = ["data", "db", "model", "pool", "searching", "world"]  # fixtures, for pytest


def _mixed(world: World, centre: list[float], instrumentals: int = 4) -> list[int]:
    """Vocal songs closest to the seed, a few instrumentals a little further out."""
    for i in range(10):
        world.item(f"Vocal {i}", f"Singer {i}", near(centre, world.rng, 0.01))
    return [
        world.item(
            f"Beat {i} (Instrumental)", f"Producer {i}", near(centre, world.rng, 0.1 + i / 20)
        )
        for i in range(instrumentals)
    ]


def test_an_instrumental_seed_gets_only_instrumentals_closest_first_and_stays_short(
    world: World, pool: ConnectionPool, db: psycopg.Connection
) -> None:
    centre = direction(world.rng)
    beats = _mixed(world, centre)
    seed_row = world.item("nike air dunks - inst", "oakland", centre)
    gen = world.generator(pool, versions=True)
    apple_id = world.items[seed_row]["apple_id"]
    seed = world.app_song("nike air dunks - inst", "oakland", apple_id=apple_id)

    result = gen.generate(uuid.uuid4(), seed)

    titles = [s.title for s in stored(db, result.tracks)]
    assert titles == [world.items[r]["title"] for r in beats]  # 4 of 20: never topped up
    assert result.model_version.endswith("+versions")


def test_a_vocal_seed_gets_no_instrumentals(
    world: World, pool: ConnectionPool, db: psycopg.Connection
) -> None:
    centre = direction(world.rng)
    _mixed(world, centre)
    seed_row = world.item("Hold On", "The Internet", centre)
    gen = world.generator(pool, versions=True)
    seed = world.app_song("Hold On", "The Internet", apple_id=world.items[seed_row]["apple_id"])

    result = gen.generate(uuid.uuid4(), seed)

    titles = [s.title for s in stored(db, result.tracks)]
    assert len(titles) == 10
    assert all(t.startswith("Vocal ") for t in titles)


def test_off_by_default(world: World, pool: ConnectionPool, db: psycopg.Connection) -> None:
    centre = direction(world.rng)
    _mixed(world, centre)
    seed_row = world.item("Hold On", "The Internet", centre)
    seed = world.app_song("Hold On", "The Internet", apple_id=world.items[seed_row]["apple_id"])

    result = world.generator(pool).generate(uuid.uuid4(), seed)

    assert any("(Instrumental)" in s.title for s in stored(db, result.tracks))
    assert "+versions" not in result.model_version


def test_apple_search_only_looks_up_instrumentals_for_an_instrumental_seed(
    world: World,
    pool: ConnectionPool,
    db: psycopg.Connection,
    searching: Callable[[FakeApple], AppleSearch],
) -> None:
    centre = direction(world.rng)
    # Close songs without an Apple ID: two vocal, two instrumental.
    vocal = [
        world.item(f"Hidden {i}", "Singer", near(centre, world.rng, 0.01), apple_id=None)
        for i in range(2)
    ]
    beats = [
        world.item(
            f"Hidden Beat {i} - Inst.", "Producer", near(centre, world.rng, 0.02), apple_id=None
        )
        for i in range(2)
    ]
    seed_row = world.item("Seed (Instrumental)", "Seed Artist", centre)
    fake = FakeApple(
        {term(world, r): [on_apple(world, r, f"found-{world.tag}-{r}")] for r in vocal + beats}
    )
    gen = world.generator(pool, search=searching(fake), versions=True)
    apple_id = world.items[seed_row]["apple_id"]
    seed = world.app_song("Seed (Instrumental)", "Seed Artist", apple_id=apple_id)

    result = gen.generate(uuid.uuid4(), seed)

    assert set(fake.asked) == {term(world, r) for r in beats}
    assert {s.apple_id for s in stored(db, result.tracks)} == {
        f"found-{world.tag}-{r}" for r in beats
    }
    extra = world.neighbours.searched(
        db,
        np.asarray(centre, np.float32),
        frozenset(),
        [],
        20,
        1.0,
        versions=Versions(instrumental=False),
    )
    assert {c.row for c in extra} == set(vocal)


def test_database_neighbours_by_title(data: Data, model: str, pool: ConnectionPool) -> None:
    a = direction(data.rng)
    data.cluster("Vocal", a, 10)
    beats = [data.song(f"Beat {i} [Inst.]", "Producer", near(a, data.rng)) for i in range(3)]
    seed = data.song("Seed - Instrumental", "Seed Artist", near(a, data.rng))
    gen = Item2VecGenerator(
        GeneratorDeps(pool=pool, catalog=None),
        Item2VecSettings(versions=True),
        neighbours=PgNeighbours(),
    )

    result = gen.generate(uuid.uuid4(), seed)

    assert set(result.tracks) == {b.id for b in beats}
    assert result.model_version == f"{model}+hw2+versions"
    with pool.connection() as conn:
        vocal = PgNeighbours().nearest(
            conn,
            np.asarray(a, np.float32),
            frozenset(),
            50,
            versions=Versions(instrumental=False, live=False),
        )
    assert vocal and not any("Inst" in c.title for c in vocal)


def test_live_versions_only_for_a_live_seed(
    world: World, pool: ConnectionPool, db: psycopg.Connection
) -> None:
    centre = direction(world.rng)
    for i in range(6):
        world.item(f"Studio {i}", f"Singer {i}", near(centre, world.rng, 0.05))
    for i in range(6):  # closest of all
        world.item(f"Song {i} (Live)", f"Band {i}", near(centre, world.rng, 0.01))
    studio_row = world.item("Hold On", "The Internet", centre)
    live_row = world.item("Hold On (Live)", "The Internet", centre)
    gen = world.generator(pool, versions=True)

    def radio(row: int) -> list[str]:
        item = world.items[row]
        title = item["title"].rsplit(" ", 1)[0]  # without the test's tag
        seed = world.app_song(title, "The Internet", apple_id=item["apple_id"])
        return [s.title for s in stored(db, gen.generate(uuid.uuid4(), seed).tracks)]

    studio = radio(studio_row)
    assert studio and not any("(Live)" in t for t in studio)
    live = radio(live_row)
    assert sum("(Live)" in t for t in live) >= 5 and any(t.startswith("Studio ") for t in live)


def test_offered_to_checks() -> None:
    assert "baseline_versions" in METHODS
