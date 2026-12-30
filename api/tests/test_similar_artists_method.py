"""The `similar_artists` and `old_dummy` radio-check methods."""

import uuid
from pathlib import Path

import psycopg
import pytest
from psycopg_pool import ConnectionPool

from kwamz_api.generators.dummy import DummyGenerator
from kwamz_api.generators.item2vec import Item2VecGenerator, Item2VecSettings
from kwamz_api.generators.methods import METHODS, NoFill, old_dummy
from kwamz_api.generators.methods.similar_artists import SimilarArtists
from kwamz_core.radio import GeneratorDeps
from kwamz_core.songs import AppleSong, Song, SongContext
from tests.test_generator_contract import FakeCatalog
from tests.test_item2vec_local import World, db, direction, near, pool, stored, world

__all__ = ["db", "pool", "world"]  # fixtures, imported for pytest


def _artist(db: psycopg.Connection, name: str) -> str:
    mbid = str(uuid.uuid4())
    db.execute("insert into artists (mbid, name) values (%s, %s)", (mbid, name))
    return mbid


def _similar(db: psycopg.Connection, artist: str, others: list[str]) -> None:
    with db.cursor() as cur:
        cur.executemany(
            "insert into similar_artists (artist_mbid, similar_artist_mbid, source, score, rank)"
            " values (%s, %s, 'listenbrainz', 1, %s)",
            [(artist, other, rank) for rank, other in enumerate(others)],
        )


def _generator(
    world: World, pool: ConnectionPool, catalog: FakeCatalog | None = None
) -> Item2VecGenerator:
    world.generator(pool)  # writes the index, sets world.neighbours
    deps = GeneratorDeps(pool=pool, catalog=catalog)
    scope = SimilarArtists(world.neighbours.index, catalog)
    return Item2VecGenerator(
        deps, Item2VecSettings(), fill=NoFill(), neighbours=world.neighbours, scope=scope
    )


def _seed(world: World, row: int) -> Song:
    item = world.items[row]
    return world.app_song("Seed", "Seed Artist", apple_id=item["apple_id"])


def test_only_similar_artists_songs_closest_first_never_the_seed_artist(
    world: World, pool: ConnectionPool, db: psycopg.Connection
) -> None:
    centre = direction(world.rng)
    seed_artist, liked, other = _artist(db, "Seed"), _artist(db, "Liked"), _artist(db, "Other")
    _similar(db, seed_artist, [liked])
    seed_row = world.item("Seed", "Seed Artist", centre, artist_mbid=seed_artist)
    for i in range(5):  # closest of all, but the seed's own artist
        world.item(
            f"Own {i}", "Seed Artist", near(centre, world.rng, 0.01), artist_mbid=seed_artist
        )
    for i in range(5):  # close, but not a similar artist
        world.item(f"Other {i}", "Other", near(centre, world.rng, 0.02), artist_mbid=other)
    liked_rows = [
        world.item(f"Liked {i}", "Liked", near(centre, world.rng, 0.2 + i / 10), artist_mbid=liked)
        for i in range(3)
    ]

    result = _generator(world, pool).generate(uuid.uuid4(), _seed(world, seed_row))

    titles = [s.title for s in stored(db, result.tracks)]
    assert titles == [world.items[r]["title"] for r in liked_rows]  # closest first
    assert result.model_version.endswith("+similar")


def test_apple_similar_artists_are_matched_through_their_top_songs(
    world: World, pool: ConnectionPool, db: psycopg.Connection
) -> None:
    centre = direction(world.rng)
    seed_artist, apple_artist = _artist(db, "Seed"), _artist(db, "Apple Pick")
    seed_row = world.item("Seed", "Seed Artist", centre, artist_mbid=seed_artist)
    picks = [
        world.item(f"Pick {i}", "Apple Pick", near(centre, world.rng), artist_mbid=apple_artist)
        for i in range(3)
    ]
    # Its top songs: two of its own and one where it's featured (someone else first).
    featured = world.item("Feature", "Someone", near(centre, world.rng), artist_mbid=seed_artist)
    top = [
        AppleSong(apple_id=world.items[r]["apple_id"], title="t", artist="a")
        for r in [*picks[:2], featured]
    ]
    catalog = FakeCatalog(
        context=SongContext(artist_ids=["apple-seed"]),
        similar={"apple-seed": ["apple-pick"]},
        top={"apple-pick": top},
    )

    result = _generator(world, pool, catalog).generate(uuid.uuid4(), _seed(world, seed_row))

    titles = {s.title for s in stored(db, result.tracks)}
    assert titles == {world.items[r]["title"] for r in picks}


def test_no_similar_artists_means_an_empty_radio_not_a_filled_one(
    world: World, pool: ConnectionPool, db: psycopg.Connection
) -> None:
    centre = direction(world.rng)
    seed_artist = _artist(db, "Loner")
    seed_row = world.item("Seed", "Seed Artist", centre, artist_mbid=seed_artist)
    world.cluster("Near", centre, 30)

    result = _generator(world, pool).generate(uuid.uuid4(), _seed(world, seed_row))

    assert result.tracks == []
    assert result.model_version.endswith("+similar")


def test_a_failing_apple_call_leaves_the_listenbrainz_half(
    world: World, pool: ConnectionPool, db: psycopg.Connection
) -> None:
    centre = direction(world.rng)
    seed_artist, liked = _artist(db, "Seed"), _artist(db, "Liked")
    _similar(db, seed_artist, [liked])
    seed_row = world.item("Seed", "Seed Artist", centre, artist_mbid=seed_artist)
    liked_row = world.item("Liked", "Liked", near(centre, world.rng), artist_mbid=liked)
    catalog = FakeCatalog(failing={"song_context"})

    result = _generator(world, pool, catalog).generate(uuid.uuid4(), _seed(world, seed_row))

    assert [s.title for s in stored(db, result.tracks)] == [world.items[liked_row]["title"]]


def test_old_dummy_is_the_pre_item2vec_radio(pool: ConnectionPool) -> None:
    generator = old_dummy.build(GeneratorDeps(pool=pool, catalog=None))
    assert isinstance(generator, DummyGenerator)
    assert generator.version == "dummy-v1"


def test_both_methods_are_offered_to_radio_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert METHODS["old_dummy"].available()
    monkeypatch.delenv("ITEM2VEC_INDEX_DIR", raising=False)
    monkeypatch.chdir(tmp_path)  # no .env here
    assert not METHODS["similar_artists"].available()
    monkeypatch.setenv("ITEM2VEC_INDEX_DIR", str(tmp_path))
    assert METHODS["similar_artists"].available()
