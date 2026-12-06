"""The playlist stand-in ("fallback_personal"): a seed outside the model, in the owner's
playlists, starts from the songs it shares the most playlists with. Synthetic index
(see test_item2vec_local) and synthetic playlists, never the real export."""

import json
import logging
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg_pool import ConnectionPool
from pydantic import ValidationError

from kwamz_api.generators.item2vec import (
    Item2VecGenerator,
    Item2VecSettings,
    neighbours_from,
    personal_from,
)
from kwamz_api.generators.methods import NoFill, RadioMethod, stand_in_personal
from kwamz_api.generators.neighbours import LocalNeighbours, PgNeighbours
from kwamz_api.generators.seeds import Fallbacks, Personal, SeedContext
from kwamz_api.generators.seeds.personal import tight_group
from kwamz_api.radio_checks import RadioChecks
from kwamz_core.personal import PersonalPlaylists
from kwamz_core.radio import GeneratorDeps, RadioGenerator
from kwamz_core.song_index import SongIndex
from kwamz_core.songs import Song
from kwamz_core.testing.song_index import write_index

from .conftest import User
from .test_item2vec_local import World, direction, near, stored

OWNER = uuid.uuid4()


@pytest.fixture
def pool(db_url: str) -> Iterator[ConnectionPool]:
    with ConnectionPool[psycopg.Connection](db_url, min_size=1, max_size=4) as p:
        yield p


@pytest.fixture
def world(tmp_path: Path, db: psycopg.Connection) -> World:
    return World(tmp_path, db)


class Playlists:
    """A seed outside the model ("Repercussions") that the owner put in two small
    playlists with the "Near" songs and in one big playlist with the "Far" songs."""

    def __init__(self, world: World, artist: str = "Odeal") -> None:
        a, b = direction(world.rng), direction(world.rng)
        self.near = world.cluster("Near", a, 30)
        self.far = world.cluster("Far", b, 30)
        self.centre, self.elsewhere = a, b
        self.seed_apple_id = f"rep-{world.tag}"
        self.seed = world.app_song("Repercussions", artist, apple_id=self.seed_apple_id)
        ids = [world.items[r]["apple_id"] for r in self.near[:6]]
        far = [world.items[r]["apple_id"] for r in self.far]
        self.playlists = PersonalPlaylists.from_playlists(
            [
                [self.seed_apple_id, *ids[:4], "not-in-the-model"],
                [self.seed_apple_id, *ids[2:]],
                [self.seed_apple_id, *far, *ids[:1]],
            ]
        )


def local(world: World, personal: Personal, version: str = "i2v-p") -> LocalNeighbours:
    folder = write_index(world.tmp_path / "index", world.items, world.vectors, version=version)
    return LocalNeighbours(SongIndex.load(folder), personal=personal)


def generator(
    world: World, pool: ConnectionPool, playlists: PersonalPlaylists, **settings: Any
) -> Item2VecGenerator:
    settings.setdefault("personal_group", 6)
    s = Item2VecSettings(**settings)
    personal = Personal(OWNER, playlists, s.personal_group, s.personal_min_artist_similarity)
    return Item2VecGenerator(
        GeneratorDeps(pool=pool, catalog=None), s, neighbours=local(world, personal)
    )


def near_share(db: psycopg.Connection, tracks: list[uuid.UUID]) -> int:
    return sum(s.title.startswith("Near ") for s in stored(db, tracks))


def test_the_owner_gets_a_stand_in_from_the_tight_group(
    world: World, pool: ConnectionPool, db: psycopg.Connection
) -> None:
    p = Playlists(world)

    result = generator(world, pool, p.playlists).generate(OWNER, p.seed)

    assert result.seed_strategy == "fallback_personal"
    # The big playlist's songs share one playlist with the seed: not in the group of 6.
    assert near_share(db, result.tracks) == 20


def test_a_bigger_group_takes_in_the_weaker_songs(
    world: World, pool: ConnectionPool, db: psycopg.Connection
) -> None:
    p = Playlists(world)

    result = generator(world, pool, p.playlists, personal_group=1000).generate(OWNER, p.seed)

    assert result.seed_strategy == "fallback_personal"
    assert near_share(db, result.tracks) < 20


def test_someone_else_never_gets_the_owners_playlists(world: World, pool: ConnectionPool) -> None:
    p = Playlists(world)
    result = generator(world, pool, p.playlists).generate(uuid.uuid4(), p.seed)
    assert result.seed_strategy != "fallback_personal"


def test_a_stand_in_far_from_the_artists_own_songs_falls_through(
    world: World, pool: ConnectionPool
) -> None:
    p = Playlists(world, artist="Own Artist 0")
    world.cluster("Own", p.elsewhere, 5, artists=1)  # the seed artist sounds like "Far"

    result = generator(world, pool, p.playlists).generate(OWNER, p.seed)

    assert result.seed_strategy == "fallback_artist"


def test_a_stand_in_near_the_artists_own_songs_is_kept(world: World, pool: ConnectionPool) -> None:
    p = Playlists(world, artist="Own Artist 0")
    world.cluster("Own", p.centre, 5, artists=1)

    result = generator(world, pool, p.playlists).generate(OWNER, p.seed)

    assert result.seed_strategy == "fallback_personal"


def test_an_artist_with_too_few_songs_is_not_checked(world: World, pool: ConnectionPool) -> None:
    p = Playlists(world, artist="Own Artist 0")
    world.cluster("Own", p.elsewhere, 2, artists=1)  # far, but only 2 songs

    result = generator(world, pool, p.playlists).generate(OWNER, p.seed)

    assert result.seed_strategy == "fallback_personal"


def test_an_artist_mbid_without_songs_falls_back_to_the_name(
    world: World, pool: ConnectionPool
) -> None:
    p = Playlists(world, artist="Own Artist 0")
    world.cluster("Own", p.elsewhere, 5, artists=1)  # far, known by name only
    seed = p.seed.model_copy(update={"artist_mbid": uuid.uuid4()})
    gen = generator(world, pool, p.playlists)

    assert gen.generate(OWNER, seed).seed_strategy == "fallback_artist"
    # No songs by MBID or by name: nothing to check against, the stand-in stays.
    nobody = seed.model_copy(update={"artist": f"Nobody {world.tag}"})
    assert gen.generate(OWNER, nobody).seed_strategy == "fallback_personal"


def test_a_seed_in_the_model_is_still_direct(world: World, pool: ConnectionPool) -> None:
    p = Playlists(world)
    row = world.item("Known", "Someone", near(p.elsewhere, world.rng))
    known = world.app_song("Known", "Someone", apple_id=world.items[row]["apple_id"])
    playlists = PersonalPlaylists.from_playlists(
        [[known.apple_id or "", *(world.items[r]["apple_id"] for r in p.near)]]
    )

    assert generator(world, pool, playlists).generate(OWNER, known).seed_strategy == "direct"


def test_too_few_songs_in_common_fall_through(world: World, pool: ConnectionPool) -> None:
    p = Playlists(world)
    two = [world.items[r]["apple_id"] for r in p.near[:2]]
    playlists = PersonalPlaylists.from_playlists([[p.seed_apple_id, *two]])

    result = generator(world, pool, playlists).generate(OWNER, p.seed)

    assert result.seed_strategy != "fallback_personal"


def tight(index: SongIndex, playlists: PersonalPlaylists, size: int) -> set[str | None]:
    seed = Song(id=uuid.uuid4(), apple_id="seed", title="Seed", artist="Nobody")
    personal = Personal(OWNER, playlists, size, 0.5)
    ctx = SeedContext(None, seed, index, Fallbacks(10, 50), OWNER, personal)  # type: ignore[arg-type]
    return {item.apple_id for item, _ in tight_group(ctx)}


def test_songs_tied_at_the_cut_are_never_picked_between_by_id(world: World, tmp_path: Path) -> None:
    rows = world.cluster("Near", direction(world.rng), 8)
    ids = [world.items[r]["apple_id"] for r in rows]
    index = SongIndex.load(write_index(tmp_path / "index", world.items, world.vectors))
    # ids[:3] share two playlists with the seed, ids[3:] only the big one.
    playlists = PersonalPlaylists.from_playlists([["seed", *ids[:3]], ["seed", *ids]])

    assert tight(index, playlists, 5) == set(ids[:3])  # the tied rest left out together
    assert tight(index, playlists, 8) == set(ids)
    # Dropping the tie would leave too few: the whole tied tier comes in instead.
    assert tight(index, playlists, 3) == set(ids[:3])


def test_with_no_ranking_the_whole_tied_tier_is_used(world: World, tmp_path: Path) -> None:
    rows = world.cluster("Near", direction(world.rng), 40)
    ids = [world.items[r]["apple_id"] for r in rows]
    index = SongIndex.load(write_index(tmp_path / "index", world.items, world.vectors))
    playlists = PersonalPlaylists.from_playlists([["seed", *ids]])  # one playlist: all tied

    assert tight(index, playlists, 25) == set(ids)


def test_another_id_of_the_seed_is_not_in_its_group(world: World, tmp_path: Path) -> None:
    rows = world.cluster("Near", direction(world.rng), 5)
    ids = [world.items[r]["apple_id"] for r in rows]
    index = SongIndex.load(write_index(tmp_path / "index", world.items, world.vectors))
    # The seed's single is in no playlist; its album version (ids[0]) is.
    playlists = PersonalPlaylists.from_playlists([ids]).with_same_songs([["seed", ids[0]]])

    assert tight(index, playlists, 25) == set(ids[1:])
    # Two IDs of one other song in the model: it counts once.
    twice = playlists.with_same_songs([[ids[1], ids[2]]])
    assert len(tight(index, twice, 25)) == 3


def test_a_forced_personal_stand_in_never_uses_the_seed_it_knows(
    world: World, db: psycopg.Connection, tmp_path: Path
) -> None:
    p = Playlists(world)
    isrc = f"QZ{world.tag}".upper()
    seed_row = world.item("Known", "Someone", p.elsewhere, isrc=isrc)
    # The same recording under another Apple ID, in the same playlists as the seed.
    twin = world.item("Known (Single)", "Someone", p.elsewhere, isrc=isrc)
    seed_id, twin_id = world.items[seed_row]["apple_id"], world.items[twin]["apple_id"]
    seed = world.app_song("Known", "Someone", apple_id=seed_id)
    ids = [world.items[r]["apple_id"] for r in p.near[:6]]
    playlists = PersonalPlaylists.from_playlists(
        [[seed_id, twin_id, *ids[:4]], [seed_id, twin_id, *ids[2:]]]
    )
    personal = Personal(OWNER, playlists, 6, 0.5)
    folder = write_index(tmp_path / "index", world.items, world.vectors)
    neighbours = LocalNeighbours(
        SongIndex.load(folder), finders=stand_in_personal.FINDERS, personal=personal
    )
    fallbacks = Fallbacks(10, 50)
    ctx = SeedContext(db, seed, neighbours.index, fallbacks, OWNER, personal)

    group = {item.row for item, _ in tight_group(ctx)}
    measured = neighbours.measure_stand_in(db, seed, fallbacks, OWNER)
    someone_else = neighbours.measure_stand_in(db, seed, fallbacks, uuid.uuid4())

    assert group and group <= set(p.near[:6])  # never the seed or its twin
    assert measured.strategy == "fallback_personal"
    assert measured.closeness is not None and measured.closeness < 0.5
    assert someone_else.strategy != "fallback_personal"


@pytest.mark.usefixtures("no_local_config")
def test_personal_playlists_load_from_settings(tmp_path: Path, world: World) -> None:
    world.cluster("Near", direction(world.rng), 3)
    index = write_index(tmp_path / "index", world.items, world.vectors, version="i2v-s")
    folder = PersonalPlaylists.from_playlists([["1", "2"]]).save(tmp_path / "personal").parent

    settings = Item2VecSettings(index_dir=index, personal_dir=folder, personal_owner=OWNER)
    neighbours = neighbours_from(settings)

    assert isinstance(neighbours, LocalNeighbours)
    assert neighbours.personal is not None and neighbours.personal.owner == OWNER
    assert neighbours.personal.playlists.songs == {"1": (0,), "2": (0,)}
    # No owner, no personal layer: it is nobody else's.
    assert personal_from(Item2VecSettings(personal_dir=folder)) is None
    assert personal_from(Item2VecSettings()) is None


def test_the_group_size_must_allow_a_stand_in() -> None:
    with pytest.raises(ValidationError):
        Item2VecSettings(personal_group=2)


@pytest.mark.usefixtures("no_local_config")
def test_settings_that_cannot_work_say_so(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    folder = PersonalPlaylists.from_playlists([["1", "2"]]).save(tmp_path / "p").parent
    with caplog.at_level(logging.WARNING):
        no_index = Item2VecSettings(index_dir=None, personal_dir=folder, personal_owner=OWNER)
        assert isinstance(neighbours_from(no_index), PgNeighbours)
        personal_from(Item2VecSettings(personal_dir=folder))
    assert "needs ITEM2VEC_INDEX_DIR" in caplog.text
    assert "without ITEM2VEC_PERSONAL_OWNER" in caplog.text
    with pytest.raises(FileNotFoundError, match="kwamz_pipeline.personal playlists"):
        PersonalPlaylists.load(tmp_path / "missing")


def test_radio_route_uses_the_layer_for_the_owner_only(
    world: World,
    pool: ConnectionPool,
    make_client: Callable[..., TestClient],
    new_user: Callable[[], User],
) -> None:
    p = Playlists(world)
    owner, other = new_user(), new_user()
    gen = Item2VecGenerator(
        GeneratorDeps(pool=pool, catalog=None),
        Item2VecSettings(),
        neighbours=local(world, Personal(owner.id, p.playlists, 6, 0.5), "i2v-r"),
    )
    client = make_client(generator=gen)

    def strategy(user: User) -> str:
        body = {"seed_song_id": str(p.seed.id)}
        response = client.post("/radios", headers=user.headers, json=body)
        assert response.status_code == 201, response.text
        return response.json()["seed_strategy"]

    assert strategy(other) != "fallback_personal"
    assert strategy(owner) == "fallback_personal"  # and saved: the enum has the value


def test_radio_check_uses_the_layer_for_the_owner_only(
    world: World,
    pool: ConnectionPool,
    make_client: Callable[..., TestClient],
    new_user: Callable[[], User],
    tmp_path: Path,
) -> None:
    p = Playlists(world)
    owner, other = new_user(), new_user()
    neighbours = local(world, Personal(owner.id, p.playlists, 6, 0.5), "i2v-c")

    def build(deps: GeneratorDeps) -> RadioGenerator:
        return Item2VecGenerator(deps, fill=NoFill(), neighbours=neighbours)

    checks = tmp_path / "checks"
    service = RadioChecks(
        checks,
        GeneratorDeps(pool=pool, catalog=None),
        {"baseline": RadioMethod("baseline", "test", build)},
        shuffle=lambda _names: None,
    )
    client = make_client(radio_checks_service=service)

    def strategy(user: User) -> str:
        body = {"seed_song_id": str(p.seed.id), "songs_per_radio": 5}
        response = client.post("/dev/radio-checks", json=body, headers=user.headers)
        assert response.status_code == 201, response.text
        record = json.loads((checks / f"{response.json()['id']}.json").read_text())
        return record["radios"][0]["seed_strategy"]

    assert strategy(other) != "fallback_personal"
    assert strategy(owner) == "fallback_personal"


def test_a_tester_check_on_the_owners_login_never_uses_the_owners_playlists(
    world: World,
    pool: ConnectionPool,
    make_client: Callable[..., TestClient],
    new_user: Callable[[], User],
    tmp_path: Path,
) -> None:
    p = Playlists(world)
    owner = new_user()
    neighbours = local(world, Personal(owner.id, p.playlists, 6, 0.5), "i2v-t")

    def build(deps: GeneratorDeps) -> RadioGenerator:
        return Item2VecGenerator(deps, fill=NoFill(), neighbours=neighbours)

    checks = tmp_path / "checks"
    service = RadioChecks(
        checks,
        GeneratorDeps(pool=pool, catalog=None),
        {name: RadioMethod(name, "test", build) for name in ("baseline", "baseline_labels")},
    )
    client = make_client(radio_checks_service=service)
    consent = {"first_name": "Ada", "last_name": "Lovelace", "consent_text": "ok"}
    tester = client.post("/dev/radio-checks/testers", json=consent, headers=owner.headers)

    def strategies(**body: str) -> list[str]:
        body = {"seed_song_id": str(p.seed.id), **body}
        response = client.post("/dev/radio-checks", json=body, headers=owner.headers)
        assert response.status_code == 201, response.text
        record = json.loads((checks / f"{response.json()['id']}.json").read_text())
        return [r["seed_strategy"] for r in record["radios"]]

    # Same login, same seed: the owner's own check uses the playlists, the tester's not.
    assert strategies() == ["fallback_personal", "fallback_personal"]
    testers = strategies(tester_id=tester.json()["id"])
    assert len(testers) == 2 and "fallback_personal" not in testers
