"""Replays count as likes: the owner's songs played to the end on many days each count as
half a like for their artist, in the owner's radios only. Synthetic index (see
test_item2vec_local) and a synthetic replays file, never the real export."""

import json
import logging
import uuid
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg_pool import ConnectionPool

from kwamz_api.generators import item2vec
from kwamz_api.generators.item2vec import (
    Item2VecGenerator,
    Item2VecSettings,
    artist_key,
    radio_version,
    replayed_keys,
    replays_from,
    score,
)
from kwamz_api.generators.labels import ArtistTags, LabelFilter
from kwamz_api.generators.methods import METHODS, NoFill, RadioMethod
from kwamz_api.generators.neighbours import Candidate, LocalNeighbours, PgNeighbours
from kwamz_api.generators.replays import OwnerReplays, replayed_artists
from kwamz_api.radio_checks import RadioChecks
from kwamz_core.radio import GeneratorDeps, RadioGenerator
from kwamz_core.replays import REPLAYS_FILE, ReplayedSong, Replays
from kwamz_core.song_index import SongIndex
from kwamz_core.testing.song_index import write_index

from .conftest import User
from .test_item2vec_local import World, direction, near, stored


@pytest.fixture(autouse=True)
def _settings_from_the_test(no_local_config: None) -> None:
    """No ITEM2VEC_* from the developer's .env or environment."""


@pytest.fixture
def pool(db_url: str) -> Iterator[ConnectionPool]:
    with ConnectionPool[psycopg.Connection](db_url, min_size=1, max_size=4) as p:
        yield p


@pytest.fixture
def world(tmp_path: Path, db: psycopg.Connection) -> World:
    return World(tmp_path, db)


def song(title: str, artist: str, *apple_ids: str) -> ReplayedSong:
    return ReplayedSong(title, artist, apple_ids, full_plays=7, days=5)


def index(world: World, listeners: list[int | None] | None = None) -> SongIndex:
    folder = write_index(
        world.tmp_path / "index",
        world.items,
        world.vectors,
        version=f"item2vec-{world.tag}",
        listeners=listeners,
    )
    return SongIndex.load(folder)


def generator(
    world: World,
    pool: ConnectionPool,
    replays: OwnerReplays | None,
    labels: LabelFilter | None = None,
    listeners: list[int | None] | None = None,
    **settings: Any,
) -> Item2VecGenerator:
    return Item2VecGenerator(
        GeneratorDeps(pool=pool, catalog=None),
        Item2VecSettings(**settings),
        neighbours=LocalNeighbours(index(world, listeners)),
        labels=labels,
        replays=replays,
    )


class Radio:
    """A seed among 40 close songs by 10 artists; "Near Artist 3" is the one the owner
    replays."""

    def __init__(self, world: World) -> None:
        centre = direction(world.rng)
        self.rows = world.cluster("Near", centre, 40, artists=10)
        seed_row = world.item("Seed", "Seed Artist", centre)
        self.seed = world.app_song(
            "Seed", "Seed Artist", apple_id=world.items[seed_row]["apple_id"]
        )
        self.replayed = f"Near Artist 3 {world.tag}"


def test_songs_are_found_by_apple_id_else_by_name_and_counted_per_artist(world: World) -> None:
    a = direction(world.rng)
    by_id = world.item("By Id", "Artist A", a)
    world.item("Less Played", "Artist A", a, listens=1, apple_id=None)
    world.item("By Name", "Artist B", a, listens=1)
    tag = world.tag
    # most listened copy wins
    copy = world.item("By Name", "-", a, listens=50)
    world.items[copy]["artist"] = f"Artist B {tag} & Someone"
    world.item("Other", "Artist A", a)
    replays = Replays(
        (
            song(f"By Id {tag}", f"Artist A {tag}", "not-in-model", world.items[by_id]["apple_id"]),
            song(f"by id {tag}", f"artist a {tag}"),  # a second spelling: by name
            song(f"By Name {tag}", f"Artist B {tag}", "not-in-model"),
            song("Unknown", "Nobody"),
        ),
        min_days=5,
    )

    found = index(world)
    artists = replayed_artists(replays, found)

    assert artists == Counter({f"Artist A {tag}": 2, f"Artist B {tag} & Someone": 1})
    assert replayed_artists(Replays((), 5), found) == Counter()


def test_a_replayed_song_counts_half_a_like_for_its_artist(
    world: World, pool: ConnectionPool, db: psycopg.Connection, new_user: Callable[[], User]
) -> None:
    r = Radio(world)
    owner = new_user().id
    db.execute("insert into users (id) values (%s)", (owner,))
    liked = world.app_song("Liked", "Near Artist 5")
    db.execute("insert into likes (user_id, song_id) values (%s, %s)", (owner, liked.id))
    five = f"Near Artist 5 {world.tag}"
    replays = OwnerReplays.of(owner, Counter({r.replayed: 2, five: 1}))
    gen = generator(world, pool, replays)

    with pool.connection() as conn:
        mine, replayed = gen._affinity(conn, owner)
        theirs, not_theirs = gen._affinity(conn, uuid.uuid4())

    assert replayed and not not_theirs
    assert mine[artist_key(r.replayed)] == pytest.approx(1.0 / 2.0)  # 2 x 0.5
    assert mine[artist_key(five)] == pytest.approx(1.5 / 2.5)  # a like + half a like
    assert theirs == {}

    weighted = generator(world, pool, replays, replays_weight=1.0)
    with pool.connection() as conn:
        assert weighted._affinity(conn, owner)[0][artist_key(r.replayed)] == pytest.approx(2 / 3)


def test_the_replayed_song_itself_gets_nothing_its_artists_other_songs_dont(
    world: World, pool: ConnectionPool, tmp_path: Path
) -> None:
    centre = direction(world.rng)
    vector = near(centre, world.rng)
    replayed = world.item("Replayed", "Solo", vector)
    world.item("Sibling", "Solo", vector)  # same vector, same listens
    world.item("Stranger", "Other", vector)
    folder = tmp_path / "personal"
    tag = world.tag
    apple_id = world.items[replayed]["apple_id"]
    Replays((song(f"Replayed {tag}", f"Solo {tag}", apple_id),), 5).save(folder)
    owner = uuid.uuid4()
    settings = Item2VecSettings(replays=True, personal_dir=folder, personal_owner=owner)
    neighbours = LocalNeighbours(index(world))
    gen = Item2VecGenerator(GeneratorDeps(pool=pool, catalog=None), settings, neighbours=neighbours)

    with pool.connection() as conn:
        affinity, replayed_on = gen._affinity(conn, owner)
        found = neighbours.nearest(conn, np.asarray(vector, np.float32), frozenset(), 3)

    assert replayed_on
    scores = {c.title: score(c, affinity, 10, settings) for c in found}
    assert scores[f"Replayed {tag}"] == scores[f"Sibling {tag}"] > scores[f"Stranger {tag}"]


def test_a_replay_of_a_shared_credit_lifts_each_credited_artist(
    world: World, pool: ConnectionPool
) -> None:
    Radio(world)
    owner = uuid.uuid4()
    gen = generator(world, pool, OwnerReplays.of(owner, Counter({"A feat. B": 1, "A": 1})))

    with pool.connection() as conn:
        affinity, _ = gen._affinity(conn, owner)

    # "A feat. B" counts for its own credit, for A and for B; A's own song for A only.
    assert affinity[artist_key("A feat. B")] == pytest.approx(0.5 / 1.5)
    assert affinity[artist_key("B")] == pytest.approx(0.5 / 1.5)
    assert affinity[artist_key("A")] == pytest.approx(1.0 / 2.0)
    assert replayed_keys(Counter({"A & A": 1})) == Counter({"a & a": 1, "a": 1})  # once a song
    solo_a, solo_b, other = (Candidate(uuid.uuid4(), "Solo", n, 0.8, 10) for n in "ABC")
    s = Item2VecSettings()
    assert score(solo_a, affinity, 10, s) > score(other, affinity, 10, s)
    assert score(solo_b, affinity, 10, s) > score(other, affinity, 10, s)


def test_the_replayed_artist_rises_in_the_owners_radio_only(
    world: World, pool: ConnectionPool, db: psycopg.Connection
) -> None:
    r = Radio(world)
    owner = uuid.uuid4()
    gen = generator(world, pool, OwnerReplays.of(owner, Counter({r.replayed: 3})))

    mine = gen.generate(owner, r.seed, n=10)
    theirs = gen.generate(uuid.uuid4(), r.seed, n=10)

    assert mine.model_version == f"item2vec-{world.tag}+hw2+replays"
    assert theirs.model_version == f"item2vec-{world.tag}+hw2"
    assert stored(db, mine.tracks)[0].artist == r.replayed
    assert mine.tracks != theirs.tracks


@pytest.mark.parametrize("replays", ["none", "someone else's", "nothing in the model"])
def test_without_replays_the_radio_is_unchanged(
    world: World, pool: ConnectionPool, replays: str
) -> None:
    r = Radio(world)
    owner = uuid.uuid4()
    plain = generator(world, pool, None).generate(owner, r.seed, n=10)
    layer = {
        "none": None,
        "someone else's": OwnerReplays.of(uuid.uuid4(), Counter({r.replayed: 3})),
        "nothing in the model": OwnerReplays.of(owner, Counter()),
    }[replays]

    result = generator(world, pool, layer).generate(owner, r.seed, n=10)

    assert result == plain
    assert result.model_version == f"item2vec-{world.tag}+hw2"


def test_replays_compose_after_the_floor_and_the_labels(world: World, pool: ConnectionPool) -> None:
    seed_artist, fits = str(uuid.uuid4()), str(uuid.uuid4())
    a = direction(world.rng)
    world.cluster("Fits", a, 6, noise=0.3, artist_mbid=fits)
    seed_row = world.item("Seed", "Seed Artist", a, artist_mbid=seed_artist)
    seed = world.app_song(
        "Seed", "Seed Artist", apple_id=world.items[seed_row]["apple_id"], artist_mbid=seed_artist
    )
    tags = ArtistTags({seed_artist: {"reggaeton": 1}, fits: {"reggaeton": 2}}, {})
    owner = uuid.uuid4()
    listeners: list[int | None] = [50] * 7
    gen = generator(
        world,
        pool,
        OwnerReplays.of(owner, Counter({f"Fits Artist 1 {world.tag}": 1})),
        labels=LabelFilter(tags, 0.15),
        listeners=listeners,
        discovery_min_listeners=10,
    )

    result = gen.generate(owner, seed, n=5)

    assert result.model_version == f"item2vec-{world.tag}+hw2-floor10+labels+replays"
    assert radio_version("m+hw2", replays=True, labels=True) == "m+hw2+labels+replays"
    assert radio_version("m+hw2") == "m+hw2"


def test_replays_load_from_settings_for_the_owner_only(
    world: World, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    world.item("Song", "Artist", direction(world.rng))
    neighbours = LocalNeighbours(index(world))
    folder = tmp_path / "personal"
    Replays((song("x", "y", world.items[0]["apple_id"]),), 5).save(folder)
    owner = uuid.uuid4()
    on = Item2VecSettings(replays=True, personal_dir=folder, personal_owner=owner)

    found = replays_from(on, neighbours)

    assert found is not None and found.owner == owner
    assert found.load() == Counter({f"Artist {world.tag}": 1})
    assert replays_from(on.model_copy(update={"replays": False}), neighbours) is None
    with caplog.at_level(logging.WARNING):
        assert replays_from(on.model_copy(update={"personal_owner": None}), neighbours) is None
        assert replays_from(on, PgNeighbours()) is None
    assert "needs ITEM2VEC_PERSONAL_DIR and _OWNER" in caplog.text
    assert "needs ITEM2VEC_INDEX_DIR" in caplog.text
    with pytest.raises(FileNotFoundError, match="kwamz_pipeline.personal replays"):
        Replays.load(tmp_path / "missing")


def test_baseline_replays_is_for_the_owner_with_the_file_only(
    world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    method = METHODS["baseline_replays"]
    owner = uuid.uuid4()
    world.item("Song", "Artist", direction(world.rng))
    folder = tmp_path / "personal"
    index(world)
    monkeypatch.setenv("ITEM2VEC_INDEX_DIR", str(tmp_path / "index"))
    monkeypatch.setenv("ITEM2VEC_PERSONAL_DIR", str(folder))
    monkeypatch.setenv("ITEM2VEC_PERSONAL_OWNER", str(owner))
    assert not method.available()  # no replays file
    folder.mkdir()
    (folder / REPLAYS_FILE).write_text("not json")
    assert not method.available()  # unreadable

    Replays((), 5).save(folder)
    assert method.available()
    assert method.for_user(owner) and not method.for_user(uuid.uuid4())

    monkeypatch.delenv("ITEM2VEC_PERSONAL_OWNER")
    assert not method.available()
    monkeypatch.setenv("ITEM2VEC_PERSONAL_OWNER", str(owner))
    monkeypatch.delenv("ITEM2VEC_INDEX_DIR")
    assert not method.available()


@pytest.mark.parametrize("contents", [None, "not json", '{"format": 1}', '{"format": 99}'])
def test_a_missing_or_bad_replays_file_is_skipped_with_a_warning(
    world: World,
    pool: ConnectionPool,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    contents: str | None,
) -> None:
    r = Radio(world)
    folder = tmp_path / "personal"
    folder.mkdir()
    if contents is not None:
        (folder / REPLAYS_FILE).write_text(contents)
    owner = uuid.uuid4()
    settings = Item2VecSettings(replays=True, personal_dir=folder, personal_owner=owner)

    with caplog.at_level(logging.WARNING):
        gen = Item2VecGenerator(
            GeneratorDeps(pool=pool, catalog=None),
            settings,
            neighbours=LocalNeighbours(index(world)),
        )
    result = gen.generate(owner, r.seed, n=5)

    assert "ITEM2VEC_REPLAYS" in caplog.text and "not used" in caplog.text
    assert result.model_version == f"item2vec-{world.tag}+hw2"


def test_songs_are_found_on_the_owners_first_radio_once_not_at_build(
    world: World, pool: ConnectionPool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Building stays quick, so a radio check's build lock is never held for the ~10 s
    it takes to find thousands of songs in the real index."""
    r = Radio(world)
    folder = tmp_path / "personal"
    Replays((song("x", "y", world.items[r.rows[3]]["apple_id"]),), 5).save(folder)
    owner = uuid.uuid4()
    settings = Item2VecSettings(replays=True, personal_dir=folder, personal_owner=owner)
    calls: list[int] = []
    real = item2vec.replayed_artists

    def counting(replays: Replays, idx: SongIndex) -> Counter[str]:
        calls.append(1)
        return real(replays, idx)

    monkeypatch.setattr(item2vec, "replayed_artists", counting)
    neighbours = LocalNeighbours(index(world))
    deps = GeneratorDeps(pool=pool, catalog=None)

    first = Item2VecGenerator(deps, settings, neighbours=neighbours, fill=NoFill())
    second = Item2VecGenerator(deps, settings, neighbours=neighbours, fill=NoFill())
    assert calls == []  # built, nothing looked up
    first.generate(uuid.uuid4(), r.seed, n=5)
    assert calls == []  # someone else's radio never needs them
    assert first.generate(owner, r.seed, n=5).model_version.endswith("+replays")
    assert second.generate(owner, r.seed, n=5).model_version.endswith("+replays")
    assert calls == [1]  # once per process and index


def test_a_tester_check_on_the_owners_login_never_uses_the_owners_replays(
    world: World,
    pool: ConnectionPool,
    make_client: Callable[..., TestClient],
    new_user: Callable[[], User],
    tmp_path: Path,
) -> None:
    r = Radio(world)
    owner = new_user()
    replays = OwnerReplays.of(owner.id, Counter({r.replayed: 3}))
    neighbours = LocalNeighbours(index(world))

    def build(deps: GeneratorDeps) -> RadioGenerator:
        return Item2VecGenerator(deps, fill=NoFill(), neighbours=neighbours, replays=replays)

    checks = tmp_path / "checks"
    service = RadioChecks(
        checks,
        GeneratorDeps(pool=pool, catalog=None),
        {name: RadioMethod(name, "test", build) for name in ("baseline", "baseline_labels")},
    )
    client = make_client(radio_checks_service=service)
    consent = {"first_name": "Ada", "last_name": "Lovelace", "consent_text": "ok"}
    tester = client.post("/dev/radio-checks/testers", json=consent, headers=owner.headers)

    def versions(**body: str) -> list[str]:
        body = {"seed_song_id": str(r.seed.id), **body}
        response = client.post("/dev/radio-checks", json=body, headers=owner.headers)
        assert response.status_code == 201, response.text
        record = json.loads((checks / f"{response.json()['id']}.json").read_text())
        return [radio["model_version"] for radio in record["radios"]]

    # Same login, same seed: the owner's own check counts the replays, the tester's not.
    assert all(v.endswith("+replays") for v in versions())
    testers = versions(tester_id=tester.json()["id"])
    assert len(testers) == 2 and not any("+replays" in v for v in testers)
