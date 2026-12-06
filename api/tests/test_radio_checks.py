"""Dev radio checks: blind radios per method, one vote per song, results in a local file."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from kwamz_api.generators.methods import (
    METHODS,
    RadioMethod,
    baseline_floor10,
    forced_stand_in,
    has_local_index,
    has_personal,
    run_and_measure,
    stand_in,
    stand_in_personal,
)
from kwamz_api.generators.seeds import (
    DEFAULT_FINDERS,
    STAND_IN_FINDERS,
    StandIn,
    by_name,
    is_seed_itself,
    known,
    personal,
)
from kwamz_api.radio_checks import RadioChecks
from kwamz_core.radio import GeneratorDeps, RadioGenerator, RadioResult
from kwamz_core.songs import Song, SongId

from .conftest import FakeGenerator, User


def method(name: str, songs: list[SongId]) -> RadioMethod:
    return RadioMethod(name, f"test method {name}", lambda _deps: FakeGenerator(pool=songs))


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    return tmp_path / "radio-checks"


@pytest.fixture
def checks_client(
    make_client: Callable[..., TestClient], catalog: list[SongId], folder: Path
) -> Callable[..., TestClient]:
    def make(**methods: list[SongId]) -> TestClient:
        service = RadioChecks(
            folder,
            GeneratorDeps(pool=None, catalog=None),  # type: ignore[arg-type]
            {name: method(name, songs) for name, songs in methods.items()},
            shuffle=lambda _names: None,  # keep the given order, so tests know which is which
        )
        return make_client(radio_checks_service=service)

    return make


def create(client: TestClient, user: User, seed: SongId, n: int = 3) -> dict[str, Any]:
    response = client.post(
        "/dev/radio-checks",
        json={"seed_song_id": str(seed), "songs_per_radio": n},
        headers=user.headers,
    )
    assert response.status_code == 201, response.text
    return response.json()


def ids(radio: dict[str, Any]) -> list[str]:
    return [t["id"] for t in radio["tracks"]]


def test_without_dev_tools_radio_checks_do_not_exist(
    client: TestClient, user: User, catalog: list[SongId]
) -> None:
    response = client.post(
        "/dev/radio-checks", json={"seed_song_id": str(catalog[0])}, headers=user.headers
    )
    assert response.status_code == 404


def test_each_method_makes_a_blind_radio_and_the_file_says_which(
    checks_client: Callable[..., TestClient], user: User, catalog: list[SongId], folder: Path
) -> None:
    seed, *songs = catalog
    client = checks_client(first=songs[0:3], second=songs[2:5])

    check = create(client, user, seed)

    assert [r["label"] for r in check["radios"]] == ["Radio 1", "Radio 2"]
    assert ids(check["radios"][0]) == [str(s) for s in songs[0:3]]
    assert ids(check["radios"][1]) == [str(s) for s in songs[2:5]]
    assert "method" not in json.dumps(check)  # the app never learns which is which
    record = json.loads((folder / f"{check['id']}.json").read_text())
    assert [r["method"] for r in record["radios"]] == ["first", "second"]
    assert record["tester"] == "owner"
    assert str(user.id) not in json.dumps(record)
    assert record["songs"][str(songs[0])]["title"].startswith("Song 1 ")


def test_one_vote_counts_in_every_radio_with_that_song(
    checks_client: Callable[..., TestClient], user: User, catalog: list[SongId], folder: Path
) -> None:
    seed, *songs = catalog
    client = checks_client(first=songs[0:3], second=songs[2:5])
    check = create(client, user, seed)
    shared = str(songs[2])

    voted = client.put(
        f"/dev/radio-checks/{check['id']}/votes/{shared}",
        json={"similar": True},
        headers=user.headers,
    )
    client.put(
        f"/dev/radio-checks/{check['id']}/votes/{songs[0]}",
        json={"similar": False},
        headers=user.headers,
    )

    assert voted.status_code == 200
    again = client.get(f"/dev/radio-checks/{check['id']}", headers=user.headers).json()
    assert again["votes"] == {shared: True, str(songs[0]): False}
    record = json.loads((folder / f"{check['id']}.json").read_text())
    assert record["votes"] == {shared: True, str(songs[0]): False}


def test_a_vote_for_a_song_outside_the_check_is_refused(
    checks_client: Callable[..., TestClient], user: User, catalog: list[SongId]
) -> None:
    seed, *songs = catalog
    client = checks_client(first=songs[0:3])
    check = create(client, user, seed)

    response = client.put(
        f"/dev/radio-checks/{check['id']}/votes/{songs[10]}",
        json={"similar": True},
        headers=user.headers,
    )
    missing = client.get(f"/dev/radio-checks/{songs[10]}", headers=user.headers)

    assert response.status_code == 404
    assert missing.status_code == 404


def test_a_radio_that_comes_up_short_is_shown_short(
    checks_client: Callable[..., TestClient], user: User, catalog: list[SongId]
) -> None:
    seed, *songs = catalog
    client = checks_client(full=songs[0:5], short=songs[5:7])

    check = create(client, user, seed, n=5)

    assert [(len(r["tracks"]), r["short_by"]) for r in check["radios"]] == [(5, 0), (2, 3)]


def test_banned_songs_and_the_seed_stay_out(
    checks_client: Callable[..., TestClient], user: User, catalog: list[SongId]
) -> None:
    seed, *songs = catalog
    client = checks_client(first=[seed, *songs[0:4]])
    assert client.put(f"/bans/{songs[0]}", headers=user.headers).status_code == 204

    check = create(client, user, seed)

    assert ids(check["radios"][0]) == [str(s) for s in songs[1:4]]


MEASURED = StandIn("fallback_artist", 0.812345)


class Forced:
    """A "plain" method and a forced stand-in "forced" one, with a fake forced run that
    reports `stand_in`; `made` records the order the radios were made in."""

    def __init__(
        self,
        make_client: Callable[..., TestClient],
        folder: Path,
        songs: list[SongId],
        stand_in: StandIn | None = MEASURED,
        available: bool = True,
        for_user: Callable[[UUID], bool] = lambda _u: True,
    ) -> None:
        self.made: list[str] = []
        self.asked: list[tuple[SongId, UUID]] = []

        def plain(exclude: frozenset[SongId]) -> list[SongId]:
            self.made.append("plain")
            return [s for s in songs[0:3] if s not in exclude]

        def run(
            _conn: object,
            gen: RadioGenerator,
            user_id: UUID,
            seed: Song,
            n: int,
            exclude: frozenset[SongId],
        ) -> tuple[RadioResult, StandIn | None]:
            self.made.append("forced")
            self.asked.append((seed.id, user_id))
            return gen.generate(user_id, seed, n=n, exclude=exclude), stand_in

        service = RadioChecks(
            folder,
            GeneratorDeps(pool=None, catalog=None),  # type: ignore[arg-type]
            {
                "plain": RadioMethod("plain", "test", lambda _d: FakeGenerator(override=plain)),
                "forced": forced_stand_in(
                    "forced",
                    "test stand-in",
                    lambda _deps, _finders: FakeGenerator(pool=songs[3:6]),
                    available=lambda: available,
                    for_user=for_user,
                ),
            },
            shuffle=lambda _names: None,
            run_forced=run,
        )
        self.client = make_client(radio_checks_service=service)


def test_a_forced_stand_in_saves_its_closeness_to_the_seed_but_never_shows_it(
    make_client: Callable[..., TestClient], user: User, catalog: list[SongId], folder: Path
) -> None:
    seed, *songs = catalog
    f = Forced(make_client, folder, songs)

    check = create(f.client, user, seed)

    assert ids(check["radios"][1]) == [str(s) for s in songs[3:6]]
    assert "closeness" not in json.dumps(check)
    assert "seed_strategy" not in json.dumps(check)
    assert f.asked == [(seed, user.id)]
    plain, forced = json.loads((folder / f"{check['id']}.json").read_text())["radios"]
    assert "stand_in_closeness" not in plain
    assert forced["stand_in_closeness"] == 0.8123
    assert forced["seed_strategy"] == "direct"  # what the generator reported


def test_forced_radios_are_made_first_but_keep_their_blind_label(
    make_client: Callable[..., TestClient], user: User, catalog: list[SongId], folder: Path
) -> None:
    seed, *songs = catalog
    f = Forced(make_client, folder, songs)

    check = create(f.client, user, seed)

    assert f.made == ["forced", "plain"]
    record = json.loads((folder / f"{check['id']}.json").read_text())
    assert [(r["label"], r["method"]) for r in record["radios"]] == [
        ("Radio 1", "plain"),
        ("Radio 2", "forced"),
    ]
    assert ids(check["radios"][0]) == [str(s) for s in songs[0:3]]


def test_a_forced_radio_without_any_stand_in_saves_no_seed_strategy(
    make_client: Callable[..., TestClient], user: User, catalog: list[SongId], folder: Path
) -> None:
    seed, *songs = catalog
    f = Forced(make_client, folder, songs, stand_in=StandIn(None, None))

    check = create(f.client, user, seed)

    plain, forced = json.loads((folder / f"{check['id']}.json").read_text())["radios"]
    assert plain["seed_strategy"] == "direct"
    assert forced["seed_strategy"] is None
    assert forced["stand_in_closeness"] is None


def test_an_unmeasured_forced_radio_keeps_its_seed_strategy(
    make_client: Callable[..., TestClient], user: User, catalog: list[SongId], folder: Path
) -> None:
    seed, *songs = catalog
    f = Forced(make_client, folder, songs, stand_in=None)

    check = create(f.client, user, seed)

    _, forced = json.loads((folder / f"{check['id']}.json").read_text())["radios"]
    assert forced["seed_strategy"] == "direct"
    assert forced["stand_in_closeness"] is None


def test_a_check_leaves_out_methods_it_cannot_build_here(
    make_client: Callable[..., TestClient], user: User, catalog: list[SongId], folder: Path
) -> None:
    seed, *songs = catalog
    f = Forced(make_client, folder, songs, available=False)

    check = create(f.client, user, seed)

    assert [ids(r) for r in check["radios"]] == [[str(s) for s in songs[0:3]]]
    record = json.loads((folder / f"{check['id']}.json").read_text())
    assert [r["method"] for r in record["radios"]] == ["plain"]
    assert f.asked == []


def test_a_check_leaves_out_methods_not_for_this_user(
    make_client: Callable[..., TestClient], user: User, catalog: list[SongId], folder: Path
) -> None:
    seed, *songs = catalog
    f = Forced(make_client, folder, songs, for_user=lambda u: u != user.id)

    check = create(f.client, user, seed)

    assert [r["label"] for r in check["radios"]] == ["Radio 1"]
    record = json.loads((folder / f"{check['id']}.json").read_text())
    assert [r["method"] for r in record["radios"]] == ["plain"]
    assert f.asked == []


def test_only_the_owner_gets_the_personal_stand_in(monkeypatch: pytest.MonkeyPatch) -> None:
    owner = uuid4()
    monkeypatch.setenv("ITEM2VEC_PERSONAL_OWNER", str(owner))
    mine = METHODS["stand_in_personal"]
    assert mine.for_user(owner) and not mine.for_user(uuid4())
    assert METHODS["stand_in"].for_user(uuid4())


def test_a_generator_off_the_local_index_is_not_measured() -> None:
    gen = FakeGenerator(pool=[uuid4()])
    result, stand_in = run_and_measure(None, gen, uuid4(), None, 1, frozenset())  # type: ignore[arg-type]
    assert stand_in is None and result.seed_strategy == "direct"


def test_the_check_methods_and_their_finders() -> None:
    assert list(METHODS)[:3] == ["baseline", "stand_in", "stand_in_personal"]
    baseline, plain, mine = list(METHODS.values())[:3]
    floor10 = METHODS["baseline_floor10"]
    assert list(METHODS)[-1] == "baseline_floor10"
    assert floor10.stand_in is None and floor10.available is baseline_floor10.has_listener_data
    assert baseline.stand_in is None and baseline.available() is True
    assert plain.stand_in == stand_in.FINDERS and plain.available is has_local_index
    assert mine.stand_in == stand_in_personal.FINDERS and mine.available is has_personal
    # stand-ins never find the seed itself; only the personal one uses the playlists
    for finders in (stand_in.FINDERS, stand_in_personal.FINDERS):
        assert finders and not [f for f in finders if is_seed_itself(f)]
    assert personal.playlist_stand_in not in stand_in.FINDERS
    assert (personal.playlist_stand_in, *stand_in.FINDERS) == stand_in_personal.FINDERS
    assert is_seed_itself(known.in_index) and is_seed_itself(by_name.in_index)
    assert {f for f in DEFAULT_FINDERS if not is_seed_itself(f)} == set(STAND_IN_FINDERS)
    assert set(STAND_IN_FINDERS) == set(stand_in_personal.FINDERS)
