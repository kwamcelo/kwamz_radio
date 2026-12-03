"""Dev radio checks: blind radios per method, one vote per song, results in a local file."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from kwamz_api.generators.methods import RadioMethod
from kwamz_api.radio_checks import RadioChecks
from kwamz_core.radio import GeneratorDeps
from kwamz_core.songs import SongId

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
