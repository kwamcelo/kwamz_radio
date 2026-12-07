"""Dev radio checks: blind radios per method, one vote per song, results in a local file."""

import fcntl
import hashlib
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg import sql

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
from kwamz_api.radio_checks import CONSENT_FILE, CONSENT_LOCK, RadioChecks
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
    assert list(METHODS)[6] == "baseline_floor10"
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


CONSENT = "You agree to score some radios."


def add_tester(client: TestClient, user: User, first: str = "Ada", last: str = "Lovelace") -> str:
    response = client.post(
        "/dev/radio-checks/testers",
        json={"first_name": first, "last_name": last, "consent_text": CONSENT},
        headers=user.headers,
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


def create_for_tester(client: TestClient, user: User, seed: SongId, tester: str) -> Any:
    return client.post(
        "/dev/radio-checks",
        json={"seed_song_id": str(seed), "tester_id": tester},
        headers=user.headers,
    )


class Recording(FakeGenerator):
    """A fake generator that remembers who each radio was made for and what it left out."""

    def __init__(self, pool: list[SongId]) -> None:
        super().__init__(pool=pool)
        self.asked: list[tuple[UUID, frozenset[SongId]]] = []

    def generate(
        self, user_id: UUID, seed: Song, n: int = 20, exclude: frozenset[SongId] = frozenset()
    ) -> RadioResult:
        self.asked.append((user_id, exclude))
        return super().generate(user_id, seed, n, exclude)


def service_for_testers(folder: Path, gens: Mapping[str, RadioGenerator]) -> RadioChecks:
    return RadioChecks(
        folder,
        GeneratorDeps(pool=None, catalog=None),  # type: ignore[arg-type]
        {name: RadioMethod(name, "test", lambda _d, g=g: g) for name, g in gens.items()},
        shuffle=lambda _names: None,
    )


def test_a_testers_name_is_only_in_the_consent_file(
    checks_client: Callable[..., TestClient], user: User, catalog: list[SongId], folder: Path
) -> None:
    seed, *songs = catalog
    client = checks_client(baseline=songs[0:15], baseline_labels=songs[5:20], other=songs[0:3])

    tester = add_tester(client, user, " Ada ", "Lovelace")
    response = create_for_tester(client, user, seed, tester)

    assert response.status_code == 201, response.text
    check = response.json()
    assert "Ada" not in response.text and "Lovelace" not in response.text
    assert tester not in response.text
    lines = (folder / "consent.jsonl").read_text().splitlines()
    [consent] = [json.loads(line) for line in lines]
    assert consent["tester"] == tester
    assert (consent["first_name"], consent["last_name"]) == ("Ada", "Lovelace")
    assert consent["consent_sha256"] == hashlib.sha256(CONSENT.encode()).hexdigest()
    assert consent["consented_at"]
    files = [p for p in folder.iterdir() if p.name not in (CONSENT_FILE, CONSENT_LOCK)]
    assert [p.name for p in files] == [f"{check['id']}.json"]
    text = files[0].read_text()
    assert "Ada" not in text and "Lovelace" not in text
    record = json.loads(text)
    assert record["tester"] == tester
    # Always the same two methods, 10 new songs each; never the owner's other methods.
    assert [r["method"] for r in record["radios"]] == ["baseline", "baseline_labels"]
    assert record["songs_per_radio"] == check["songs_per_radio"] == 10
    assert [len(r["tracks"]) for r in check["radios"]] == [10, 10]
    assert [r["label"] for r in check["radios"]] == ["Radio 1", "Radio 2"]


def test_testers_radios_ignore_the_owners_bans_and_are_made_as_the_tester(
    make_client: Callable[..., TestClient], user: User, catalog: list[SongId], folder: Path
) -> None:
    seed, *songs = catalog
    gens = {"baseline": Recording(songs[0:12]), "baseline_labels": Recording(songs[0:12])}
    client = make_client(radio_checks_service=service_for_testers(folder, gens))
    assert client.put(f"/bans/{songs[0]}", headers=user.headers).status_code == 204
    tester = add_tester(client, user)

    check = create_for_tester(client, user, seed, tester).json()

    assert ids(check["radios"][0])[0] == str(songs[0])  # the owner's ban doesn't apply
    for gen in gens.values():
        assert gen.asked == [(UUID(tester), frozenset({seed}))]


def test_a_tester_check_needs_a_consent_on_file(
    checks_client: Callable[..., TestClient], user: User, catalog: list[SongId], folder: Path
) -> None:
    seed, *songs = catalog
    client = checks_client(baseline=songs[0:3], baseline_labels=songs[0:3])

    response = create_for_tester(client, user, seed, str(uuid4()))

    assert response.status_code == 404
    assert not folder.exists()


def test_a_tester_needs_both_names(
    checks_client: Callable[..., TestClient], user: User, catalog: list[SongId], folder: Path
) -> None:
    client = checks_client(baseline=catalog[1:3], baseline_labels=catalog[1:3])

    response = client.post(
        "/dev/radio-checks/testers",
        json={"first_name": "Ada", "last_name": "  ", "consent_text": CONSENT},
        headers=user.headers,
    )
    wrong_type = client.post(
        "/dev/radio-checks/testers",
        json={"first_name": ["Ada"], "last_name": "Lovelace"},
        headers=user.headers,
    )

    assert response.status_code == wrong_type.status_code == 422
    assert response.json() == {"detail": "Missing or invalid: last_name."}
    # the error names the fields but never repeats what was sent
    assert wrong_type.json() == {"detail": "Missing or invalid: consent_text, first_name."}
    assert "Ada" not in response.text + wrong_type.text
    assert "Lovelace" not in wrong_type.text
    assert not folder.exists()


def test_a_damaged_consent_line_is_skipped(
    checks_client: Callable[..., TestClient], user: User, catalog: list[SongId], folder: Path
) -> None:
    seed, *songs = catalog
    client = checks_client(baseline=songs[0:3], baseline_labels=songs[0:3])
    folder.mkdir(parents=True)
    (folder / "consent.jsonl").write_text('{"tester": "cut off\n[1, 2]\n{"other": 1}\n\n')
    tester = add_tester(client, user)

    response = create_for_tester(client, user, seed, tester)
    unknown = create_for_tester(client, user, seed, str(uuid4()))

    assert response.status_code == 201, response.text
    assert unknown.status_code == 404


def test_without_the_label_method_no_tester_check_is_started(
    checks_client: Callable[..., TestClient], user: User, catalog: list[SongId], folder: Path
) -> None:
    seed, *songs = catalog
    client = checks_client(baseline=songs[0:3])

    consent = client.post(
        "/dev/radio-checks/testers",
        json={"first_name": "Ada", "last_name": "Lovelace", "consent_text": CONSENT},
        headers=user.headers,
    )
    check = create_for_tester(client, user, seed, str(uuid4()))

    assert consent.status_code == check.status_code == 409
    assert "ITEM2VEC_LABELS_PATH" in consent.json()["detail"]
    assert not folder.exists()  # nothing saved, not even the name


USER_TABLES = ("users", "radios", "radio_tracks", "events", "likes", "bans", "imports")


def row_counts(db: psycopg.Connection) -> dict[str, int]:
    counts = {}
    for table in USER_TABLES:
        query = sql.SQL("select count(*) from {}").format(sql.Identifier(table))
        counts[table] = db.execute(query).fetchone()[0]  # type: ignore[index]
    return counts


def test_a_tester_check_writes_no_database_rows(
    checks_client: Callable[..., TestClient],
    user: User,
    catalog: list[SongId],
    db: psycopg.Connection,
) -> None:
    """So deleting a tester (radio_check_testers) never needs to touch the database."""
    seed, *songs = catalog
    client = checks_client(baseline=songs[0:15], baseline_labels=songs[5:20])
    tester = add_tester(client, user)  # also signs the owner in (their users row)
    before = row_counts(db)

    response = create_for_tester(client, user, seed, tester)
    voted = client.put(
        f"/dev/radio-checks/{response.json()['id']}/votes/{songs[5]}",
        json={"similar": True},
        headers=user.headers,
    )

    assert response.status_code == 201 and voted.status_code == 200, voted.text
    assert row_counts(db) == before


def test_adding_a_tester_takes_the_consent_lock(
    checks_client: Callable[..., TestClient],
    user: User,
    folder: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = checks_client(baseline=[], baseline_labels=[])
    held: list[bool] = []
    real_open = Path.open

    def spy_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == CONSENT_FILE:
            # Another process trying the lock now must be refused.
            with real_open(folder / CONSENT_LOCK) as f:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    held.append(False)
                    fcntl.flock(f, fcntl.LOCK_UN)
                except BlockingIOError:
                    held.append(True)
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", spy_open)
    tester = add_tester(client, user)
    monkeypatch.undo()

    assert held == [True]
    assert tester in (folder / CONSENT_FILE).read_text()
