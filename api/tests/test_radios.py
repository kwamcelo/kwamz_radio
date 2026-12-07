import uuid
from collections.abc import Callable

import psycopg
import pytest
from fastapi.testclient import TestClient

from kwamz_core.songs import SongId

from .conftest import FakeGenerator, User


def create(client: TestClient, user: User, seed: SongId, parent: str | None = None) -> dict:
    body: dict = {"seed_song_id": str(seed)}
    if parent:
        body["parent_radio_id"] = parent
    response = client.post("/radios", headers=user.headers, json=body)
    assert response.status_code == 201, response.text
    return response.json()


def track_ids(radio: dict) -> list[str]:
    return [t["song"]["id"] for t in radio["tracks"]]


def test_create_radio_with_generator(client: TestClient, user: User, catalog: list[SongId]) -> None:
    radio = create(client, user, catalog[0])

    assert radio["seed_song"]["id"] == str(catalog[0])
    assert radio["model_version"] == "fake-1"
    assert radio["seed_strategy"] == "direct"
    assert radio["parent_radio_id"] is None
    assert [t["position"] for t in radio["tracks"]] == list(range(20))
    seed, *new = track_ids(radio)
    assert seed == str(catalog[0])  # the seed plays first...
    assert str(catalog[0]) not in new  # ...and only once
    assert len(set(new)) == 19


def test_radio_is_saved_and_replayable(
    client: TestClient, user: User, catalog: list[SongId]
) -> None:
    radio = create(client, user, catalog[0])

    assert client.get(f"/radios/{radio['id']}", headers=user.headers).json() == radio
    assert client.get("/radios", headers=user.headers).json() == [radio]


def test_banned_songs_are_excluded(client: TestClient, user: User, catalog: list[SongId]) -> None:
    for song in catalog[1:4]:
        assert client.put(f"/bans/{song}", headers=user.headers).status_code == 204

    radio = create(client, user, catalog[0])
    assert not {str(s) for s in catalog[1:4]} & set(track_ids(radio))


def test_keep_going_continues_without_repeats(
    client: TestClient, user: User, catalog: list[SongId]
) -> None:
    first = create(client, user, catalog[0])
    second = create(client, user, catalog[0], parent=first["id"])

    assert second["parent_radio_id"] == first["id"]
    assert len(second["tracks"]) == 20
    assert not set(track_ids(first)) & set(track_ids(second))

    # The original radio is untouched.
    assert client.get(f"/radios/{first['id']}", headers=user.headers).json() == first


def test_users_only_see_their_own_radios(
    client: TestClient, new_user: Callable[[], User], catalog: list[SongId]
) -> None:
    alice, bob = new_user(), new_user()
    radio = create(client, alice, catalog[0])

    assert client.get("/radios", headers=bob.headers).json() == []
    assert client.get(f"/radios/{radio['id']}", headers=bob.headers).status_code == 404
    keep_going = client.post(
        "/radios",
        headers=bob.headers,
        json={"seed_song_id": str(catalog[0]), "parent_radio_id": radio["id"]},
    )
    assert keep_going.status_code == 404


def test_unknown_seed_is_404(client: TestClient, user: User) -> None:
    response = client.post(
        "/radios", headers=user.headers, json={"seed_song_id": str(uuid.uuid4())}
    )
    assert response.status_code == 404


def test_no_generator_configured_is_503(
    make_client: Callable[..., TestClient], user: User, catalog: list[SongId]
) -> None:
    client = make_client(generator=None, settings={"radio_generator": ""})
    response = client.post("/radios", headers=user.headers, json={"seed_song_id": str(catalog[0])})
    assert response.status_code == 503


def test_short_radio_is_503_and_not_saved(
    client: TestClient, user: User, catalog: list[SongId], generator: FakeGenerator
) -> None:
    for output in ([], list(catalog[1:19])):  # nothing; 18 new songs
        generator.override = lambda _exclude, out=output: out
        response = client.post(
            "/radios", headers=user.headers, json={"seed_song_id": str(catalog[0])}
        )
        assert response.status_code == 503
    assert client.get("/radios", headers=user.headers).json() == []


def test_keep_going_that_runs_out_is_503(
    client: TestClient, user: User, catalog: list[SongId]
) -> None:
    # 50-song catalog minus the seed minus 40 already played leaves 9.
    first = create(client, user, catalog[0])
    second = create(client, user, catalog[0], parent=first["id"])
    third = client.post(
        "/radios",
        headers=user.headers,
        json={"seed_song_id": str(catalog[0]), "parent_radio_id": second["id"]},
    )
    assert third.status_code == 503
    assert len(client.get("/radios", headers=user.headers).json()) == 2


def test_invalid_generator_output_is_rejected(
    make_client: Callable[..., TestClient],
    user: User,
    catalog: list[SongId],
    generator: FakeGenerator,
) -> None:
    client = make_client(raise_server_exceptions=False)
    bad_outputs = [
        lambda _e: [catalog[1], catalog[1]],  # duplicate
        lambda _e: list(catalog[1:21]),  # 20 new songs plus the seed is 21 tracks
        lambda _e: [catalog[0]],  # the seed itself
    ]
    for output in bad_outputs:
        generator.override = output
        response = client.post(
            "/radios", headers=user.headers, json={"seed_song_id": str(catalog[0])}
        )
        assert response.status_code == 500
    assert client.get("/radios", headers=user.headers).json() == []


def test_dummy_generator_is_the_default(
    make_client: Callable[..., TestClient], user: User, catalog: list[SongId]
) -> None:
    client = make_client(generator=None)  # RADIO_GENERATOR defaults to "dummy"
    seed = client.get("/search", params={"q": "m83"}, headers=user.headers).json()["songs"][0]

    radio = create(client, user, seed["id"])
    assert radio["model_version"] == "dummy-v1"
    assert len(radio["tracks"]) == 20
    # The stubbed catalog has one other M83 song; the rest is filled from known songs.
    assert radio["tracks"][0]["song"]["id"] == seed["id"]
    assert radio["tracks"][1]["song"]["title"] == "Wait"


def test_tracks_show_the_users_own_likes_and_bans(
    client: TestClient, new_user: Callable[[], User], catalog: list[SongId]
) -> None:
    owner, other = new_user(), new_user()
    radio = create(client, owner, catalog[0])
    liked, banned = radio["tracks"][0]["song"]["id"], radio["tracks"][1]["song"]["id"]
    assert client.put(f"/likes/{liked}", headers=owner.headers).status_code == 204
    assert client.put(f"/bans/{banned}", headers=owner.headers).status_code == 204
    assert client.put(f"/likes/{banned}", headers=other.headers).status_code == 204

    # the list: reopening the radio would replace the banned song
    tracks = client.get("/radios", headers=owner.headers).json()[0]["tracks"]

    flags = {t["song"]["id"]: (t["liked"], t["banned"]) for t in tracks}
    assert flags[liked] == (True, False)
    assert flags[banned] == (False, True)  # another user's like doesn't show
    assert all(f == (False, False) for s, f in flags.items() if s not in {liked, banned})
    assert [t["song"]["id"] for t in tracks] == track_ids(radio)  # order is unchanged


def test_keep_going_excludes_every_radio_in_the_chain(
    client: TestClient,
    user: User,
    catalog: list[SongId],
    generator: FakeGenerator,
    db: psycopg.Connection,
) -> None:
    for i in range(20):  # 3 radios x 20 + the seed needs more than the 50-song catalog
        row = db.execute(
            "insert into songs (title, artist) values (%s, 'Extra') returning id", (f"Extra {i}",)
        ).fetchone()
        assert row is not None
        generator.pool.append(row[0])
    first = create(client, user, catalog[0])
    second = create(client, user, catalog[0], parent=first["id"])
    third = create(client, user, catalog[0], parent=second["id"])

    assert third["parent_radio_id"] == second["id"]
    assert len(third["tracks"]) == 20
    earlier = set(track_ids(first)) | set(track_ids(second))
    assert not earlier & set(track_ids(third))
    assert str(catalog[0]) not in track_ids(third)  # never the seed
    # Every radio in the chain is unchanged, so each replays exactly as it was.
    for radio in (first, second):
        assert client.get(f"/radios/{radio['id']}", headers=user.headers).json() == radio


def test_list_shows_continuations_newest_first(
    client: TestClient, user: User, catalog: list[SongId]
) -> None:
    first = create(client, user, catalog[0])
    second = create(client, user, catalog[0], parent=first["id"])

    listed = client.get("/radios", headers=user.headers).json()

    assert [r["id"] for r in listed] == [second["id"], first["id"]]
    assert listed[0]["parent_radio_id"] == first["id"]


# --- banned songs are replaced when a radio is reopened --------------------------------


def ban(client: TestClient, user: User, song: str | SongId) -> None:
    assert client.put(f"/bans/{song}", headers=user.headers).status_code == 204


def reopen(client: TestClient, user: User, radio: dict) -> dict:
    response = client.get(f"/radios/{radio['id']}", headers=user.headers)
    assert response.status_code == 200, response.text
    return response.json()


def first_left(catalog: list[SongId], count: int) -> Callable[[frozenset[SongId]], list[SongId]]:
    """A generator output: the first `count` catalog songs not excluded."""
    return lambda exclude: [s for s in catalog if s not in exclude][:count]


def test_a_banned_track_is_replaced_in_place_on_reopen_and_saved(
    client: TestClient, user: User, catalog: list[SongId]
) -> None:
    radio = create(client, user, catalog[0])
    before = track_ids(radio)
    ban(client, user, before[5])

    reopened = reopen(client, user, radio)

    after = track_ids(reopened)
    assert [t["position"] for t in reopened["tracks"]] == list(range(20))
    assert after[:5] + after[6:] == before[:5] + before[6:]  # nothing else moves
    assert after[5] == str(catalog[20])  # new: the generator's next song, never the seed
    assert not reopened["tracks"][5]["banned"]
    assert reopen(client, user, radio) == reopened  # saved: the next reopen is the same
    assert client.get("/radios", headers=user.headers).json() == [reopened]


def test_several_bans_get_distinct_new_songs_never_banned_ones(
    client: TestClient, user: User, catalog: list[SongId]
) -> None:
    radio = create(client, user, catalog[0])
    before = track_ids(radio)
    for i in (1, 7, 19):
        ban(client, user, before[i])
    ban(client, user, catalog[20])  # banned elsewhere: never a replacement

    after = track_ids(reopen(client, user, radio))

    assert [after[i] for i in (1, 7, 19)] == [str(c) for c in catalog[21:24]]
    assert len(after) == len(set(after)) == 20
    assert {i for i in range(20) if after[i] != before[i]} == {1, 7, 19}


def test_a_banned_song_with_no_replacement_is_dropped(
    client: TestClient, user: User, catalog: list[SongId], generator: FakeGenerator
) -> None:
    radio = create(client, user, catalog[0])
    before = track_ids(radio)
    ban(client, user, before[3])
    ban(client, user, before[4])
    generator.override = first_left(catalog, 1)  # one song for two bans: the first gets it

    reopened = reopen(client, user, radio)

    assert [t["position"] for t in reopened["tracks"]] == [*range(4), *range(5, 20)]
    after = track_ids(reopened)
    assert after[3] == str(catalog[20]) and before[4] not in after
    assert reopen(client, user, radio) == reopened


def test_songs_the_generator_should_not_have_returned_are_refused(
    client: TestClient, user: User, catalog: list[SongId], generator: FakeGenerator
) -> None:
    radio = create(client, user, catalog[0])
    before = track_ids(radio)
    ban(client, user, before[2])
    # the seed, a song already in the radio, the banned one itself
    generator.override = lambda _: [catalog[0], uuid.UUID(before[9]), uuid.UUID(before[2])]

    after = track_ids(reopen(client, user, radio))

    assert after == before[:2] + before[3:]  # dropped


def test_a_replacement_is_in_no_radio_of_the_chain(
    client: TestClient, user: User, catalog: list[SongId]
) -> None:
    first = create(client, user, catalog[0])  # catalog 0-19
    second = create(client, user, catalog[0], parent=first["id"])  # catalog 20-39
    ban(client, user, track_ids(first)[5])
    ban(client, user, track_ids(second)[5])

    # neither the radio it continues nor the one continuing it
    assert track_ids(reopen(client, user, first))[5] == str(catalog[40])
    assert track_ids(reopen(client, user, second))[5] == str(catalog[41])


def test_unbanned_radios_never_call_the_generator(
    client: TestClient, user: User, catalog: list[SongId], generator: FakeGenerator
) -> None:
    radio = create(client, user, catalog[0])
    ban(client, user, catalog[40])  # not in this radio
    calls: list[frozenset[SongId]] = []
    generator.override = lambda exclude: calls.append(exclude) or []

    assert reopen(client, user, radio) == radio
    assert calls == []


def test_only_the_users_own_bans_count(
    client: TestClient, new_user: Callable[[], User], catalog: list[SongId]
) -> None:
    owner, other = new_user(), new_user()
    radio = create(client, owner, catalog[0])
    ban(client, other, track_ids(radio)[4])

    assert reopen(client, owner, radio) == radio


def test_if_the_generator_fails_banned_songs_are_hidden_not_dropped(
    client: TestClient, user: User, catalog: list[SongId], generator: FakeGenerator
) -> None:
    radio = create(client, user, catalog[0])
    before = track_ids(radio)
    ban(client, user, before[6])

    def broken(_: frozenset[SongId]) -> list[SongId]:
        raise RuntimeError("model unavailable")

    generator.override = broken
    assert track_ids(reopen(client, user, radio)) == before[:6] + before[7:]
    generator.override = None  # back: now it is replaced, and saved
    assert track_ids(reopen(client, user, radio))[6] == str(catalog[20])


def test_without_a_generator_banned_songs_are_hidden_and_nothing_is_saved(
    make_client: Callable[..., TestClient], user: User, catalog: list[SongId]
) -> None:
    radio = create(make_client(), user, catalog[0])
    before = track_ids(radio)
    client = make_client(generator=None, settings={"radio_generator": ""})
    ban(client, user, before[6])

    assert track_ids(reopen(client, user, radio)) == before[:6] + before[7:]
    listed = client.get("/radios", headers=user.headers).json()[0]
    assert track_ids(listed) == before


def test_a_banned_seed_stays_at_the_top(
    client: TestClient, user: User, catalog: list[SongId], generator: FakeGenerator
) -> None:
    ban(client, user, catalog[0])
    generator.pool.insert(0, catalog[0])  # would be picked if the seed were replaced
    radio = create(client, user, catalog[0])
    calls: list[frozenset[SongId]] = []
    generator.override = lambda exclude: calls.append(exclude) or []

    reopened = reopen(client, user, radio)

    assert reopened == radio  # the seed is shown, flagged banned, and kept
    assert reopened["tracks"][0]["banned"] and calls == []


def song_by(db: psycopg.Connection, artist: str) -> SongId:
    row = db.execute(
        "insert into songs (title, artist) values ('Other', %s) returning id", (artist,)
    ).fetchone()
    assert row is not None
    return row[0]


def test_replacements_follow_the_generators_order_with_no_artist_spacing(
    client: TestClient,
    user: User,
    catalog: list[SongId],
    generator: FakeGenerator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    radio = create(client, user, catalog[0])  # every song by one artist
    before = track_ids(radio)
    ban(client, user, before[3])
    ban(client, user, before[8])
    # unusable songs (already in the radio, the seed) are skipped, the rest taken in order
    in_radio = uuid.UUID(before[10])
    generator.override = lambda _: [in_radio, catalog[33], catalog[0], catalog[31], catalog[32]]
    asked: list[int] = []
    generate = generator.generate
    monkeypatch.setattr(
        generator,
        "generate",
        lambda u, s, n, exclude: asked.append(n) or generate(u, s, n, exclude),
    )

    after = track_ids(reopen(client, user, radio))

    # the same artist as their neighbours: replacements aren't spaced out
    assert (after[3], after[8]) == (str(catalog[33]), str(catalog[31]))
    assert asked == [2 + 10]  # a margin over the bans


def test_a_replacement_is_in_no_sibling_radio(
    client: TestClient,
    user: User,
    catalog: list[SongId],
    generator: FakeGenerator,
    db: psycopg.Connection,
) -> None:
    extra = [song_by(db, f"Extra {uuid.uuid4().hex[:6]}") for _ in range(15)]
    a = create(client, user, catalog[0])  # catalog 0-19
    b = create(client, user, catalog[0], parent=a["id"])  # catalog 20-39
    # C also continues A (e.g. "keep going" on A again): catalog 40-49 and 10 extras
    generator.override = lambda _: [*catalog[40:], *extra[:10]]
    c = create(client, user, catalog[0], parent=a["id"])
    generator.override = None
    generator.pool += extra
    ban(client, user, track_ids(b)[0])

    new = track_ids(reopen(client, user, b))[0]

    assert new == str(extra[10])  # not catalog[40], which is in sibling C
    assert new not in set(track_ids(a)) | set(track_ids(c))


def test_a_racing_reopen_that_replaced_the_song_first_wins(
    client: TestClient,
    user: User,
    catalog: list[SongId],
    generator: FakeGenerator,
    db: psycopg.Connection,
) -> None:
    radio = create(client, user, catalog[0])
    banned = track_ids(radio)[5]
    ban(client, user, banned)

    def racing(_: frozenset[SongId]) -> list[SongId]:
        # another reopen swaps it while this one's generator runs
        db.execute("delete from radio_tracks where radio_id = %s and position = 5", (radio["id"],))
        db.execute(
            "insert into radio_tracks (radio_id, position, song_id) values (%s, 5, %s)",
            (radio["id"], catalog[45]),
        )
        return [catalog[20]]

    generator.override = racing

    after = track_ids(reopen(client, user, radio))

    assert after[5] == str(catalog[45]) and str(catalog[20]) not in after
    assert len(after) == 20
