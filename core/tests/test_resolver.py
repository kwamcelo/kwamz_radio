"""Song resolver tests against recorded-style HTTP fixtures (no network).

Fixture bodies in `fixtures/resolver/` follow the real response shapes of the
ListenBrainz metadata lookup, MusicBrainz `/ws/2/recording?inc=isrcs` and the Apple
Music catalog `songs?filter[isrc]` / `search` endpoints.
"""

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
import psycopg
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from kwamz_core.apple import (
    API_BASE,
    AppleMusicClient,
    AppleMusicUnavailable,
    DeveloperTokenProvider,
)
from kwamz_core.musicbrainz import (
    LISTENBRAINZ_BASE,
    MUSICBRAINZ_BASE,
    USER_AGENT,
    ListenBrainzClient,
    MetadataUnavailable,
    MusicBrainzClient,
    RateLimiter,
)
from kwamz_core.resolver import (
    MatchMethod,
    MemoryLookupCache,
    MissReason,
    Resolution,
    SongResolver,
    match_report,
    normalize,
    pick_search_match,
)
from kwamz_core.songs import AppleSong, Song, upsert_apple_songs

FIXTURES = Path(__file__).parent / "fixtures" / "resolver"
MBID = UUID("b1a9c0e9-d987-4042-ae91-78d6a3267d69")
ARTIST_MBID = UUID("5b11f4ce-a62d-471e-81fc-a69a8278c7da")

LB = "api.listenbrainz.org/1/metadata/lookup/"
MB = f"musicbrainz.org/ws/2/recording/{MBID}"
APPLE_ISRC = "api.music.apple.com/v1/catalog/ca/songs"
APPLE_SEARCH = "api.music.apple.com/v1/catalog/ca/search"

APPLE_KEY_PEM = (
    ec.generate_private_key(ec.SECP256R1())
    .private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    .decode()
)


def fixture(name: str) -> httpx.Response:
    return httpx.Response(200, json=json.loads((FIXTURES / f"{name}.json").read_text()))


@dataclass
class FakeTime:
    now: float = 0.0
    sleeps: list[float] = field(default_factory=list)

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@dataclass
class FakeWeb:
    """Routes `host/path` to fixture responses (a list is served in order) and logs requests."""

    routes: dict[str, httpx.Response | list[httpx.Response]] = field(default_factory=dict)
    requests: list[httpx.Request] = field(default_factory=list)

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        route = self.routes.get(f"{request.url.host}{request.url.path}")
        if isinstance(route, list):
            route = route.pop(0)
        return route or httpx.Response(404, json={"error": "Not Found"})

    def hits(self, route: str) -> list[httpx.Request]:
        return [r for r in self.requests if f"{r.url.host}{r.url.path}" == route]


@dataclass
class Harness:
    web: FakeWeb
    time: FakeTime
    resolver: SongResolver


def make_harness(
    conn: psycopg.Connection,
    routes: dict[str, Any],
    cache: MemoryLookupCache | None = None,
    clock: Any = None,
) -> Harness:
    web, fake_time = FakeWeb(routes), FakeTime()
    transport = httpx.MockTransport(web.handler)
    apple = AppleMusicClient(
        DeveloperTokenProvider("TEAMID", "KEYID", APPLE_KEY_PEM),
        storefront="ca",
        http=httpx.Client(base_url=API_BASE, transport=transport),
    )
    resolver = SongResolver(
        conn,
        apple,
        listenbrainz=ListenBrainzClient(
            httpx.Client(base_url=LISTENBRAINZ_BASE, transport=transport), sleep=fake_time.sleep
        ),
        musicbrainz=MusicBrainzClient(
            httpx.Client(base_url=MUSICBRAINZ_BASE, transport=transport),
            limiter=RateLimiter(1.0, clock=fake_time.clock, sleep=fake_time.sleep),
            sleep=fake_time.sleep,
        ),
        cache=cache,
        **({"clock": clock} if clock else {}),
    )
    return Harness(web, fake_time, resolver)


HAPPY = {
    LB: fixture("listenbrainz_lookup_hit"),
    MB: fixture("musicbrainz_recording"),
    APPLE_ISRC: fixture("apple_songs_by_isrc"),
}


def unmatched_rows(conn: psycopg.Connection) -> list[tuple[Any, ...]]:
    return conn.execute(
        "select artist, title, reason, attempts, detail from unmatched_songs order by title"
    ).fetchall()


# --- Done when: happy path -----------------------------------------------------


def test_happy_path_resolves_mbid_isrc_and_apple_id(conn: psycopg.Connection) -> None:
    h = make_harness(conn, dict(HAPPY))

    result = h.resolver.resolve("Night Tapes", "Drifting Signal")

    assert result.method == MatchMethod.ISRC
    assert result.reason is None
    assert result.song is not None
    song = result.song
    assert (song.mbid, song.isrc, song.apple_id) == (MBID, "GBAYE1900123", "1460000001")
    assert song.artist_mbid == ARTIST_MBID
    assert (song.title, song.artist, song.duration_ms, song.genres) == (
        "Drifting Signal",
        "Night Tapes",
        214500,
        ["Electronic"],
    )
    stored = conn.execute("select id, mbid, apple_id from songs where mbid = %s", (MBID,))
    assert stored.fetchall() == [(song.id, MBID, "1460000001")]

    (lb,) = h.web.hits(LB)
    assert lb.url.params["artist_name"] == "Night Tapes"
    assert lb.url.params["recording_name"] == "Drifting Signal"
    (mb,) = h.web.hits(MB)
    assert mb.url.params["inc"] == "isrcs+artist-credits"
    (isrc,) = h.web.hits(APPLE_ISRC)
    # Both ISRCs from MusicBrainz go to Apple in one request, uppercased.
    assert isrc.url.params["filter[isrc]"] == "GBAYE1900123,USXYZ1900456"
    assert h.web.hits(APPLE_SEARCH) == []


def test_happy_path_is_cached(conn: psycopg.Connection) -> None:
    h = make_harness(conn, dict(HAPPY))
    first = h.resolver.resolve("Night Tapes", "Drifting Signal")
    calls = len(h.web.requests)

    again = h.resolver.resolve("night tapes", "DRIFTING SIGNAL ")

    assert len(h.web.requests) == calls  # every lookup came from `lookup_cache`
    assert again.song is not None and first.song is not None
    assert again.song.id == first.song.id
    sources = conn.execute("select source, found from lookup_cache order by source, key")
    assert sources.fetchall() == [
        ("apple_isrc", True),
        ("apple_isrc", False),
        ("listenbrainz_lookup", True),
        ("musicbrainz_recording", True),
    ]


# --- Done when: no ISRC ---------------------------------------------------------


def test_no_isrc_falls_back_to_apple_search_using_musicbrainz_length(
    conn: psycopg.Connection,
) -> None:
    h = make_harness(
        conn,
        {
            LB: fixture("listenbrainz_lookup_hit"),
            MB: fixture("musicbrainz_recording_no_isrcs"),
            APPLE_SEARCH: fixture("apple_search_versions"),
        },
    )

    result = h.resolver.resolve("Night Tapes", "Drifting Signal")

    # MusicBrainz says 214 s, so the 431 s extended mix (Apple's top hit) is skipped.
    assert result.method == MatchMethod.APPLE_SEARCH
    assert result.song is not None
    assert (result.song.mbid, result.song.apple_id) == (MBID, "1460000001")
    assert result.song.isrc == "GBAYE1900123"  # taken from Apple
    assert h.web.hits(APPLE_ISRC) == []
    (search,) = h.web.hits(APPLE_SEARCH)
    assert search.url.params["term"] == "Night Tapes Drifting Signal"


def test_mbid_without_any_apple_match_is_an_mbid_only_song(conn: psycopg.Connection) -> None:
    h = make_harness(
        conn,
        {
            LB: fixture("listenbrainz_lookup_hit"),
            MB: fixture("musicbrainz_recording"),
            APPLE_ISRC: fixture("apple_songs_by_isrc_empty"),
            APPLE_SEARCH: fixture("apple_search_empty"),
        },
    )

    result = h.resolver.resolve("Night Tapes", "Drifting Signal")

    assert result.method == MatchMethod.MBID_ONLY
    assert result.reason == MissReason.NOT_FOUND
    assert result.song is not None
    assert (result.song.mbid, result.song.apple_id) == (MBID, None)
    assert result.song.isrc == "GBAYE1900123"  # first MusicBrainz ISRC
    assert result.song.duration_ms == 214000
    assert unmatched_rows(conn) == []


# --- Done when: ambiguous Apple match ---------------------------------------------


def test_ambiguous_apple_match_without_duration_is_unmatched(conn: psycopg.Connection) -> None:
    h = make_harness(
        conn,
        {LB: fixture("listenbrainz_lookup_miss"), APPLE_SEARCH: fixture("apple_search_versions")},
    )

    result = h.resolver.resolve("Night Tapes", "Drifting Signal")

    assert not result.matched
    assert result.reason == MissReason.AMBIGUOUS
    ((artist, title, reason, attempts, detail),) = unmatched_rows(conn)
    assert (artist, title, reason, attempts) == (
        "Night Tapes",
        "Drifting Signal",
        "ambiguous_apple_match",
        1,
    )
    assert [c["apple_id"] for c in detail["candidates"]][:2] == ["1460000002", "1460000001"]
    assert h.web.hits(MB) == []


def test_ambiguous_apple_match_is_settled_by_duration(conn: psycopg.Connection) -> None:
    h = make_harness(
        conn,
        {LB: fixture("listenbrainz_lookup_miss"), APPLE_SEARCH: fixture("apple_search_versions")},
    )
    h.resolver.resolve("Night Tapes", "Drifting Signal")  # ambiguous, logged

    result = h.resolver.resolve("Night Tapes", "Drifting Signal", duration_ms=429_000)

    assert result.method == MatchMethod.APPLE_SEARCH
    assert result.song is not None
    assert (result.song.mbid, result.song.apple_id) == (None, "1460000002")  # Apple-ID-only
    assert unmatched_rows(conn) == []  # a later success clears the log


def test_duration_outside_tolerance_is_a_mismatch(conn: psycopg.Connection) -> None:
    h = make_harness(
        conn,
        {LB: fixture("listenbrainz_lookup_miss"), APPLE_SEARCH: fixture("apple_search_versions")},
    )

    result = h.resolver.resolve("Night Tapes", "Drifting Signal", duration_ms=218_000)

    assert result.reason == MissReason.DURATION_MISMATCH  # 214.5 s is 3.5 s away
    assert not result.matched


# --- Done when: total miss ----------------------------------------------------------


def test_total_miss_is_logged_with_reason_and_cached(conn: psycopg.Connection) -> None:
    h = make_harness(
        conn,
        {LB: fixture("listenbrainz_lookup_miss"), APPLE_SEARCH: fixture("apple_search_empty")},
    )

    result = h.resolver.resolve("Nobody Knows", "Unreleased Demo", duration_ms=180_000)

    assert result == Resolution(
        artist="Nobody Knows",
        title="Unreleased Demo",
        duration_ms=180_000,
        reason=MissReason.NOT_FOUND,
    )
    assert conn.execute(
        "select count(*) from songs where title = 'Unreleased Demo'"
    ).fetchone() == (0,)
    calls = len(h.web.requests)
    h.resolver.resolve("Nobody Knows", "Unreleased Demo", duration_ms=180_000)
    assert len(h.web.requests) == calls  # the misses are cached too
    ((_, _, reason, attempts, detail),) = unmatched_rows(conn)
    assert (reason, attempts, detail) == ("not_found", 2, {"candidates": []})


def test_cached_misses_expire(conn: psycopg.Connection) -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    cache = MemoryLookupCache(clock=lambda: now)
    h = make_harness(
        conn,
        {
            LB: fixture("listenbrainz_lookup_hit"),
            APPLE_SEARCH: fixture("apple_search_empty"),
            MB: fixture("musicbrainz_recording"),
            APPLE_ISRC: fixture("apple_songs_by_isrc"),
        },
        cache=cache,
        clock=lambda: now + timedelta(days=31),
    )
    cache.put("apple_search", "ca:night tapes drifting signal", False, [])
    cache.put("listenbrainz_lookup", "night tapes\ndrifting signal", False, None)

    result = h.resolver.resolve("Night Tapes", "Drifting Signal")

    assert result.method == MatchMethod.ISRC  # the 31-day-old miss was looked up again
    assert len(h.web.hits(LB)) == 1


# --- merging into existing rows -----------------------------------------------------


def test_existing_apple_only_row_gains_its_mbid(conn: psycopg.Connection) -> None:
    (existing,) = upsert_apple_songs(
        conn,
        [AppleSong(apple_id="1460000001", title="Drifting Signal", artist="Night Tapes")],
    )
    h = make_harness(conn, dict(HAPPY))

    result = h.resolver.resolve("Night Tapes", "Drifting Signal")

    assert result.song is not None
    assert result.song.id == existing.id
    assert (result.song.mbid, result.song.isrc, result.song.artist_mbid) == (
        MBID,
        "GBAYE1900123",
        ARTIST_MBID,
    )
    assert conn.execute("select count(*) from songs where apple_id = '1460000001'").fetchone() == (
        1,
    )


def test_mbid_and_apple_id_on_different_rows_keeps_both(conn: psycopg.Connection) -> None:
    row = conn.execute(
        "insert into songs (mbid, title, artist) values (%s, 'Drifting Signal', 'Night Tapes')"
        " returning id",
        (MBID,),
    ).fetchone()
    assert row is not None
    (apple_row,) = upsert_apple_songs(
        conn, [AppleSong(apple_id="1460000001", title="Drifting Signal", artist="Night Tapes")]
    )
    h = make_harness(conn, dict(HAPPY))

    result = h.resolver.resolve("Night Tapes", "Drifting Signal")

    assert result.song is not None
    assert result.song.id == row[0]  # the canonical MBID row
    assert result.song.apple_id is None  # still on the other row (unique)
    assert conn.execute("select mbid from songs where id = %s", (apple_row.id,)).fetchone() == (
        None,
    )


def test_apple_row_linked_to_another_mbid_is_reused(conn: psycopg.Connection) -> None:
    other_mbid = UUID("00000000-0000-4000-8000-000000000001")
    row = conn.execute(
        "insert into songs (mbid, apple_id, title, artist)"
        " values (%s, '1460000001', 'Drifting Signal', 'Night Tapes') returning id",
        (other_mbid,),
    ).fetchone()
    assert row is not None
    h = make_harness(conn, dict(HAPPY))

    result = h.resolver.resolve("Night Tapes", "Drifting Signal")

    assert result.song is not None
    assert (result.song.id, result.song.mbid) == (row[0], other_mbid)
    assert result.mbid == MBID
    assert conn.execute("select count(*) from songs where mbid = %s", (MBID,)).fetchone() == (0,)


# --- from a recording MBID (item2vec coverage) ----------------------------------------

ISRC = "GBAYE1900123"
MB_ISRC = f"musicbrainz.org/ws/2/isrc/{ISRC}"
OTHER_MBID = UUID("0f4f9e7c-3c1e-4b7e-9d0e-2f1a6c2b8d11")


def apple_row(conn: psycopg.Connection, isrc: str | None = ISRC) -> Song:
    (row,) = upsert_apple_songs(
        conn,
        [
            AppleSong(
                apple_id="1460000001", title="Drifting Signal", artist="Night Tapes", isrc=isrc
            )
        ],
    )
    return row


def test_resolve_mbid_goes_mbid_isrc_apple_without_listenbrainz(
    conn: psycopg.Connection,
) -> None:
    h = make_harness(
        conn, {MB: fixture("musicbrainz_recording"), APPLE_ISRC: fixture("apple_songs_by_isrc")}
    )

    result = h.resolver.resolve_mbid(MBID)

    assert result.method == MatchMethod.ISRC
    assert result.playable
    assert result.song is not None
    song = result.song
    assert (song.mbid, song.apple_id, song.isrc, song.artist_mbid) == (
        MBID,
        "1460000001",
        ISRC,
        ARTIST_MBID,
    )
    assert (song.title, song.artist) == ("Drifting Signal", "Night Tapes")
    assert h.web.hits(LB) == []


def test_resolve_mbid_falls_back_to_apple_search_on_the_musicbrainz_credit(
    conn: psycopg.Connection,
) -> None:
    h = make_harness(
        conn,
        {
            MB: fixture("musicbrainz_recording_no_isrcs"),
            APPLE_SEARCH: fixture("apple_search_versions"),
        },
    )

    result = h.resolver.resolve_mbid(MBID)

    assert result.method == MatchMethod.APPLE_SEARCH
    assert result.song is not None and result.song.apple_id == "1460000001"
    (search,) = h.web.hits(APPLE_SEARCH)
    assert search.url.params["term"] == "Night Tapes Drifting Signal"


def test_resolve_mbid_not_on_apple_is_an_mbid_only_song(conn: psycopg.Connection) -> None:
    h = make_harness(
        conn,
        {
            MB: fixture("musicbrainz_recording"),
            APPLE_ISRC: fixture("apple_songs_by_isrc_empty"),
            APPLE_SEARCH: fixture("apple_search_empty"),
        },
    )

    result = h.resolver.resolve_mbid(MBID)

    assert result.method == MatchMethod.MBID_ONLY
    assert not result.playable
    assert result.song is not None
    assert (result.song.mbid, result.song.apple_id) == (MBID, None)


def test_resolve_mbid_unknown_to_musicbrainz_is_cached_not_stored(
    conn: psycopg.Connection,
) -> None:
    cache = MemoryLookupCache()
    h = make_harness(conn, {}, cache=cache)  # every route 404s

    result = h.resolver.resolve_mbid(MBID)
    h.resolver.resolve_mbid(MBID)

    assert (result.song, result.reason) == (None, MissReason.NOT_FOUND)
    assert len(h.web.hits(MB)) == 1
    assert cache.entries[("musicbrainz_recording", str(MBID))].found is False
    assert unmatched_rows(conn) == []


def test_resolve_mbid_refetches_recordings_cached_without_an_artist(
    conn: psycopg.Connection,
) -> None:
    cache = MemoryLookupCache()
    cache.put(
        "musicbrainz_recording",
        str(MBID),
        True,
        {"mbid": str(MBID), "title": "Drifting Signal", "length_ms": 214000, "isrcs": [ISRC]},
    )
    h = make_harness(
        conn,
        {MB: fixture("musicbrainz_recording"), APPLE_ISRC: fixture("apple_songs_by_isrc")},
        cache=cache,
    )

    result = h.resolver.resolve_mbid(MBID)

    assert result.song is not None and result.song.artist_mbid == ARTIST_MBID
    assert len(h.web.hits(MB)) == 1


def test_link_isrc_gives_an_apple_only_row_its_mbid(conn: psycopg.Connection) -> None:
    row = apple_row(conn)
    h = make_harness(conn, {MB_ISRC: fixture("musicbrainz_isrc")})

    linked = h.resolver.link_isrc(row)

    assert linked is not None
    assert (linked.id, linked.mbid, linked.apple_id) == (row.id, MBID, "1460000001")
    (request,) = h.web.hits(MB_ISRC)
    assert request.headers["User-Agent"] == USER_AGENT


def test_link_isrc_lets_the_caller_choose_among_duplicates(conn: psycopg.Connection) -> None:
    row = apple_row(conn)
    h = make_harness(conn, {MB_ISRC: fixture("musicbrainz_isrc")})

    linked = h.resolver.link_isrc(row, prefer=lambda mbids: mbids[-1])

    assert linked is not None and linked.mbid == OTHER_MBID


def test_link_isrc_skips_rows_without_isrc_and_unknown_isrcs(conn: psycopg.Connection) -> None:
    no_isrc, unknown = upsert_apple_songs(
        conn,
        [
            AppleSong(apple_id="1460000101", title="A", artist="X"),
            AppleSong(apple_id="1460000102", title="B", artist="X", isrc="USAAA0000001"),
        ],
    )
    cache = MemoryLookupCache()
    h = make_harness(conn, {}, cache=cache)

    assert h.resolver.link_isrc(no_isrc) is None
    assert h.resolver.link_isrc(unknown) is None
    assert h.resolver.link_isrc(unknown) is None
    assert len(h.web.requests) == 1  # the miss is cached
    assert cache.entries[("musicbrainz_isrc", "USAAA0000001")].found is False


def test_link_isrc_leaves_an_mbid_already_on_another_row(conn: psycopg.Connection) -> None:
    conn.execute(
        "insert into songs (mbid, title, artist) values (%s, 'Drifting Signal', 'Night Tapes')",
        (MBID,),
    )
    row = apple_row(conn)
    h = make_harness(conn, {MB_ISRC: fixture("musicbrainz_isrc")})

    assert h.resolver.link_isrc(row) is None
    assert conn.execute("select mbid from songs where id = %s", (row.id,)).fetchone() == (None,)


# --- HTTP behaviour -------------------------------------------------------------------


def test_requests_use_a_generic_user_agent(conn: psycopg.Connection) -> None:
    h = make_harness(conn, dict(HAPPY))
    h.resolver.resolve("Night Tapes", "Drifting Signal")

    for request in h.web.hits(LB) + h.web.hits(MB):
        assert request.headers["User-Agent"] == USER_AGENT
    assert "@" not in USER_AGENT
    assert USER_AGENT.startswith("music-radio-research/")
    assert "kwamz" not in USER_AGENT and "github" not in USER_AGENT


def test_musicbrainz_is_limited_to_one_request_per_second() -> None:
    fake_time = FakeTime()
    web = FakeWeb({MB: [fixture("musicbrainz_recording") for _ in range(3)]})
    mb = MusicBrainzClient(
        httpx.Client(base_url=MUSICBRAINZ_BASE, transport=httpx.MockTransport(web.handler)),
        limiter=RateLimiter(1.0, clock=fake_time.clock, sleep=fake_time.sleep),
        sleep=fake_time.sleep,
    )

    mb.recording(MBID)
    fake_time.now += 0.25  # some work between calls
    mb.recording(MBID)
    mb.recording(MBID)

    assert fake_time.sleeps == [0.75, 1.0]


def test_a_merged_recording_is_followed_to_the_surviving_one(conn: psycopg.Connection) -> None:
    old = UUID("ee539458-1b54-4cef-9a9a-95186094465a")
    fake_time = FakeTime()
    moved = httpx.Response(
        301, headers={"Location": f"/ws/2/recording/{MBID}?inc=isrcs%2Bartist-credits&fmt=json"}
    )
    web = FakeWeb(
        {f"musicbrainz.org/ws/2/recording/{old}": moved, MB: fixture("musicbrainz_recording")}
    )
    mb = MusicBrainzClient(
        httpx.Client(base_url=MUSICBRAINZ_BASE, transport=httpx.MockTransport(web.handler)),
        limiter=RateLimiter(1.0, clock=fake_time.clock, sleep=fake_time.sleep),
        sleep=fake_time.sleep,
    )

    recording = mb.recording(old)

    assert recording is not None and recording.mbid == MBID  # the surviving recording
    assert recording.isrcs == ["GBAYE1900123", "USXYZ1900456"]
    redirected = web.hits(MB)[0]
    assert redirected.url.params["inc"] == "isrcs+artist-credits"
    assert fake_time.sleeps == [1.0]  # the second hop waited its turn too


def test_a_redirect_off_musicbrainz_is_not_followed() -> None:
    web = FakeWeb({MB: httpx.Response(302, headers={"Location": "https://example.org/x"})})
    mb = MusicBrainzClient(
        httpx.Client(base_url=MUSICBRAINZ_BASE, transport=httpx.MockTransport(web.handler)),
        limiter=RateLimiter(1.0, clock=FakeTime().clock, sleep=FakeTime().sleep),
    )
    with pytest.raises(MetadataUnavailable, match="redirected off"):
        mb.recording(MBID)
    assert len(web.requests) == 1


def test_rate_limited_responses_are_retried() -> None:
    fake_time = FakeTime()
    web = FakeWeb(
        {
            MB: [
                httpx.Response(503, headers={"Retry-After": "2"}),
                fixture("musicbrainz_recording"),
            ],
            LB: [
                httpx.Response(429, headers={"X-RateLimit-Reset-In": "5"}),
                fixture("listenbrainz_lookup_hit"),
            ],
        }
    )
    transport = httpx.MockTransport(web.handler)
    mb = MusicBrainzClient(
        httpx.Client(base_url=MUSICBRAINZ_BASE, transport=transport),
        limiter=RateLimiter(1.0, clock=fake_time.clock, sleep=fake_time.sleep),
        sleep=fake_time.sleep,
    )
    lb = ListenBrainzClient(
        httpx.Client(base_url=LISTENBRAINZ_BASE, transport=transport), sleep=fake_time.sleep
    )

    recording = mb.recording(MBID)
    match = lb.lookup("Night Tapes", "Drifting Signal")

    assert recording is not None and recording.isrcs == ["GBAYE1900123", "USXYZ1900456"]
    assert match is not None and match.recording_mbid == MBID
    assert fake_time.sleeps == [2.0, 5.0]  # the retry after 2 s needed no extra spacing


def test_outages_raise_and_are_not_cached_or_logged(conn: psycopg.Connection) -> None:
    h = make_harness(conn, {LB: [httpx.Response(500) for _ in range(4)]})
    with pytest.raises(MetadataUnavailable):
        h.resolver.resolve("Night Tapes", "Drifting Signal")

    h = make_harness(
        conn, {LB: fixture("listenbrainz_lookup_miss"), APPLE_SEARCH: httpx.Response(500)}
    )
    with pytest.raises(AppleMusicUnavailable):
        h.resolver.resolve("Night Tapes", "Drifting Signal")

    assert unmatched_rows(conn) == []
    assert conn.execute("select source from lookup_cache").fetchall() == [("listenbrainz_lookup",)]


# --- matching rules ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Drifting Signal", "drifting signal"),
        ("Drifting Signal (feat. Somebody)", "drifting signal"),
        ("Drifting Signal feat. Somebody", "drifting signal"),
        ("Drifting Signal - Remastered 2011", "drifting signal"),
        ("Drifting Signal (2011 Remaster)", "drifting signal"),
        ("Café Ñandú!", "cafe nandu"),
        ("Simon & Garfunkel", "simon and garfunkel"),
        ("Drifting Signal (Live)", "drifting signal live"),
    ],
)
def test_normalize(raw: str, expected: str) -> None:
    assert normalize(raw) == expected


def apple_song(apple_id: str, title: str, artist: str, ms: int | None) -> AppleSong:
    return AppleSong(apple_id=apple_id, title=title, artist=artist, duration_ms=ms)


def test_search_match_accepts_collaboration_credits() -> None:
    candidates = [apple_song("1", "Drifting Signal", "Night Tapes & Friend", 200_000)]
    picked, reason = pick_search_match(candidates, ["Drifting Signal"], ["Night Tapes"], None)
    assert (picked, reason) == (candidates[0], None)

    picked, reason = pick_search_match(candidates, ["Drifting Signal"], ["Tapes Night"], None)
    assert (picked, reason) == (None, MissReason.NOT_FOUND)


def test_search_match_treats_same_length_versions_as_one_recording() -> None:
    # e.g. the album and single release, or the clean and explicit version.
    candidates = [
        apple_song("1", "Drifting Signal", "Night Tapes", 214_000),
        apple_song("2", "Drifting Signal", "Night Tapes", 215_500),
    ]
    picked, _ = pick_search_match(candidates, ["Drifting Signal"], ["Night Tapes"], None)
    assert picked == candidates[0]
    picked, _ = pick_search_match(candidates, ["Drifting Signal"], ["Night Tapes"], 215_000)
    assert picked == candidates[1]


# --- match-rate report --------------------------------------------------------------------


def song(apple_id: str | None, mbid: UUID | None = None) -> Song:
    return Song(
        id=uuid4(),
        mbid=mbid,
        apple_id=apple_id,
        title="t",
        artist="a",
    )


def test_match_report() -> None:
    results = [
        Resolution(artist="a", title="1", song=song("1", MBID), method=MatchMethod.ISRC),
        Resolution(artist="a", title="2", song=song("2"), method=MatchMethod.APPLE_SEARCH),
        Resolution(
            artist="a",
            title="3",
            song=song(None, ARTIST_MBID),
            method=MatchMethod.MBID_ONLY,
            reason=MissReason.NOT_FOUND,
        ),
        Resolution(artist="a", title="4", reason=MissReason.AMBIGUOUS),
    ]

    report = match_report(results, weights=[10, 5, 3, 2])

    assert (report.total, report.matched, report.on_apple, report.unmatched) == (20, 18, 15, 2)
    assert report.match_rate == 0.9
    assert report.playable_rate == 0.75
    assert report.by_method == {
        MatchMethod.ISRC: 10,
        MatchMethod.APPLE_SEARCH: 5,
        MatchMethod.MBID_ONLY: 3,
    }
    assert report.unmatched_by_reason == {MissReason.AMBIGUOUS: 2}
    assert report.summary() == "20 plays, 90% matched, 75% playable"
    assert match_report(results).total == 4
    assert match_report([]).summary() == "0 plays, 0% matched, 0% playable"
    with pytest.raises(ValueError):
        match_report(results, weights=[1])


def test_match_report_formats_large_numbers() -> None:
    results = [Resolution(artist="a", title="1", song=song("1"), method=MatchMethod.ISRC)]
    assert (
        match_report(results, weights=[18_432]).summary()
        == "18,432 plays, 100% matched, 100% playable"
    )
