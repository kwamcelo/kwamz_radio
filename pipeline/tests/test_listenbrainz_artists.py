import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import psycopg
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kwamz_pipeline.listenbrainz.artists import (
    LB_SIMILAR_URL,
    DumpArtists,
    ListenBrainzSimilar,
    MusicBrainz,
    ingest_artists,
)
from kwamz_pipeline.net import RateLimiter, make_client

Handler = Callable[[httpx.Request], httpx.Response]


def no_wait() -> RateLimiter:
    return RateLimiter(0.0, sleep=lambda _: None)


def client(handler: Handler) -> httpx.Client:
    return make_client(transport=httpx.MockTransport(handler))


def mb_artist(name: str, tags: list[tuple[str, int]]) -> dict[str, Any]:
    return {"id": "x", "name": name, "tags": [{"name": t, "count": c} for t, c in tags]}


def lb_similar(reference: str, items: list[tuple[str, str, int]]) -> list[dict[str, Any]]:
    return [
        {
            "artist_mbid": mbid,
            "name": name,
            "comment": "",
            "type": "Group",
            "gender": None,
            "score": score,
            "reference_mbid": reference,
        }
        for mbid, name, score in items
    ]


def new_mbid() -> str:
    return str(uuid.uuid4())


# --- API clients -----------------------------------------------------------


def test_musicbrainz_artist_tags_are_ordered_by_votes() -> None:
    mbid = new_mbid()

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == f"/ws/2/artist/{mbid}"
        assert request.url.params["inc"] == "tags" and request.url.params["fmt"] == "json"
        tags = [("rock", 3), ("shoegaze", 9), ("dream pop", 9), ("zero", 0)]
        return httpx.Response(200, json=mb_artist("Slowdive", tags))

    info = MusicBrainz(client(handler), no_wait()).artist(mbid)
    assert info is not None
    assert (info.name, info.tags) == ("Slowdive", ["dream pop", "shoegaze", "rock"])


def test_dump_artists_tags_by_votes_and_names_for_untagged_artists(tmp_path: Path) -> None:
    tags = tmp_path / "artist_tags.parquet"
    pq.write_table(pa.table({
        "artist_mbid": ["a1", "a1", "a1"], "artist": ["Odeal"] * 3,
        "name_unique": [True] * 3, "tag": ["uk", "afroswing", "r&b"],
        "votes": [1, 3, 1], "genre": [False, True, True],
    }), tags)  # fmt: skip
    items = tmp_path / "items.parquet"
    pq.write_table(pa.table({
        "artist_mbid": ["a2", "a2", "a1", None], "artist": ["WSTRN & Odeal", "WSTRN", "x", "y"],
    }), items)  # fmt: skip

    dump = DumpArtists.load(tags, items)

    odeal = dump.artist("a1")
    assert odeal is not None and odeal.name == "Odeal"
    assert odeal.tags == ["afroswing", "r&b", "uk"]  # most votes first, then by name
    wstrn = dump.artist("a2")
    assert wstrn is not None and (wstrn.name, wstrn.tags) == ("WSTRN", [])
    assert dump.artist("nope") is None
    assert DumpArtists.load(tags).artist("a2") is None  # no names file


def test_musicbrainz_unknown_artist_is_none() -> None:
    mb = MusicBrainz(client(lambda _: httpx.Response(404)), no_wait())
    assert mb.artist(new_mbid()) is None


def test_busy_responses_are_retried_with_backoff() -> None:
    responses = [
        httpx.Response(503),
        httpx.Response(429),
        httpx.Response(200, json=mb_artist("A", [])),
    ]
    sleeps: list[float] = []
    mb = MusicBrainz(client(lambda _: responses.pop(0)), no_wait(), sleep=sleeps.append)
    assert mb.artist(new_mbid()) is not None
    assert sleeps == [1.0, 2.0]


def test_retries_give_up_eventually() -> None:
    mb = MusicBrainz(
        client(lambda _: httpx.Response(503)), no_wait(), retries=2, sleep=lambda _: None
    )
    with pytest.raises(httpx.HTTPStatusError):
        mb.artist(new_mbid())


def test_similar_artists_listed_twice_are_kept_once_with_the_best_score() -> None:
    a, b = new_mbid(), new_mbid()
    doc = lb_similar("x", [(a, "A", 5), (b, "B", 7), (a, "A", 9)])
    lb = ListenBrainzSimilar(client(lambda _: httpx.Response(200, json=doc)), no_wait())
    assert [(s.mbid, s.score) for s in lb.similar(new_mbid())] == [(a, 9.0), (b, 7.0)]


def test_dropped_connections_are_retried_with_backoff() -> None:
    attempts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) == 1:
            raise httpx.RemoteProtocolError("Server disconnected", request=request)
        if len(attempts) == 2:
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(200, json=lb_similar("x", [(new_mbid(), "B", 3)]))

    sleeps: list[float] = []
    lb = ListenBrainzSimilar(client(handler), no_wait(), sleep=sleeps.append)
    assert len(lb.similar(new_mbid())) == 1
    assert sleeps == [1.0, 2.0]


def test_dropped_connections_give_up_eventually() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.RemoteProtocolError("Server disconnected", request=request)

    lb = ListenBrainzSimilar(client(handler), no_wait(), retries=2, sleep=lambda _: None)
    with pytest.raises(httpx.RemoteProtocolError):
        lb.similar(new_mbid())


def test_similar_artists_exclude_the_artist_itself() -> None:
    ref, a, b = new_mbid(), new_mbid(), new_mbid()

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url).startswith(LB_SIMILAR_URL)
        assert request.url.params["artist_mbids"] == ref
        return httpx.Response(
            200, json=lb_similar(ref, [(b, "B", 5), (ref, "Self", 99), (a, "A", 10)])
        )

    similar = ListenBrainzSimilar(client(handler), no_wait()).similar(ref)
    assert [(s.mbid, s.name, s.score) for s in similar] == [(a, "A", 10.0), (b, "B", 5.0)]


# --- ingest_artists (DB) ---------------------------------------------------


class FakeApis:
    """Fake MusicBrainz + ListenBrainz behind one MockTransport, counting calls."""

    def __init__(
        self, artists: dict[str, dict[str, Any]], similar: dict[str, list[dict[str, Any]]]
    ) -> None:
        self.calls: list[str] = []
        self._artists, self._similar = artists, similar
        http = client(self.handle)
        self.mb = MusicBrainz(http, no_wait())
        self.lb = ListenBrainzSimilar(http, no_wait())

    def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "musicbrainz.org":
            mbid = request.url.path.rsplit("/", 1)[-1]
            self.calls.append(f"mb:{mbid}")
            doc = self._artists.get(mbid)
            return httpx.Response(200, json=doc) if doc else httpx.Response(404)
        mbid = request.url.params["artist_mbids"]
        self.calls.append(f"lb:{mbid}")
        return httpx.Response(200, json=self._similar.get(mbid, []))


def similar_rows(conn: psycopg.Connection, mbid: str) -> list[tuple[str, float, int]]:
    return [
        (str(other), score, rank)
        for other, score, rank in conn.execute(
            "select similar_artist_mbid, score, rank from similar_artists"
            " where artist_mbid = %s and source = 'listenbrainz' order by rank",
            (mbid,),
        ).fetchall()
    ]


def test_ingest_artists_stores_tags_and_similar_artists(conn: psycopg.Connection) -> None:
    a, b, c, missing = new_mbid(), new_mbid(), new_mbid(), new_mbid()
    apis = FakeApis(
        artists={a: mb_artist("A", [("shoegaze", 5)]), b: mb_artist("B", [("noise pop", 2)])},
        similar={a: lb_similar(a, [(c, "C", 30), (b, "B", 20)])},
    )
    stats = ingest_artists(conn, [a, b, missing], apis.mb, apis.lb)

    assert (stats.tagged, stats.with_similar, stats.similar_links, stats.not_found) == (2, 1, 2, 1)
    rows = conn.execute(
        "select mbid::text, name, mb_tags, mb_fetched_at is not null from artists"
        " where mbid = any(%s::uuid[]) order by name",
        ([a, b, c, missing],),
    ).fetchall()
    # C came in only as a similar artist: a name, no tags yet.
    assert rows == [
        (a, "A", ["shoegaze"], True),
        (b, "B", ["noise pop"], True),
        (c, "C", [], False),
    ]
    assert similar_rows(conn, a) == [(c, 30.0, 0), (b, 20.0, 1)]
    assert similar_rows(conn, b) == []


def test_ingest_artists_resumes_and_refreshes(conn: psycopg.Connection) -> None:
    a, b = new_mbid(), new_mbid()
    apis = FakeApis(
        artists={a: mb_artist("A", [("ambient", 1)])},
        similar={a: lb_similar(a, [(b, "B", 7)])},
    )
    ingest_artists(conn, [a], apis.mb, apis.lb)
    assert apis.calls == [f"mb:{a}", f"lb:{a}"]

    apis.calls.clear()
    stats = ingest_artists(conn, [a, a], apis.mb, apis.lb)
    assert apis.calls == [] and stats.skipped == 1

    apis = FakeApis(
        artists={a: mb_artist("A2", [("drone", 4)])},
        similar={a: []},
    )
    ingest_artists(conn, [a], apis.mb, apis.lb, refresh=True)
    assert conn.execute("select name, mb_tags from artists where mbid = %s", (a,)).fetchone() == (
        "A2",
        ["drone"],
    )
    assert similar_rows(conn, a) == []
