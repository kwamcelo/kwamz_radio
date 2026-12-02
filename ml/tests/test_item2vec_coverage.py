"""Coverage step: ranking, resolving MBIDs into `songs`, resuming, ISRC links, reports.

MusicBrainz and Apple are faked with httpx.MockTransport (response shapes as in
core/tests/fixtures/resolver); nothing touches the network.
"""

import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID

import httpx
import numpy as np
import psycopg
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from gensim.models import KeyedVectors

from kwamz_core.apple import API_BASE, AppleMusicClient, DeveloperTokenProvider
from kwamz_core.embeddings import EMBEDDING_DIM
from kwamz_core.musicbrainz import (
    MUSICBRAINZ_BASE,
    MetadataUnavailable,
    MusicBrainzClient,
    RateLimiter,
)
from kwamz_core.resolver import MbidResolution, SongResolver
from kwamz_core.songs import AppleSong, upsert_apple_songs
from kwamz_ml.item2vec import __main__ as cli
from kwamz_ml.item2vec.coverage import (
    counts_from_model,
    counts_from_parquet,
    coverage,
    link_apple_only,
    pending,
    resolve_pending,
    top,
)
from kwamz_ml.item2vec.publish import publish
from kwamz_ml.item2vec.train import TrainedModel

APPLE_KEY_PEM = (
    ec.generate_private_key(ec.SECP256R1())
    .private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    .decode()
)


@dataclass
class Recording:
    title: str
    artist: str
    isrcs: list[str] = field(default_factory=list)
    on_apple: bool = False
    merged_into: UUID | None = None


@dataclass
class FakeWeb:
    """MusicBrainz recordings / ISRCs and Apple's ISRC filter, from in-memory data."""

    recordings: dict[UUID, Recording] = field(default_factory=dict)
    isrcs: dict[str, list[UUID]] = field(default_factory=dict)
    down: set[UUID] = field(default_factory=set)
    requests: list[httpx.Request] = field(default_factory=list)

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path.startswith("/ws/2/recording/"):
            mbid = UUID(path.rsplit("/", 1)[1])
            if mbid in self.down:
                return httpx.Response(500, json={"error": "down"})
            rec = self.recordings.get(mbid)
            if rec is None:
                return httpx.Response(404, json={"error": "Not Found"})
            return httpx.Response(200, json=self._recording(mbid, rec))
        if path.startswith("/ws/2/isrc/"):
            isrc = path.rsplit("/", 1)[1]
            if isrc not in self.isrcs:
                return httpx.Response(404, json={"error": "Not Found"})
            return httpx.Response(
                200, json={"isrc": isrc, "recordings": [{"id": str(m)} for m in self.isrcs[isrc]]}
            )
        if path.endswith("/songs"):
            wanted = request.url.params["filter[isrc]"].split(",")
            return httpx.Response(200, json={"data": self._apple(wanted)})
        if path.endswith("/search"):
            return httpx.Response(200, json={"results": {}})
        return httpx.Response(404, json={})

    @staticmethod
    def _recording(mbid: UUID, rec: Recording) -> dict[str, Any]:
        return {
            "id": str(rec.merged_into or mbid),
            "title": rec.title,
            "length": 200_000,
            "isrcs": rec.isrcs,
            "artist-credit": [
                {"name": rec.artist, "joinphrase": "", "artist": {"id": str(uuid.uuid4())}}
            ],
        }

    def _apple(self, isrcs: list[str]) -> list[dict[str, Any]]:
        found = []
        for rec in self.recordings.values():
            for isrc in rec.isrcs:
                if rec.on_apple and isrc in isrcs:
                    found.append(
                        {
                            "id": f"a{isrc}",
                            "type": "songs",
                            "attributes": {
                                "name": rec.title,
                                "artistName": rec.artist,
                                "isrc": isrc,
                                "durationInMillis": 200_000,
                                "genreNames": ["Music"],
                            },
                        }
                    )
        return found

    def hits(self, prefix: str) -> int:
        return sum(r.url.path.startswith(prefix) for r in self.requests)


def make_resolver(conn: psycopg.Connection, web: FakeWeb) -> SongResolver:
    transport = httpx.MockTransport(web.handler)
    sleeps: list[float] = []
    apple = AppleMusicClient(
        DeveloperTokenProvider("TEAMID", "KEYID", APPLE_KEY_PEM),
        storefront="ca",
        http=httpx.Client(base_url=API_BASE, transport=transport),
    )
    mb = MusicBrainzClient(
        httpx.Client(base_url=MUSICBRAINZ_BASE, transport=transport),
        limiter=RateLimiter(1.0, clock=lambda: 0.0, sleep=sleeps.append),
        sleep=sleeps.append,
    )
    return SongResolver(conn, apple, musicbrainz=mb)


def isrc() -> str:
    return f"QZ{uuid.uuid4().hex[:10].upper()}"


@pytest.fixture
def db(db_url: str) -> Iterator[psycopg.Connection]:
    """Runs commit, so the lookups cached and models activated here are undone afterwards
    (other tests expect an empty cache and no active model)."""
    with psycopg.connect(db_url, autocommit=True) as conn:
        row = conn.execute("select clock_timestamp()").fetchone()
        assert row is not None
        yield conn
        conn.execute("delete from lookup_cache where fetched_at >= %s", (row[0],))
        conn.execute("update model_versions set is_active = false where kind = 'item2vec'")


@dataclass
class World:
    web: FakeWeb
    ranked: list[tuple[str, int]]
    on_apple: list[UUID]
    not_on_apple: UUID
    unknown: UUID
    old: UUID
    canonical: UUID


@pytest.fixture
def world() -> World:
    """Six recordings, most listened first: two on Apple, one only on MusicBrainz, one
    MusicBrainz doesn't know, one merged into another MBID, one more on Apple."""
    web = FakeWeb()
    on_apple = [uuid.uuid4() for _ in range(3)]
    for i, m in enumerate(on_apple):
        web.recordings[m] = Recording(f"Hit {i}", "Band", [isrc()], on_apple=True)
    not_on_apple, unknown, old, canonical = (uuid.uuid4() for _ in range(4))
    web.recordings[not_on_apple] = Recording("Demo", "Band", [isrc()])
    web.recordings[old] = Recording("Old", "Band", [isrc()], on_apple=True, merged_into=canonical)
    ranked = [
        (str(on_apple[0]), 600),
        (str(on_apple[1]), 500),
        (str(not_on_apple), 400),
        (str(unknown), 300),
        (str(old), 200),
        (str(on_apple[2]), 100),
    ]
    return World(web, ranked, on_apple, not_on_apple, unknown, old, canonical)


# --- ranking -----------------------------------------------------------------------


def test_top_from_recording_counts(tmp_path: Path) -> None:
    keys = [str(uuid.uuid4()) for _ in range(5)]
    path = tmp_path / "recording_counts.parquet"
    pq.write_table(
        pa.table(
            {"recording_mbid": [*keys, "not-a-uuid"], "listens": [5, 50, 1, 20, 50, 999]},
        ),
        path,
    )
    ranked = top(counts_from_parquet(path), 3)
    assert [listens for _, listens in ranked] == [50, 50, 20]
    assert {k for k, _ in ranked} == {keys[1], keys[4], keys[3]}


def test_top_from_model_vocabulary() -> None:
    keys = [str(uuid.uuid4()) for _ in range(3)]
    vectors = KeyedVectors(EMBEDDING_DIM)
    vectors.add_vectors(keys, np.ones((3, EMBEDDING_DIM), dtype=np.float32))
    for key, count in zip(keys, [3, 30, 10], strict=True):
        vectors.set_vecattr(key, "count", count)
    assert top(counts_from_model(vectors), 2) == [(keys[1], 30), (keys[2], 10)]


# --- resolving ---------------------------------------------------------------------


def test_resolves_the_top_recordings_and_reports_coverage(
    db: psycopg.Connection, world: World
) -> None:
    resolver = make_resolver(db, world.web)
    lines: list[str] = []

    stats = resolve_pending(db, resolver, pending(db, world.ranked), 2, lines.append)

    assert (stats.done, stats.playable, stats.mbid_only, stats.not_found) == (6, 4, 1, 1)
    assert lines[-1].startswith("6/6 resolved")
    playable = db.execute(
        "select count(*) from songs where mbid = any(%s) and apple_id is not null",
        ([*world.on_apple, world.canonical],),
    ).fetchone()
    assert playable == (4,)

    report = coverage(db, world.ranked, "test")
    # The merged MBID counts through the canonical row it was stored under.
    assert (report.songs, report.in_songs, report.playable) == (6, 5, 4)
    assert (report.listens, report.listens_playable) == (2100, 1400)
    assert "66.7%" in report.summary()


def test_rerunning_skips_finished_work(db: psycopg.Connection, world: World) -> None:
    resolver = make_resolver(db, world.web)
    resolve_pending(db, resolver, pending(db, world.ranked))
    calls = len(world.web.requests)

    # In `songs`, or a cached MusicBrainz answer (the unknown MBID): nothing to do.
    assert pending(db, world.ranked) == []
    resolve_pending(db, resolver, pending(db, world.ranked))
    assert len(world.web.requests) == calls


def test_an_outage_keeps_finished_items_and_resumes(db: psycopg.Connection, world: World) -> None:
    world.web.down = {world.unknown}  # the 4th recording
    resolver = make_resolver(db, world.web)

    with pytest.raises(MetadataUnavailable):
        resolve_pending(db, resolver, pending(db, world.ranked), batch_size=5)

    # The first three were committed although their batch didn't finish.
    left = pending(db, world.ranked)
    assert [str(m) for m in left] == [k for k, _ in world.ranked[3:]]

    world.web.down = set()
    stats = resolve_pending(db, resolver, left)
    assert stats.done == 3
    assert pending(db, world.ranked) == []


def test_interrupting_loses_at_most_the_current_batch(
    db: psycopg.Connection, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolver = make_resolver(db, world.web)
    real = resolver.resolve_mbid
    seen: list[UUID] = []

    def stop_at_fourth(mbid: UUID) -> MbidResolution:
        seen.append(mbid)
        if len(seen) == 4:
            raise KeyboardInterrupt
        return real(mbid)

    monkeypatch.setattr(resolver, "resolve_mbid", stop_at_fourth)
    with pytest.raises(KeyboardInterrupt):
        resolve_pending(db, resolver, pending(db, world.ranked), batch_size=2)

    # Batch 1 (two items) was committed; batch 2 was rolled back.
    assert [str(m) for m in pending(db, world.ranked)] == [k for k, _ in world.ranked[2:]]


# --- the reverse direction: Apple-only rows gain an MBID ---------------------------


def test_apple_only_rows_gain_the_mbid_item2vec_knows_best(
    db: psycopg.Connection, world: World
) -> None:
    code = isrc()
    duplicate, best = uuid.uuid4(), uuid.uuid4()
    world.web.isrcs[code] = [duplicate, best]  # MusicBrainz lists the duplicate first
    (row,) = upsert_apple_songs(
        db, [AppleSong(apple_id=f"a{code}", title="Picked In App", artist="Band", isrc=code)]
    )
    resolver = make_resolver(db, world.web)
    listens = {str(duplicate): 3, str(best): 300}

    stats = link_apple_only(db, resolver, listens)

    assert (stats.checked, stats.linked) >= (1, 1)
    linked = db.execute("select mbid from songs where id = %s", (row.id,)).fetchone()
    assert linked == (best,)
    before = world.web.hits("/ws/2/isrc/")
    link_apple_only(db, resolver, listens)  # already linked: not asked again
    assert world.web.hits("/ws/2/isrc/") == before


def test_publish_reaches_linked_and_merged_songs(db: psycopg.Connection, world: World) -> None:
    resolver = make_resolver(db, world.web)
    resolve_pending(db, resolver, pending(db, world.ranked))
    keys = [k for k, _ in world.ranked]
    vectors = KeyedVectors(EMBEDDING_DIM)
    vectors.add_vectors(keys, np.random.default_rng(0).normal(size=(len(keys), EMBEDDING_DIM)))
    for key, listens in world.ranked:
        vectors.set_vecattr(key, "count", listens)

    stats = publish(db, TrainedModel(f"item2vec-cov-{uuid.uuid4().hex[:6]}", vectors, {}))

    assert stats.written == 5  # all but the unknown MBID
    row = db.execute(
        "select embedding is not null, listen_count from songs where mbid = %s",
        (world.canonical,),
    ).fetchone()
    assert row == (True, 200)


# --- CLI ---------------------------------------------------------------------------


def test_cli_resolve_and_coverage(
    db: psycopg.Connection,
    db_url: str,
    world: World,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    counts = tmp_path / "recording_counts.parquet"
    keys, listens = zip(*world.ranked, strict=True)
    pq.write_table(pa.table({"recording_mbid": list(keys), "listens": list(listens)}), counts)
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setattr(cli, "make_resolver", lambda conn: make_resolver(conn, world.web))

    cli.main(["resolve", "--counts", str(counts), "--top", "4", "--batch", "2"])
    out = capsys.readouterr()
    assert "4 of the top 4 recordings still to resolve" in out.err
    assert "recording_counts.parquet: 6 recordings" in out.out

    cli.main(["coverage", "--counts", str(counts)])
    assert "playable song row: 2 recordings (33.3%)" in capsys.readouterr().out
