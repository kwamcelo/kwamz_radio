from collections import defaultdict
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kwamz_pipeline.listenbrainz import compact, spark
from kwamz_pipeline.listenbrainz.listens import Window
from kwamz_pipeline.net import make_client
from kwamz_pipeline.testing.listenbrainz_dump import USER_KEY
from kwamz_pipeline.testing.spark_dump import (
    ARTIST_X,
    ARTIST_Y,
    WINDOW_END,
    WINDOW_START,
    fixture_pieces,
    rec,
    spark_tar,
)

URL = "https://example.org/listenbrainz-spark-dump-2789-20261115-000003-full.tar"


class Uploads:
    def __init__(self) -> None:
        self.keys: list[str] = []

    def upload(self, path: Path, key: str) -> None:
        assert path.exists()
        self.keys.append(key)


@pytest.fixture
def out(tmp_path: Path) -> Path:
    """Every fixture piece processed into full sessions, as the real run does."""
    archive = spark_tar(fixture_pieces())

    def handler(request: httpx.Request) -> httpx.Response:
        start, end = request.headers["Range"].removeprefix("bytes=").split("-")
        if int(start) >= len(archive):
            return httpx.Response(416)
        return httpx.Response(206, content=archive[int(start) : int(end) + 1])

    client = make_client(transport=httpx.MockTransport(handler))
    window = Window(WINDOW_START, WINDOW_END)
    spark.run(client, URL, tmp_path, window, user_key=USER_KEY)
    return tmp_path


def full_sessions(out: Path) -> dict[str, list[str]]:
    """session_id -> its songs in play order, from the full sessions."""
    rows = pq.read_table(out / "sessions").to_pylist()
    by_session: dict[str, list[tuple[object, str]]] = defaultdict(list)
    for r in rows:
        by_session[r["session_id"]].append((r["ts"], r["recording_mbid"]))
    return {s: [mbid for _, mbid in sorted(listens)] for s, listens in by_session.items()}


def test_uuid_keys_round_trip_with_missing_values() -> None:
    values = pa.array([rec(1), None, ARTIST_Y])
    keys = compact.uuid_keys(values)
    assert keys.dtype == "S32"
    assert compact.uuid_strings(keys).to_pylist() == [rec(1), None, ARTIST_Y]


def test_a_song_whose_mbid_is_the_nil_uuid_is_kept() -> None:
    nil = "00000000-0000-0000-0000-000000000000"
    keys = compact.uuid_keys(pa.array([nil, rec(1)]))
    assert compact.uuid_strings(keys, nil_is_missing=False).to_pylist() == [nil, rec(1)]


def test_uuid_keys_refuse_values_that_are_not_uuids() -> None:
    with pytest.raises(ValueError, match="36"):
        compact.uuid_keys(pa.array([rec(1), "not-a-uuid"]))


def test_compact_copy_holds_every_session_in_play_order(out: Path) -> None:
    before = {p: p.read_bytes() for p in (out / "sessions").rglob("*.parquet")}

    report = compact.build(out, uploader=None)

    assert (report.listens, report.sessions, report.recordings, report.users) == (12, 4, 9, 3)
    assert report.r2_prefix is None
    songs = pq.read_table(out / "compact" / "recordings.parquet").to_pylist()
    assert [s["id"] for s in songs] == list(range(9))
    top = songs[0]
    assert (top["id"], top["recording_mbid"], top["listens"]) == (0, rec(1), 4)
    assert top["artist_mbid"] in {ARTIST_X, ARTIST_Y}  # credited to both: the first one seen
    assert sum(s["listens"] for s in songs) == 12
    by_id = {s["id"]: s["recording_mbid"] for s in songs}
    # rec(6) was played with no artist credit MBID: kept, artist unknown
    assert next(s for s in songs if s["recording_mbid"] == rec(6))["artist_mbid"] is None
    assert next(s for s in songs if s["recording_mbid"] == rec(2))["artist_mbid"] == ARTIST_X

    sessions = pq.read_table(out / "compact" / "sessions").to_pylist()
    as_songs = sorted([by_id[t] for t in s["tracks"]] for s in sessions)
    assert as_songs == sorted(full_sessions(out).values())
    # the session across the piece boundary is whole, in order
    assert [rec(1), rec(6), rec(7)] in as_songs
    assert sorted({s["user"] for s in sessions}) == [0, 1, 2]
    # the full sessions are only read
    assert {p: p.read_bytes() for p in (out / "sessions").rglob("*.parquet")} == before


def test_song_totals_are_the_same_when_merged_in_many_steps(
    out: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = sorted((out / "sessions").rglob("part-*.parquet"))
    at_once = compact.song_totals(files)
    monkeypatch.setattr(compact, "_MERGE_EVERY", 1)
    stepwise = compact.song_totals(files)
    for a, b in zip(at_once, stepwise, strict=True):
        assert a.tolist() == b.tolist()


def test_a_missing_sessions_file_stops_the_build(out: Path) -> None:
    next((out / "sessions").rglob("part-*.parquet")).unlink()
    with pytest.raises(ValueError, match="the pieces report 12"):
        compact.build(out, uploader=None)
    assert not (out / "compact").exists()


def test_only_finished_pieces_are_read(out: Path) -> None:
    (out / "pieces" / "00000.json").unlink()  # piece 0 "still being written"
    report = compact.build(out, uploader=None)
    assert report.pieces_done == 2
    assert all("part-00000" not in p.name for p in (out / "compact").rglob("*.parquet"))


def test_upload_goes_under_compact_and_is_refused_over_the_free_size(out: Path) -> None:
    uploads = Uploads()
    report = compact.build(out, uploader=uploads)
    assert report.r2_prefix == "listenbrainz/compact"
    assert "listenbrainz/compact/recordings.parquet" in uploads.keys
    assert "listenbrainz/compact/report.json" in uploads.keys
    assert all(k.startswith("listenbrainz/compact/") for k in uploads.keys)

    too_small = Uploads()
    with pytest.raises(compact.TooBig):
        compact.build(out, uploader=too_small, max_upload_bytes=100)
    assert too_small.keys == []
