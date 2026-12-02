import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kwamz_pipeline.listenbrainz import dumps, spark
from kwamz_pipeline.listenbrainz.dumps import download_range, httpx_fetch
from kwamz_pipeline.listenbrainz.listens import Window
from kwamz_pipeline.listenbrainz.sessions import SESSIONS_SCHEMA, UserHasher, session_id
from kwamz_pipeline.net import USER_AGENT, make_client
from kwamz_pipeline.testing.spark_dump import (
    ARTIST_X,
    ARTIST_Y,
    DUMP,
    SPARK_SCHEMA,
    WINDOW_END,
    WINDOW_START,
    fixture_pieces,
    parquet_bytes,
    rec,
    row,
    spark_tar,
    write_parquet,
)

WINDOW = Window(WINDOW_START, WINDOW_END)
KEY = b"k" * 32
BASE = "https://data.metabrainz.org/pub/musicbrainz/listenbrainz/fullexport"
URL = f"{BASE}/listenbrainz-dump-2789-20261115-000003-full/{DUMP}.tar"


class Mirror:
    """Serves archives by URL, answering single range requests like the real mirror."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.ranges: list[tuple[str, int, int]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == f"{BASE}/":
            dirs = {u.rsplit("/", 2)[-2] for u in self.files}
            return httpx.Response(200, text="".join(f'<a href="{d}/">x</a>' for d in dirs))
        if url.endswith("/") and url.startswith(BASE):
            names = [u.rsplit("/", 1)[-1] for u in self.files if u.startswith(url)]
            return httpx.Response(200, text="".join(f'<a href="{n}">x</a>' for n in names))
        data = self.files.get(url)
        if data is None:
            return httpx.Response(404)
        spec = request.headers["Range"].removeprefix("bytes=")
        start_s, end_s = spec.split("-")
        start, end = int(start_s), int(end_s) + 1
        if start >= len(data):
            return httpx.Response(416)
        self.ranges.append((url, start, end))
        return httpx.Response(206, content=data[start:end])

    def client(self) -> httpx.Client:
        return make_client(transport=httpx.MockTransport(self.handler))


def read_sessions(out: Path) -> pa.Table:
    files = sorted((out / "sessions").rglob("*.parquet"))
    return pa.concat_tables(pq.read_table(f, schema=SESSIONS_SCHEMA) for f in files)


# --- tar walking ----------------------------------------------------------------


@pytest.mark.parametrize("long_names", [False, True])
def test_list_pieces_finds_each_piece_and_its_bytes(long_names: bool) -> None:
    months = {i: parquet_bytes(rows) for i, rows in fixture_pieces().items()}
    archive = spark_tar(months, long_names=long_names)

    pieces = spark.list_pieces(lambda offset, length: archive[offset : offset + length])

    assert [p.index for p in pieces] == [0, 1, 2]
    for piece in pieces:
        assert archive[piece.offset : piece.offset + piece.size] == months[piece.index]


def test_list_pieces_rejects_something_that_is_not_a_tar() -> None:
    junk = b"\x28\xb5\x2f\xfd" + b"z" * 2000  # e.g. a .tar.zst
    with pytest.raises(spark.DumpFormatError):
        spark.list_pieces(lambda offset, length: junk[offset : offset + length])


def test_latest_spark_url_picks_the_newest_full_dump() -> None:
    older = URL.replace("2789-20261115", "2759-20261101")
    mirror = Mirror({older: b"", URL: b""})
    assert spark.latest_spark_url(mirror.client()) == URL


def test_download_range_fetches_exactly_the_member(tmp_path: Path) -> None:
    data = bytes(range(256)) * 400
    mirror = Mirror({URL: data})
    out = download_range(
        httpx_fetch(mirror.client()),
        URL,
        1000,
        90_000,
        tmp_path / "p",
        connections=3,
        segment_bytes=7000,
    )
    assert out.read_bytes() == data[1000:90_000]
    assert len(mirror.ranges) == 13
    assert [p.name for p in tmp_path.iterdir()] == ["p"]  # no segment files left


def test_download_range_retries_slow_segments_on_a_new_connection(tmp_path: Path) -> None:
    data = bytes(range(256)) * 100
    calls: list[int] = []

    def fetch(url: str, start: int, end: int, dest: Path) -> None:
        calls.append(start)
        if calls.count(start) < 3:  # the first two connections for each segment are slow
            raise dumps.SlowConnection("30 KB/s")
        dest.write_bytes(data[start:end])

    out = download_range(fetch, URL, 0, len(data), tmp_path / "p", segment_bytes=10_000)

    assert out.read_bytes() == data
    assert len(calls) == 9


def test_download_range_gives_up_on_a_missing_file(tmp_path: Path) -> None:
    def fetch(url: str, start: int, end: int, dest: Path) -> None:
        raise FileNotFoundError("gone")

    with pytest.raises(FileNotFoundError):
        download_range(fetch, URL, 0, 100, tmp_path / "p")


@pytest.mark.parametrize(
    ("code", "stderr", "error"),
    [
        (28, "Operation too slow", dumps.SlowConnection),
        (22, "The requested URL returned error: 404", FileNotFoundError),
        (56, "The requested URL returned error: 503", dumps.SlowConnection),
        (6, "Could not resolve host", OSError),
    ],
)
def test_curl_fetch_maps_curl_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    code: int,
    stderr: str,
    error: type[Exception],
) -> None:
    seen: list[list[str]] = []

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        seen.append(argv)
        return subprocess.CompletedProcess(argv, code, "", stderr)

    monkeypatch.setattr(dumps.subprocess, "run", run)
    monkeypatch.setattr(dumps.time, "sleep", lambda _s: None)
    with pytest.raises(error):
        dumps.curl_fetch(URL, 10, 20, tmp_path / "p")
    argv = seen[0]
    assert argv[argv.index("--range") + 1] == "10-19"
    assert argv[argv.index("--user-agent") + 1] == USER_AGENT
    assert "--http2" in argv


def test_curl_fetch_checks_the_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        Path(argv[argv.index("--output") + 1]).write_bytes(b"12345")
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(dumps.subprocess, "run", run)
    with pytest.raises(ValueError, match="short"):
        dumps.curl_fetch(URL, 0, 10, tmp_path / "p")
    dumps.curl_fetch(URL, 0, 5, tmp_path / "p")


# --- one piece ------------------------------------------------------------------


def process(
    tmp_path: Path,
    piece: int,
    rows: list[dict[str, object]],
    *,
    carried: pa.Table | None = None,
    hold_back: bool = True,
    window: Window = WINDOW,
) -> tuple[spark.PieceStats, pa.Table]:
    src = write_parquet(tmp_path / f"{piece}.parquet", rows)  # type: ignore[arg-type]
    listens, stats = spark.read_piece(src, window, dump=DUMP, piece=piece, min_mapped=0.5)
    carry = spark.sessionise_piece(
        listens, carried, stats, tmp_path / "out", UserHasher(KEY, 1), hold_back=hold_back
    )
    return stats, carry


def test_a_piece_is_sessionised_like_b1(tmp_path: Path) -> None:
    stats, carry = process(tmp_path, 0, fixture_pieces()[0], hold_back=False)

    assert (stats.rows, stats.mapped, stats.duplicates_dropped) == (7, 6, 1)
    assert (stats.listens_kept, stats.sessions, stats.users) == (3, 1, 1)
    assert stats.short_session_listens_dropped == 2  # user 2's two listens, nothing older
    assert carry.num_rows == 0
    rows = read_sessions(tmp_path / "out").to_pylist()
    user1 = UserHasher(KEY, 1)("id:1")[0]  # same pseudonym rule as the JSON dumps' user_id
    assert [r["recording_mbid"] for r in rows] == [rec(1), rec(2), rec(3)]
    start = int(datetime(2024, 1, 10, 10, tzinfo=UTC).timestamp())
    assert {(r["user_hash"], r["session_id"]) for r in rows} == {(user1, session_id(user1, start))}
    assert (tmp_path / "out/sessions/year=2024/month=01/part-00000.parquet").exists()


def test_sessions_that_may_continue_in_the_older_piece_are_held_back(tmp_path: Path) -> None:
    stats, carry = process(tmp_path, 1, fixture_pieces()[1])

    # user 2's 00:05 listen is within 30 min of the piece's start: held back, with nothing
    # written for it; user 1's short session and user 3's session start later.
    assert carry.to_pylist() == [
        {
            "user_id": 2,
            "ts": int(datetime(2024, 1, 11, 0, 5, tzinfo=UTC).timestamp()),
            "recording_mbid": rec(7),
            "artist_mbid": ARTIST_Y,
        }
    ]
    assert (stats.carried_out, stats.listens_kept, stats.short_session_listens_dropped) == (1, 3, 2)

    older, rest = process(tmp_path, 0, fixture_pieces()[0], carried=carry, hold_back=False)

    assert (older.carried_in, older.listens_kept, older.sessions) == (1, 6, 2)
    assert rest.num_rows == 0
    user2 = UserHasher(KEY, 1)("id:2")[0]
    joined = [r for r in read_sessions(tmp_path / "out").to_pylist() if r["user_hash"] == user2]
    assert [r["recording_mbid"] for r in joined] == [rec(1), rec(6), rec(7)]
    assert [r["artist_mbid"] for r in joined] == [ARTIST_Y, None, ARTIST_Y]
    assert len({r["session_id"] for r in joined}) == 1


def test_a_rerun_of_a_piece_replaces_its_files(tmp_path: Path) -> None:
    for _ in range(2):
        process(tmp_path, 0, fixture_pieces()[0], hold_back=False)
    assert read_sessions(tmp_path / "out").num_rows == 3


def test_a_changed_schema_stops_before_writing(tmp_path: Path) -> None:
    schema = pa.schema([f for f in SPARK_SCHEMA if f.name != "recording_mbid"])
    rows = [{k: v for k, v in r.items() if k != "recording_mbid"} for r in fixture_pieces()[0]]
    src = write_parquet(tmp_path / "0.parquet", rows, schema)

    with pytest.raises(spark.DumpFormatError, match="recording_mbid"):
        spark.read_piece(src, WINDOW, dump=DUMP, piece=0, min_mapped=0.5)


def test_a_piece_with_mostly_unmapped_listens_stops_the_run(tmp_path: Path) -> None:
    rows = [
        row(1, f"2024-03-01 {h:02d}:{m:02d}:{s:02d}", rec(1) if s == 0 else None)
        for h in range(16)
        for m in range(60)
        for s in range(0, 60, 5)
    ]  # 11,520 listens, 1 in 12 mapped
    src = write_parquet(tmp_path / "5.parquet", rows)

    with pytest.raises(spark.DumpFormatError, match="recording MBID"):
        spark.read_piece(src, WINDOW, dump=DUMP, piece=5, min_mapped=0.5)


def test_a_piece_out_of_time_order_stops_the_run(tmp_path: Path) -> None:
    rows = [row(1, "2024-01-10 10:00:00", rec(1)), row(1, "2024-01-09 10:00:00", rec(2))]
    src = write_parquet(tmp_path / "0.parquet", rows)
    with pytest.raises(spark.DumpFormatError, match="sorted"):
        spark.read_piece(src, WINDOW, dump=DUMP, piece=0, min_mapped=0.5)


def test_listens_outside_the_window_are_left_out(tmp_path: Path) -> None:
    rows = [row(1, f"2023-12-31 23:{m}:00", rec(1)) for m in (40, 45, 50)]
    stats, _ = process(tmp_path, 0, rows, hold_back=False)
    assert (stats.outside_window, stats.listens_kept) == (3, 0)
    assert not list((tmp_path / "out").rglob("part-*.parquet"))


# --- the whole run --------------------------------------------------------------


def test_run_goes_newest_first_carries_across_pieces_and_totals(
    tmp_path: Path,
) -> None:
    mirror = Mirror({URL: spark_tar(fixture_pieces())})
    lines: list[str] = []

    result = spark.run(
        mirror.client(),
        URL,
        tmp_path,
        WINDOW,
        user_key=KEY,
        progress=lines.append,
    )

    assert result.processed == [2, 1, 0]
    done = spark.done_pieces(tmp_path)
    assert (done[2].carried_out, done[1].carried_in, done[1].carried_out) == (3, 3, 1)
    assert done[0].carried_in == 1
    # piece 2's session was held back and written with piece 1, under its own month
    assert (tmp_path / "sessions/year=2024/month=02/part-00001.parquet").exists()
    assert lines[-1].endswith("(3/3 pieces done)")
    assert not list(tmp_path.glob(".piece-*"))  # downloaded pieces are gone
    assert not list((tmp_path / "carry").glob("*"))  # every carry was merged

    report = spark.finalize(tmp_path, WINDOW, pieces_total=result.total)

    assert (report.pieces_done, report.pieces_total, report.listens_held_back) == (3, 3, 0)
    assert (report.listens_kept, report.sessions) == (12, 4)
    assert (report.rows, report.mapped) == (16, 15)
    assert report.unique_recordings == 9
    assert report.dump == DUMP
    counts = {
        r["recording_mbid"]: r["listens"]
        for r in pq.read_table(tmp_path / "recording_counts.parquet").to_pylist()
    }
    assert counts[rec(1)] == 4
    artists = pq.read_table(tmp_path / "artist_counts.parquet").to_pylist()
    assert artists == [
        {"artist_mbid": ARTIST_X, "listens": 6},
        {"artist_mbid": ARTIST_Y, "listens": 5},
    ]
    assert json.loads((tmp_path / "report.json").read_text())["listens_kept"] == 12


def test_run_resumes_where_it_stopped(tmp_path: Path) -> None:
    mirror = Mirror({URL: spark_tar(fixture_pieces())})
    first = spark.run(mirror.client(), URL, tmp_path, WINDOW, user_key=KEY, limit=1)
    assert first.processed == [2]
    assert (tmp_path / "carry" / "00002.parquet").exists()

    second = spark.run(mirror.client(), URL, tmp_path, WINDOW, user_key=KEY)
    assert second.processed == [1, 0]
    third = spark.run(mirror.client(), URL, tmp_path, WINDOW, user_key=KEY)
    assert third.processed == []
    report = spark.finalize(tmp_path, WINDOW)
    assert (report.listens_kept, report.sessions) == (12, 4)  # same as in one go


def test_run_stays_on_its_dump(tmp_path: Path) -> None:
    newer = URL.replace("2789-20261115", "2819-20261201")
    mirror = Mirror({URL: spark_tar(fixture_pieces()), newer: spark_tar(fixture_pieces())})
    spark.run(mirror.client(), URL, tmp_path, WINDOW, user_key=KEY, limit=1)

    with pytest.raises(spark.DumpGone, match="cuts its pieces differently"):
        spark.run(mirror.client(), newer, tmp_path, WINDOW, user_key=KEY)
    assert spark.pinned_url(tmp_path) == URL


def test_a_dump_that_left_the_mirror_stops_the_run(tmp_path: Path) -> None:
    mirror = Mirror({URL: spark_tar(fixture_pieces())})
    spark.run(mirror.client(), URL, tmp_path, WINDOW, user_key=KEY, limit=1)
    del mirror.files[URL]

    with pytest.raises(spark.DumpGone, match="no longer on the mirror"):
        spark.run(mirror.client(), URL, tmp_path, WINDOW, user_key=KEY)
    assert sorted(spark.done_pieces(tmp_path)) == [2]


def test_a_bad_piece_stops_the_run_without_marking_it_done(tmp_path: Path) -> None:
    pieces: dict[int, list[dict[str, object]]] = dict(fixture_pieces())  # type: ignore[arg-type]
    pieces[3] = [row(1, "2024-03-02 00:00:00", rec(1)), row(1, "2024-03-01 00:00:00", rec(1))]
    mirror = Mirror({URL: spark_tar(pieces)})  # type: ignore[arg-type]

    with pytest.raises(spark.DumpFormatError):
        spark.run(mirror.client(), URL, tmp_path, WINDOW, user_key=KEY)

    assert spark.done_pieces(tmp_path) == {}


def test_pieces_that_overlap_in_time_stop_the_run(tmp_path: Path) -> None:
    pieces = fixture_pieces()
    pieces[1], pieces[2] = pieces[2], pieces[1]  # piece 1 now ends after piece 2 starts
    mirror = Mirror({URL: spark_tar(pieces)})

    with pytest.raises(spark.DumpFormatError, match="time order"):
        spark.run(mirror.client(), URL, tmp_path, WINDOW, user_key=KEY)
    assert sorted(spark.done_pieces(tmp_path)) == [2]


def test_finalize_needs_at_least_one_piece(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="no pieces"):
        spark.finalize(tmp_path, WINDOW)


def test_finalize_before_every_piece_is_done(tmp_path: Path) -> None:
    mirror = Mirror({URL: spark_tar(fixture_pieces())})
    spark.run(mirror.client(), URL, tmp_path, WINDOW, user_key=KEY, limit=1)

    report = spark.finalize(tmp_path, WINDOW, pieces_total=3)

    assert (report.pieces_done, report.listens_kept, report.listens_held_back) == (1, 0, 3)
    assert report.first_listen == "2024-02-02T20:00:00Z"


def test_manifest_walk_retries_and_resumes_after_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(spark.time, "sleep", lambda _s: None)
    archive = spark_tar(fixture_pieces())
    mirror = Mirror({URL: archive})
    pieces = spark.list_pieces(lambda o, n: archive[o : o + n])
    calls = [0]
    real = mirror.handler

    def flaky(request: httpx.Request) -> httpx.Response:
        calls[0] += 1
        if calls[0] == 2:  # one slow answer: retried
            raise httpx.ReadTimeout("slow", request=request)
        start = int(request.headers["Range"].removeprefix("bytes=").split("-")[0])
        if start >= pieces[1].offset - 2048:  # the mirror goes away before the last member
            return httpx.Response(503)
        return real(request)

    manifest = tmp_path / "m.json"
    client = make_client(transport=httpx.MockTransport(flaky))
    with pytest.raises(httpx.HTTPError):
        spark.load_manifest(client, URL, manifest, retries=2)
    partial = json.loads((tmp_path / "m.json.partial").read_text())
    assert [p["index"] for p in partial["pieces"]] == [0]

    mirror.ranges.clear()
    assert spark.load_manifest(mirror.client(), URL, manifest) == pieces
    assert min(start for _, start, _ in mirror.ranges) == partial["offset"]  # resumed
    assert not (tmp_path / "m.json.partial").exists()
    assert spark.load_manifest(make_client(transport=httpx.MockTransport(flaky)), URL, manifest)
