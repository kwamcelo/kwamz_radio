import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest

from kwamz_pipeline.listenbrainz import listens as listens_module
from kwamz_pipeline.listenbrainz.listens import Listen, NothingUsable, Window, iter_listens
from kwamz_pipeline.listenbrainz.run import TooFewKept, process_dump
from kwamz_pipeline.listenbrainz.sessions import (
    SESSIONS_SCHEMA,
    UserHasher,
    assign_sessions,
    build_sessions,
)
from kwamz_pipeline.testing.listenbrainz_dump import (
    ARTIST_X,
    ARTIST_Y,
    DUMP_ROOT,
    USER_KEY,
    WINDOW_END,
    WINDOW_START,
    listens_file,
    rec,
    ts,
    write_dump,
)

WINDOW = Window(WINDOW_START, WINDOW_END)
MIN = 60


def sessions_of(users: list[int], times: list[int], min_tracks: int = 3) -> list[int]:
    return assign_sessions(
        np.asarray(users, dtype=np.int64), np.asarray(times, dtype=np.int64), 30 * MIN, min_tracks
    ).tolist()


# --- assign_sessions -------------------------------------------------------


def test_gap_of_exactly_30_min_continues_and_over_30_min_splits() -> None:
    times = [0, 30 * MIN, 60 * MIN, 90 * MIN + 1, 91 * MIN, 92 * MIN]
    assert sessions_of([0] * 6, times) == [0, 0, 0, 1, 1, 1]


def test_sessions_shorter_than_three_tracks_are_dropped() -> None:
    times = [0, MIN, 100 * MIN, 101 * MIN, 102 * MIN, 300 * MIN]
    assert sessions_of([0] * 6, times) == [-1, -1, 0, 0, 0, -1]


def test_a_new_user_always_starts_a_new_session() -> None:
    assert sessions_of([0, 0, 0, 1, 1, 1], [0, 1, 2, 3, 4, 5]) == [0, 0, 0, 1, 1, 1]
    assert sessions_of([0, 0, 1, 1], [0, 1, 2, 3]) == [-1, -1, -1, -1]


def test_empty_input() -> None:
    assert sessions_of([], []) == []


def test_user_hash_is_keyed_and_stable() -> None:
    a = UserHasher(USER_KEY, 8)
    b = UserHasher(b"another-key-0123456789", 8)
    assert a("name:bob") == UserHasher(USER_KEY, 8)("name:bob")
    assert a("name:bob")[0] != b("name:bob")[0]
    assert len(a("name:bob")[0]) == 32
    with pytest.raises(ValueError):
        UserHasher(b"short", 8)


# --- fixture dump end to end ----------------------------------------------


def read_sessions(run_dir: Path) -> list[dict[str, Any]]:
    table = ds.dataset(run_dir / "sessions", format="parquet", partitioning="hive").to_table()
    rows = table.to_pylist()
    rows.sort(key=lambda r: (r["user_hash"], r["ts"]))
    return rows


def at(value: str) -> datetime:
    return datetime.fromtimestamp(ts(value), UTC)


@pytest.fixture
def built(fixture_dump: Path, tmp_path: Path) -> Path:
    run_dir = tmp_path / "out"
    # Few buckets and a tiny buffer, so spilling and bucket merging are exercised.
    listens = iter_listens(fixture_dump, WINDOW)
    build_sessions(listens, run_dir, user_key=USER_KEY, buckets=3, buffer_rows=2)
    return run_dir


def test_fixture_dump_is_filtered_and_sessionised(built: Path) -> None:
    alice, _ = UserHasher(USER_KEY, 3)("id:1")
    bob, _ = UserHasher(USER_KEY, 3)("name:bob")
    rows = read_sessions(built)

    by_session: dict[str, list[tuple[str, datetime, str, str | None]]] = {}
    for r in rows:
        by_session.setdefault(r["session_id"], []).append(
            (r["user_hash"], r["ts"], r["recording_mbid"], r["artist_mbid"])
        )
    got = sorted(by_session.values(), key=lambda s: s[0][1])
    assert got == [
        [  # A1: gaps of 10 and exactly 30 minutes
            (alice, at("2024-02-01T10:00:00"), rec(1), ARTIST_X),
            (alice, at("2024-02-01T10:10:00"), rec(2), ARTIST_X),
            (alice, at("2024-02-01T10:40:00"), rec(3), ARTIST_Y),
        ],
        [  # B2: sorted, crosses into April, partitioned by its start
            (bob, at("2024-03-31T23:50:00"), rec(6), None),
            (bob, at("2024-04-01T00:05:00"), rec(7), None),
            (bob, at("2024-04-01T00:20:00"), rec(8), None),
        ],
        [  # A3: duplicate and unmapped listen gone
            (alice, at("2024-05-10T20:00:00"), rec(1), ARTIST_X),
            (alice, at("2024-05-10T20:04:00"), rec(2), ARTIST_X),
            (alice, at("2024-05-10T20:08:00"), rec(6), ARTIST_Y),
        ],
    ]
    assert {(r["year"], r["month"]) for r in rows} == {(2024, 2), (2024, 3), (2024, 5)}


def test_output_schema_and_layout(built: Path) -> None:
    parts = sorted(p.relative_to(built).as_posix() for p in built.rglob("*.parquet"))
    assert "artist_counts.parquet" in parts and "recording_counts.parquet" in parts
    session_parts = [p for p in parts if p.startswith("sessions/")]
    assert {p.rsplit("/", 1)[0] for p in session_parts} == {
        "sessions/year=2024/month=02",
        "sessions/year=2024/month=03",
        "sessions/year=2024/month=05",
    }
    assert pq.read_schema(built / session_parts[0]).equals(SESSIONS_SCHEMA, check_metadata=False)
    assert not (built / "_spill").exists()


def test_counts(built: Path) -> None:
    recordings = {
        r["recording_mbid"]: r["listens"]
        for r in pq.read_table(built / "recording_counts.parquet").to_pylist()
    }
    assert recordings == {rec(1): 2, rec(2): 2, rec(3): 1, rec(6): 2, rec(7): 1, rec(8): 1}
    artists = pq.read_table(built / "artist_counts.parquet").to_pylist()
    assert artists == [
        {"artist_mbid": ARTIST_X, "listens": 4},
        {"artist_mbid": ARTIST_Y, "listens": 2},
    ]


def test_session_ids_are_deterministic(fixture_dump: Path, built: Path, tmp_path: Path) -> None:
    again = tmp_path / "again"
    build_sessions(iter_listens(fixture_dump, WINDOW), again, user_key=USER_KEY, buckets=7)
    ids = lambda d: sorted({r["session_id"] for r in read_sessions(d)})  # noqa: E731
    assert ids(built) == ids(again)


def test_refuses_to_mix_into_existing_output(built: Path) -> None:
    with pytest.raises(FileExistsError):
        build_sessions(iter([]), built, user_key=USER_KEY)


def test_input_order_does_not_matter(tmp_path: Path) -> None:
    listens = [Listen("u", t * MIN, rec(t % 3 + 1), None) for t in (5, 0, 3, 1, 4, 2)]
    build_sessions(listens, tmp_path / "out", user_key=USER_KEY, buckets=2)
    rows = read_sessions(tmp_path / "out")
    assert [int(r["ts"].timestamp()) // MIN for r in rows] == [0, 1, 2, 3, 4, 5]
    assert len({r["session_id"] for r in rows}) == 1


# --- process_dump -----------------------------------------------------------


class FakeUploader:
    def __init__(self) -> None:
        self.uploads: dict[str, bytes] = {}

    def upload(self, path: Path, key: str) -> None:
        self.uploads[key] = path.read_bytes()


def test_process_dump_reports_uploads_and_deletes_the_dump(
    fixture_dump: Path, tmp_path: Path
) -> None:
    uploader = FakeUploader()
    report = process_dump(
        fixture_dump,
        tmp_path / "out",
        WINDOW,
        user_key=USER_KEY,
        uploader=uploader,
        buckets=4,
        min_kept=0.4,
    )

    assert (
        report.listens_kept,
        report.users,
        report.sessions,
        report.unique_recordings,
        report.unique_artists,
    ) == (9, 2, 3, 6, 2)
    assert (report.lines_scanned, report.listens_matched, report.duplicates_dropped) == (20, 14, 1)
    assert report.short_session_listens_dropped == 4
    assert report.dump == DUMP_ROOT
    assert not fixture_dump.exists()

    prefix = f"listenbrainz/sessions/{DUMP_ROOT}/"
    assert all(key.startswith(prefix) for key in uploader.uploads)
    assert json.loads(uploader.uploads[prefix + "report.json"])["listens_kept"] == 9
    assert sum(key.endswith(".parquet") for key in uploader.uploads) == report.parquet_files + 2

    # Pseudonymised: no raw user names or ids anywhere in what leaves the machine.
    for content in uploader.uploads.values():
        assert b"alice" not in content and b"bob" not in content and b"id:1" not in content


def test_dump_is_kept_when_asked_or_when_upload_fails(fixture_dump: Path, tmp_path: Path) -> None:
    process_dump(
        fixture_dump,
        tmp_path / "a",
        WINDOW,
        user_key=USER_KEY,
        uploader=None,
        delete_dump=False,
        min_kept=0,
    )
    assert fixture_dump.exists()

    class Broken:
        def upload(self, path: Path, key: str) -> None:
            raise ConnectionError("R2 down")

    with pytest.raises(ConnectionError):
        process_dump(
            fixture_dump, tmp_path / "b", WINDOW, user_key=USER_KEY, uploader=Broken(), min_kept=0
        )
    assert fixture_dump.exists()


def test_a_run_that_keeps_too_little_uploads_and_deletes_nothing(
    fixture_dump: Path, tmp_path: Path
) -> None:
    uploads: list[str] = []

    class Recorder:
        def upload(self, path: Path, key: str) -> None:
            uploads.append(key)

    with pytest.raises(TooFewKept, match="45.0% of 20 lines"):
        process_dump(fixture_dump, tmp_path / "out", WINDOW, user_key=USER_KEY, uploader=Recorder())

    assert fixture_dump.exists()
    assert uploads == []
    report = json.loads(next((tmp_path / "out").rglob("report.json")).read_text())
    assert report["listens_kept"] == 9


def test_a_dump_with_nothing_usable_stops_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(listens_module, "EARLY_CHECK_LINES", 3)
    lines = [
        {"user_id": 1, "timestamp": 1_700_000_000 + i, "track_metadata": {"track_name": "t"}}
        for i in range(5)
    ]
    dump = write_dump(tmp_path / "d.tar.zst", {"listens/2023/11.listens": listens_file(lines)})

    with pytest.raises(NothingUsable):
        list(iter_listens(dump, Window(datetime(2023, 1, 1, tzinfo=UTC), WINDOW_END)))
