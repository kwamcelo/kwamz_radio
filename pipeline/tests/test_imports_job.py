import json
import uuid
from pathlib import Path
from typing import Any

import psycopg
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest

from kwamz_pipeline.imports.archive import ExportError, find_export_files, write_minimal_zip
from kwamz_pipeline.imports.job import (
    PLAYS_SCHEMA,
    app_user,
    process_export,
    read_plays,
    run_import,
    upload_key,
)
from kwamz_pipeline.imports.plays import Source
from kwamz_pipeline.listenbrainz.sessions import SESSIONS_SCHEMA, UserHasher
from kwamz_pipeline.r2 import DirStore
from kwamz_pipeline.testing.exports import (
    USER_KEY,
    FakeResolver,
    apple_zip,
    mbid,
    spotify_zip,
)

USER = "kwamz:00000000-0000-4000-8000-000000000001"
USER_HASH = UserHasher(USER_KEY, 1)(USER)[0]


def sessions(store: DirStore) -> list[dict[str, Any]]:
    root = store.root / "exports" / "sessions" / USER_HASH / "sessions"
    table = ds.dataset(root, format="parquet", partitioning="hive").to_table()
    assert table.select(SESSIONS_SCHEMA.names).schema.equals(SESSIONS_SCHEMA)
    return sorted(table.to_pylist(), key=lambda r: r["ts"])


def run(
    store: DirStore, tmp: Path, source: Source, archive: Path, others: list[str] | None = None
) -> Any:
    return process_export(
        find_export_files(archive),
        source,
        import_id=uuid.uuid4(),
        user=USER,
        resolver=FakeResolver(),
        user_key=USER_KEY,
        store=store,
        workdir=tmp / f"work-{source}",
        other_plays_keys=others or [],
    )


def test_spotify_import_end_to_end(tmp_path: Path) -> None:
    store = DirStore(tmp_path / "store")
    outcome = run(store, tmp_path, Source.SPOTIFY, spotify_zip(tmp_path))

    # 8 plays; "Basement Demo" is unmatched; everything matched is on Apple.
    assert outcome.report.summary() == "8 plays, 88% matched, 88% playable"
    assert outcome.stats["parse"]["plays"] == 8

    plays_path = store.root / outcome.plays_key
    assert outcome.plays_key.startswith(f"exports/plays/{USER_HASH}/")
    assert pq.read_schema(plays_path).equals(PLAYS_SCHEMA)
    plays = read_plays(plays_path)
    assert len(plays) == 8
    demo = next(p for p in plays if p.title == "Basement Demo")
    assert (demo.song_id, demo.recording_mbid, demo.playable) == (None, None, False)

    # Session 1: Midnight City, Digital Love, Reptilia (1901 was a 14 s skip).
    # Day 2: two plays with an MBID and one without -> too short, dropped.
    rows = sessions(store)
    assert [r["recording_mbid"] for r in rows] == [
        mbid("Midnight City"),
        mbid("Digital Love"),
        mbid("Reptilia"),
    ]
    assert {r["user_hash"] for r in rows} == {USER_HASH}
    assert len({r["session_id"] for r in rows}) == 1
    s = outcome.stats["sessions"]
    assert (s["short_plays"], s["without_mbid"], s["sessions"]) == (2, 1, 1)
    report = json.loads(
        (store.root / "exports" / "sessions" / USER_HASH / "report.json").read_text()
    )
    assert report["listens_kept"] == 3


def test_second_import_dedupes_against_the_first_and_rebuilds_sessions(tmp_path: Path) -> None:
    store = DirStore(tmp_path / "store")
    first = run(store, tmp_path, Source.SPOTIFY, spotify_zip(tmp_path))
    second = run(store, tmp_path, Source.APPLE, apple_zip(tmp_path), [first.plays_key])

    # Apple report covers its own plays: all 6 matched, "Hang With Me" not on Apple.
    assert second.report.summary() == "6 plays, 100% matched, 83% playable"
    assert second.stats["sessions"]["dedupe"]["cross_source_duplicates"] == 1
    assert second.stats["sessions"]["plays_total"] == 14

    rows = sessions(store)
    by_session: dict[str, list[str]] = {}
    for r in rows:
        by_session.setdefault(r["session_id"], []).append(r["recording_mbid"])
    assert sorted(by_session.values(), key=len) == [
        # Apple, June: Call Your Girlfriend was a 5 s skip.
        [mbid("Dancing On My Own"), mbid("Hang With Me"), mbid("Indestructible")],
        # Spotify session + Apple's later Digital Love (Midnight City only once).
        [mbid("Midnight City"), mbid("Digital Love"), mbid("Reptilia"), mbid("Digital Love")],
    ]
    # The old session files were replaced, not added to.
    files = store.list_keys(f"exports/sessions/{USER_HASH}/sessions/")
    assert len(files) == 2


def test_resolver_sees_each_song_once_with_apple_duration_hints(tmp_path: Path) -> None:
    resolver = FakeResolver()
    process_export(
        find_export_files(apple_zip(tmp_path)),
        Source.APPLE,
        import_id=uuid.uuid4(),
        user=USER,
        resolver=resolver,
        user_key=USER_KEY,
        store=DirStore(tmp_path / "store"),
        workdir=tmp_path / "work",
    )
    assert len(resolver.calls) == len(set(resolver.calls)) == 6
    assert ("M83", "Midnight City", 243960) in resolver.calls


def test_export_without_plays_is_an_error(tmp_path: Path) -> None:
    archive = tmp_path / "empty"
    (archive / "Spotify Extended Streaming History").mkdir(parents=True)
    (
        archive / "Spotify Extended Streaming History" / "Streaming_History_Audio_2020.json"
    ).write_text("[]")
    with pytest.raises(ExportError, match="No music plays"):
        run(DirStore(tmp_path / "store"), tmp_path, Source.SPOTIFY, archive)


# --- run_import (imports table bookkeeping) ------------------------------------------


@pytest.fixture
def user_id(conn: psycopg.Connection) -> uuid.UUID:
    uid = uuid.uuid4()
    conn.execute("insert into auth.users (id) values (%s)", (uid,))
    conn.execute("insert into users (id) values (%s)", (uid,))
    conn.commit()
    return uid


def new_import(conn: psycopg.Connection, user_id: uuid.UUID, source: str) -> uuid.UUID:
    row = conn.execute(
        "insert into imports (user_id, source, consent_at) values (%s, %s, now()) returning id",
        (user_id, source),
    ).fetchone()
    assert row is not None
    conn.commit()
    return row[0]


def imports_row(conn: psycopg.Connection, import_id: uuid.UUID) -> dict[str, Any]:
    cur = conn.execute("select * from imports where id = %s", (import_id,))
    names = [c.name for c in cur.description or []]
    row = cur.fetchone()
    assert row is not None
    return dict(zip(names, row, strict=True))


def test_web_upload_is_processed_and_then_deleted(
    conn: psycopg.Connection, user_id: uuid.UUID, tmp_path: Path
) -> None:
    store = DirStore(tmp_path / "store")
    import_id = new_import(conn, user_id, "spotify")
    minimal = tmp_path / "min.zip"
    write_minimal_zip(find_export_files(spotify_zip(tmp_path)), Source.SPOTIFY, minimal)
    store.upload(minimal, upload_key(import_id))
    conn.execute("update imports set r2_key = %s where id = %s", (upload_key(import_id), import_id))
    conn.commit()

    status = run_import(
        conn,
        import_id,
        None,
        resolver=FakeResolver(),
        user_key=USER_KEY,
        store=store,
        workdir=tmp_path / "work",
    )
    assert status == "done"
    row = imports_row(conn, import_id)
    assert (row["status"], row["total_rows"], row["matched_rows"], row["playable_rows"]) == (
        "done",
        8,
        7,
        7,
    )
    assert row["r2_key"] is None and row["finished_at"] is not None
    assert row["stats"]["progress"] == {"songs_done": 8, "songs_total": 8}
    assert store.list_keys("exports/uploads/") == []
    training_id = conn.execute("select training_id from users where id = %s", (user_id,)).fetchone()
    assert training_id is not None
    user_hash = UserHasher(USER_KEY, 1)(app_user(training_id[0]))[0]
    assert row["plays_r2_key"] == f"exports/plays/{user_hash}/{import_id}.parquet"
    assert store.list_keys(f"exports/sessions/{user_hash}/sessions/")


def test_failed_import_keeps_the_upload_and_shows_an_error(
    conn: psycopg.Connection, user_id: uuid.UUID, tmp_path: Path
) -> None:
    store = DirStore(tmp_path / "store")
    import_id = new_import(conn, user_id, "apple")  # but the upload is Spotify's
    minimal = tmp_path / "min.zip"
    write_minimal_zip(find_export_files(spotify_zip(tmp_path)), Source.SPOTIFY, minimal)
    store.upload(minimal, upload_key(import_id))
    conn.execute("update imports set r2_key = %s where id = %s", (upload_key(import_id), import_id))
    conn.commit()

    status = run_import(
        conn,
        import_id,
        None,
        resolver=FakeResolver(),
        user_key=USER_KEY,
        store=store,
        workdir=tmp_path / "work",
    )
    assert status == "failed"
    row = imports_row(conn, import_id)
    assert row["status"] == "failed"
    assert "No music plays" in row["error"]
    assert store.list_keys("exports/uploads/") == [upload_key(import_id)]


def test_unexpected_errors_are_recorded_generically(
    conn: psycopg.Connection, user_id: uuid.UUID, tmp_path: Path
) -> None:
    class Broken(FakeResolver):
        def resolve(self, artist: str, title: str, duration_ms: int | None = None) -> Any:
            raise RuntimeError("metadata service down: internal detail")

    import_id = new_import(conn, user_id, "spotify")
    status = run_import(
        conn,
        import_id,
        spotify_zip(tmp_path),
        resolver=Broken(),
        user_key=USER_KEY,
        store=DirStore(tmp_path / "store"),
        workdir=tmp_path / "work",
    )
    assert status == "failed"
    error = imports_row(conn, import_id)["error"]
    assert "internal detail" not in error
    assert "Something went wrong" in error


def test_retry_after_the_upload_expired(
    conn: psycopg.Connection, user_id: uuid.UUID, tmp_path: Path
) -> None:
    import_id = new_import(conn, user_id, "spotify")
    conn.execute("update imports set r2_key = %s where id = %s", (upload_key(import_id), import_id))
    conn.commit()  # but nothing is in the store any more
    status = run_import(
        conn,
        import_id,
        None,
        resolver=FakeResolver(),
        user_key=USER_KEY,
        store=DirStore(tmp_path / "store"),
        workdir=tmp_path / "work",
    )
    assert status == "failed"
    assert "no longer available" in imports_row(conn, import_id)["error"]
