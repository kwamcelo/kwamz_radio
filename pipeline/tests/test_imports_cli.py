import json
import uuid
from pathlib import Path

import psycopg
import pytest

from kwamz_pipeline.imports.__main__ import USER_KEY_ENV, main
from kwamz_pipeline.testing.exports import USER_KEY, FakeResolver, apple_zip, spotify_zip


@pytest.fixture
def cli_env(db_url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv(USER_KEY_ENV, USER_KEY.decode())


@pytest.fixture
def user_id(conn: psycopg.Connection) -> uuid.UUID:
    uid = uuid.uuid4()
    conn.execute("insert into auth.users (id) values (%s)", (uid,))
    conn.execute("insert into users (id) values (%s)", (uid,))
    conn.commit()
    return uid


def summaries(out: str) -> list[dict[str, object]]:
    decoder, rest, found = json.JSONDecoder(), out.strip(), []
    while rest:
        obj, end = decoder.raw_decode(rest)
        found.append(obj)
        rest = rest[end:].strip()
    return found


def test_run_imports_both_exports_from_one_folder(
    cli_env: None,
    user_id: uuid.UUID,
    tmp_path: Path,
    conn: psycopg.Connection,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exports = tmp_path / "exports"
    exports.mkdir()
    spotify_zip(exports)
    apple_zip(exports)
    out = tmp_path / "out"
    main(
        ["run", str(exports), "--user", str(user_id), "--no-upload", "--out", str(out)],
        resolver=FakeResolver(),
    )
    results = summaries(capsys.readouterr().out)
    assert [(r["source"], r["status"], r["summary"]) for r in results] == [
        ("spotify", "done", "8 plays, 88% matched, 88% playable"),
        ("apple", "done", "6 plays, 100% matched, 83% playable"),
    ]
    rows = conn.execute(
        "select source, consent_at is not null from imports where user_id = %s order by source",
        (user_id,),
    ).fetchall()
    assert rows == [("spotify", True), ("apple", True)]  # enum order
    assert list((out / "exports" / "sessions").iterdir())


def test_run_needs_an_existing_user(cli_env: None, tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="no app user"):
        main(
            ["run", str(spotify_zip(tmp_path)), "--user", str(uuid.uuid4()), "--no-upload"],
            resolver=FakeResolver(),
        )


def test_run_rejects_a_folder_without_history(
    cli_env: None, user_id: uuid.UUID, tmp_path: Path
) -> None:
    with pytest.raises(SystemExit, match="no Spotify or Apple"):
        main(["run", str(tmp_path), "--user", str(user_id), "--no-upload"], resolver=FakeResolver())
