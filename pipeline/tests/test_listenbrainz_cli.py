import json
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from kwamz_pipeline.listenbrainz.__main__ import USER_KEY_ENV, default_window, main
from kwamz_pipeline.testing.listenbrainz_dump import DUMP_ROOT, USER_KEY


def test_sessions_command_on_fixture_dump(
    fixture_dump: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv(USER_KEY_ENV, USER_KEY.decode())
    out = tmp_path / "out"
    main(
        [
            "sessions",
            str(fixture_dump),
            "--out",
            str(out),
            "--start",
            "2024-01-01",
            "--end",
            "2024-07-01",
            "--buckets",
            "4",
            "--no-upload",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert (report["listens_kept"], report["users"], report["sessions"]) == (9, 2, 3)
    assert report["unique_recordings"] == 6
    assert report["r2_prefix"] is None
    assert (out / DUMP_ROOT / "report.json").exists()
    assert not fixture_dump.exists()


def test_sessions_command_needs_the_hash_key(
    fixture_dump: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(USER_KEY_ENV, raising=False)
    with pytest.raises(SystemExit):
        main(["sessions", str(fixture_dump), "--out", str(tmp_path), "--no-upload"])
    assert fixture_dump.exists()


def test_default_window_is_last_three_years() -> None:
    window = default_window(date(2026, 11, 28))
    assert window.start == datetime(2023, 11, 28, tzinfo=UTC)
    assert window.end == datetime(2026, 11, 28, tzinfo=UTC)
    assert default_window(date(2028, 2, 29)).start == datetime(2025, 2, 28, tzinfo=UTC)
