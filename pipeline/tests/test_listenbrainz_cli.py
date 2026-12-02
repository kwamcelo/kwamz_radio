import json
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pytest

from kwamz_pipeline.listenbrainz.__main__ import (
    FORMAT_ERROR_EXIT,
    USER_KEY_ENV,
    default_window,
    main,
)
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
            "--min-kept",
            "0.4",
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


def test_default_window_keeps_every_listen_up_to_today() -> None:
    window = default_window(date(2026, 11, 28))
    assert window.start == datetime(2002, 1, 1, tzinfo=UTC)
    assert window.end == datetime(2026, 11, 28, tzinfo=UTC)


def test_spark_command_processes_every_piece_then_totals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from kwamz_pipeline.listenbrainz import spark
    from kwamz_pipeline.net import make_client
    from kwamz_pipeline.testing.spark_dump import fixture_pieces, spark_tar

    archive = spark_tar(fixture_pieces())
    url = "https://example.org/listenbrainz-spark-dump-1-20240701-000000-full.tar"

    def handler(request: httpx.Request) -> httpx.Response:
        start, end = request.headers["Range"].removeprefix("bytes=").split("-")
        if int(start) >= len(archive):
            return httpx.Response(416)
        return httpx.Response(206, content=archive[int(start) : int(end) + 1])

    monkeypatch.setattr(
        "kwamz_pipeline.net.make_client",
        lambda timeout=30.0: make_client(transport=httpx.MockTransport(handler)),
    )
    monkeypatch.setattr("shutil.which", lambda _name: None)  # httpx, not curl: no network
    monkeypatch.setenv(USER_KEY_ENV, USER_KEY.decode())
    out = tmp_path / "spark"
    args = ["--url", url, "--out", str(out), "--start", "2024-01-01", "--end", "2024-07-01"]

    first_out = tmp_path / "first"
    main(["spark", *args, "--no-upload", "--pieces", "1", "--out", str(first_out)])
    capsys.readouterr()
    main(["spark", *args, "--no-upload", "--pieces", "1"])
    first = capsys.readouterr().out
    assert '"pieces_done": 1' in first
    assert not (out / "report.json").exists()

    main(["spark", *args, "--no-upload"])
    progress, totals_and_compact = capsys.readouterr().out.split("\n", 1)
    assert json.loads(progress)["pieces_done"] == 3
    totals = json.JSONDecoder().raw_decode(totals_and_compact)[0]
    compact = json.loads(totals_and_compact[totals_and_compact.index("}\n{") + 2 :])
    assert (totals["pieces_done"], totals["listens_kept"]) == (3, 12)
    assert (compact["listens"], compact["sessions"], compact["r2_prefix"]) == (12, 4, None)
    assert (out / "compact" / "recordings.parquet").exists()
    assert sorted(spark.done_pieces(out)) == [0, 1, 2]

    main(["spark-finalize", "--out", str(out)])
    assert json.loads(capsys.readouterr().out)["sessions"] == 4

    main(["spark-compact", "--out", str(out), "--no-upload"])
    assert json.loads(capsys.readouterr().out)["recordings"] == 9

    with pytest.raises(SystemExit, match="1/3 pieces done"):  # never upload a partial copy
        main(["spark-compact", "--out", str(first_out)])

    archive = b"not a tar".ljust(4096, b"\0")  # e.g. the mirror now serves something else
    with pytest.raises(SystemExit) as stopped:
        main(["spark", *args, "--no-upload", "--out", str(tmp_path / "other")])
    assert stopped.value.code == FORMAT_ERROR_EXIT
