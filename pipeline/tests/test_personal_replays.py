"""The owner's daily play history → replays.json, from a made-up export in the documented
shape."""

import csv
import io
import json
import zipfile
from datetime import date, timedelta
from pathlib import Path

import pytest

from kwamz_core.replays import ReplayedSong, Replays
from kwamz_pipeline.personal import TRACKS_FILE
from kwamz_pipeline.personal.__main__ import main
from kwamz_pipeline.personal.replays import DAILY_TRACKS_FILE, read_replays

HEADER = [
    "Country", "Track Identifier", "Media type", "Date Played", "Hours",
    "Play Duration Milliseconds", "End Reason Type", "Source Type", "Play Count",
    "Skip Count", "Ignore For Recommendations", "Track Reference", "Track Description",
]  # fmt: skip
START = date(2024, 3, 1)
NATURAL = "NATURAL_END_OF_TRACK"


def row(
    apple_id: str,
    description: str,
    day: int,
    reason: str = NATURAL,
    plays: int = 1,
    media: str = "AUDIO",
) -> list[str]:
    played = (START + timedelta(days=day)).strftime("%Y%m%d")
    return [
        "Canada", apple_id, media, played, "20", "200000", reason, "IPHONE", str(plays), "0",
        "", apple_id, description,
    ]  # fmt: skip


def days(
    apple_id: str,
    description: str,
    count: int,
    reason: str = NATURAL,
    plays: int = 1,
    media: str = "AUDIO",
) -> list[list[str]]:
    return [row(apple_id, description, d, reason, plays, media) for d in range(count)]


ROWS = [
    *days("101", "Artist A - Often", 5),  # five days: in
    row("102", "Artist B - Loop", 0, plays=30),  # one long loop: out
    *days("103", "Artist C - Four Days", 4, plays=3),  # 12 plays on four days: out
    # The single on three days, the album version (another ID) on two more: in.
    *days("401", "Artist D - Album Cut", 3),
    *[row("402", "ARTIST D - album cut", 10 + d) for d in range(2)],
    # Five days, each ending in a skip; five days of the video: never counted.
    *days("105", "Artist E - Skipped", 5, reason="TRACK_SKIPPED_FORWARDS"),
    *days("106", "Artist E - Video", 5, media="VIDEO"),
    # " - " in the title: the artist is what comes first.
    *days("107", "Artist F - Song - Remix", 5),
]

TRACKS = [
    {"Content Type": "Song", "Track Identifier": 1, "Title": "Often", "Artist": "Artist A",
     "Apple Music Track Identifier": 9101},
    {"Content Type": "Song", "Track Identifier": 2, "Title": "Album Cut", "Artist": "Artist D",
     "Apple Music Track Identifier": 401},
]  # fmt: skip


def write_export(root: Path, rows: list[list[str]] = ROWS, zipped: bool = False) -> Path:
    folder = root / "Apple_Media_Services" / "Apple Music Activity"
    folder.mkdir(parents=True)
    text = io.StringIO()
    csv.writer(text).writerows([HEADER, *rows])
    if zipped:
        with zipfile.ZipFile(folder / f"{DAILY_TRACKS_FILE}.zip", "w") as z:
            z.writestr(DAILY_TRACKS_FILE, text.getvalue())
    else:
        (folder / DAILY_TRACKS_FILE).write_text(text.getvalue())
    (folder / TRACKS_FILE).write_text(json.dumps(TRACKS))
    return root


@pytest.mark.parametrize("zipped", [False, True])
def test_songs_played_to_the_end_on_five_days_count(tmp_path: Path, zipped: bool) -> None:
    replays, report = read_replays(write_export(tmp_path, zipped=zipped))

    assert replays == Replays(
        (
            ReplayedSong("Album Cut", "Artist D", ("401", "402"), full_plays=5, days=5),
            ReplayedSong("Often", "Artist A", ("101", "9101"), full_plays=5, days=5),
            ReplayedSong("Song - Remix", "Artist F", ("107",), full_plays=5, days=5),
        ),
        min_days=5,
    )
    assert (report.replayed, report.in_library) == (3, 2)
    assert report.songs == 5  # every song with a day to the end: not Skipped or Video
    assert report.days_played == len(ROWS) - 5  # no video
    assert report.days_to_the_end == len(ROWS) - 10


def test_a_loop_counts_once_per_day(tmp_path: Path) -> None:
    replays, _ = read_replays(write_export(tmp_path), min_days=1)
    by_title = {s.title: s for s in replays.songs}
    assert (by_title["Loop"].full_plays, by_title["Loop"].days) == (30, 1)
    four = by_title["Four Days"]
    assert (four.full_plays, four.days) == (12, 4)
    assert "Skipped" not in by_title and "Video" not in by_title


def test_cli_writes_the_file_and_reports_counts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "personal"
    main(["replays", str(write_export(tmp_path / "export")), "--out", str(out)])

    report = json.loads(capsys.readouterr().out)
    assert report["replayed"] == 3
    loaded = Replays.load(out)
    assert [s.title for s in loaded.songs] == ["Album Cut", "Often", "Song - Remix"]
    assert "Canada" not in (out / "replays.json").read_text()


def test_cli_without_an_export_says_what_is_missing(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="Apple Music Library Tracks.json"):
        main(["replays", str(tmp_path), "--out", str(tmp_path / "out")])
    write_export(tmp_path / "e")
    (next((tmp_path / "e").rglob(DAILY_TRACKS_FILE))).write_text("Country,Hours\n")
    with pytest.raises(SystemExit, match="no Track Identifier"):
        main(["replays", str(tmp_path / "e"), "--out", str(tmp_path / "out")])


def test_odd_rows(tmp_path: Path) -> None:
    bad_count = row("301", "Artist G - Bad Count", 4)
    bad_count[8] = "2.5"
    rows = [
        # Day 0 has a skip row and a natural-end row: the day counts (any row ended
        # naturally). Day 1 is listed twice: one day, both play counts.
        row("201", "Artist F - Mixed", 0, "TRACK_SKIPPED_FORWARDS"),
        row("201", "Artist F - Mixed", 0),
        row("201", "Artist F - Mixed", 1, plays=2),
        row("201", "Artist F - Mixed", 1, plays=2),
        row("201", "Artist F - Mixed", 2),
        # No " - ": can't be named, skipped.
        *days("202", "No Separator", 3),
        # A play count that isn't a whole number: that row is skipped, not a crash.
        *[row("301", "Artist G - Bad Count", d) for d in range(4)],
        bad_count,
    ]
    replays, report = read_replays(write_export(tmp_path, rows), min_days=1)

    by_title = {s.title: s for s in replays.songs}
    assert set(by_title) == {"Mixed", "Bad Count"}
    assert (by_title["Mixed"].days, by_title["Mixed"].full_plays) == (3, 6)
    assert (by_title["Bad Count"].days, by_title["Bad Count"].full_plays) == (4, 4)
    assert report.days_to_the_end == 8
