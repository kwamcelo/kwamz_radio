"""The owner's playlists → playlists.json, from a made-up export in the documented shape."""

import json
import math
import zipfile
from pathlib import Path
from typing import Any

import pytest

from kwamz_core.personal import PersonalPlaylists
from kwamz_pipeline.personal import PLAYLISTS_FILE, TRACKS_FILE, read_playlists
from kwamz_pipeline.personal.__main__ import main

TRACKS: list[dict[str, Any]] = [
    {"Content Type": "Song", "Track Identifier": 1, "Title": "A",
     "Apple Music Track Identifier": 1001, "Purchased Track Identifier": 9001},
    {"Content Type": "Song", "Track Identifier": 2, "Title": "B",
     "Apple Music Track Identifier": 1002},
    {"Content Type": "Song", "Track Identifier": 3, "Title": "C (bought)",
     "Purchased Track Identifier": 9003},
    {"Content Type": "Song", "Track Identifier": 4, "Title": "D (own file)"},
    {"Content Type": "Music Video", "Track Identifier": 5, "Title": "E",
     "Apple Music Track Identifier": 1005},
    {"Content Type": "Song", "Track Identifier": 6, "Title": "F (matched)",
     "Tag Matched Track Identifier": 7006},
    # One song twice (the single, in no playlist, and the album version), plus a longer
    # mix that is not the same recording.
    {"Content Type": "Song", "Track Identifier": 7, "Title": "Gata Only",
     "Artist": "FloyyMenor & Cris MJ", "Track Duration": 222000,
     "Apple Music Track Identifier": 2007},
    {"Content Type": "Song", "Track Identifier": 8, "Title": "Gata Only",
     "Artist": "FloyyMenor and Cris MJ", "Track Duration": 224500,
     "Apple Music Track Identifier": 2008},
    {"Content Type": "Song", "Track Identifier": 9, "Title": "Gata Only",
     "Artist": "FloyyMenor & Cris MJ", "Track Duration": 260000,
     "Apple Music Track Identifier": 2009},
]  # fmt: skip
PLAYLISTS: list[dict[str, Any]] = [
    {"Container Type": "Playlist", "Container Identifier": 10, "Title": "mine",
     "Playlist Item Identifiers": [1, 2, 1, 4, 5, 8]},
    {"Container Type": "Playlist", "Container Identifier": 11, "Title": "mine too",
     "Playlist Item Identifiers": [2, 3, 6]},
    {"Container Type": "Playlist", "Container Identifier": 12, "Title": "empty"},
    {"Container Type": "Favorites Playlist", "Container Identifier": 2,
     "Playlist Item Identifiers": [1, 3]},
    {"Container Type": "Genius Mix", "Container Identifier": 13,
     "Playlist Item Identifiers": [1, 2, 3]},
    {"Container Type": "Smart Playlist", "Container Identifier": 14},
]  # fmt: skip


def write_export(root: Path, *, zipped_tracks: bool = True) -> Path:
    """`<root>/Apple_Media_Services/Apple Music Activity/` with both files."""
    folder = root / "Apple_Media_Services" / "Apple Music Activity"
    folder.mkdir(parents=True)
    with zipfile.ZipFile(folder / f"{PLAYLISTS_FILE}.zip", "w") as z:
        z.writestr(PLAYLISTS_FILE, json.dumps(PLAYLISTS))
    if zipped_tracks:
        with zipfile.ZipFile(folder / f"{TRACKS_FILE}.zip", "w") as z:
            z.writestr(TRACKS_FILE, json.dumps(TRACKS))
    else:
        (folder / TRACKS_FILE).write_text(json.dumps(TRACKS))
    return root


@pytest.mark.parametrize("zipped_tracks", [True, False])
def test_only_own_playlists_by_apple_id(tmp_path: Path, zipped_tracks: bool) -> None:
    playlists, report = read_playlists(write_export(tmp_path, zipped_tracks=zipped_tracks))

    # Apple Music ID, else the purchased one, else the tag-matched one; no own files,
    # videos or repeats. The single gets its album version's playlists.
    expected = PersonalPlaylists.from_playlists(
        [["1001", "1002", "2008"], ["1002", "9003", "7006"]]
    ).with_same_songs([["2007", "2008"]])
    assert playlists == expected
    assert playlists.songs["2007"] == (0,) and "2009" not in playlists.songs
    assert (report.playlists, report.skipped_playlists) == (2, 4)
    assert (report.entries, report.songs, report.same_songs) == (6, 5, 1)
    assert report.missing_tracks == 2


def test_the_zipped_tracks_win_over_an_older_unzipped_copy(tmp_path: Path) -> None:
    root = write_export(tmp_path)
    folder = root / "Apple_Media_Services" / "Apple Music Activity"
    (folder / TRACKS_FILE).write_text("[]")
    playlists, _ = read_playlists(root)
    assert set(playlists.songs) == {"1001", "1002", "9003", "7006", "2007", "2008"}


def test_cli_writes_the_file_and_reports_counts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "personal"
    main(["playlists", str(write_export(tmp_path / "export")), "--out", str(out)])

    report = json.loads(capsys.readouterr().out)
    assert report["playlists"] == 2 and report["songs"] == 5
    loaded = PersonalPlaylists.load(out)
    w = round(1 / math.log2(4), 9)  # each shares one three-song playlist with 1002
    both = {"1001": w, "2007": w, "2008": w, "9003": w, "7006": w}
    assert loaded.co_occurring("1002") == both
    text = (out / "playlists.json").read_text()
    assert "mine" not in text  # names are never kept


def test_cli_without_an_export_says_what_is_missing(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="Apple Music Library Playlists.json"):
        main(["playlists", str(tmp_path), "--out", str(tmp_path / "out")])
