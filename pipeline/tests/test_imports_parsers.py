import zipfile
from pathlib import Path

import pytest

from kwamz_pipeline.imports.apple import AppleStats, parse_apple
from kwamz_pipeline.imports.archive import ExportError, find_export_files, write_minimal_zip
from kwamz_pipeline.imports.plays import EndReason, Play, Source, parse_utc_ms
from kwamz_pipeline.imports.spotify import SpotifyStats, parse_spotify
from kwamz_pipeline.testing.exports import APPLE_DIR, SPOTIFY_DIR, apple_zip, spotify_zip

USER = "kwamz:test"


def by_title(plays: list[Play]) -> dict[str, Play]:
    return {p.title: p for p in plays}


# --- archive -------------------------------------------------------------------


def test_finds_spotify_audio_history_in_the_zip(tmp_path: Path) -> None:
    found = find_export_files(spotify_zip(tmp_path))
    assert found.sources == [Source.SPOTIFY]
    names = [name for name, _ in found.files[Source.SPOTIFY]]
    assert sorted(names) == [
        "Spotify Extended Streaming History/Streaming_History_Audio_2023-2024_1.json",
        "Spotify Extended Streaming History/Streaming_History_Audio_2023_0.json",
    ]  # video history and the PDF are ignored


def test_finds_apple_play_activity_inside_the_nested_zip(tmp_path: Path) -> None:
    found = find_export_files(apple_zip(tmp_path))
    assert found.sources == [Source.APPLE]
    [(name, _)] = found.files[Source.APPLE]
    assert name.endswith(
        "Apple_Media_Services.zip/Apple Music Activity/Apple Music Play Activity.csv"
    )


def test_finds_files_in_a_folder_or_a_single_file() -> None:
    assert find_export_files(SPOTIFY_DIR).sources == [Source.SPOTIFY]
    csv = next(APPLE_DIR.rglob("*.csv"))
    assert find_export_files(csv).sources == [Source.APPLE]


def test_minimal_zip_keeps_only_history_files(tmp_path: Path) -> None:
    found = find_export_files(apple_zip(tmp_path))
    out = tmp_path / "min.zip"
    write_minimal_zip(found, Source.APPLE, out)
    with zipfile.ZipFile(out) as z:
        assert len(z.namelist()) == 1
    again = find_export_files(out)
    assert again.contents(Source.APPLE) == found.contents(Source.APPLE)


def test_not_a_zip_is_an_export_error(tmp_path: Path) -> None:
    bad = tmp_path / "notes.zip"
    bad.write_text("hello")
    with pytest.raises(ExportError):
        find_export_files(bad)


def test_zip_without_history_finds_nothing(tmp_path: Path) -> None:
    path = tmp_path / "other.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("Userdata.json", "{}")
        z.writestr("__MACOSX/._Streaming_History_Audio_2023_0.json", "junk")
    assert find_export_files(path).sources == []


# --- Spotify -------------------------------------------------------------------


def spotify_plays(stats: SpotifyStats | None = None) -> list[Play]:
    found = find_export_files(SPOTIFY_DIR)
    return list(parse_spotify(found.contents(Source.SPOTIFY), USER, stats))


def test_spotify_counts() -> None:
    stats = SpotifyStats()
    plays = spotify_plays(stats)
    assert len(plays) == 8
    assert (stats.files, stats.rows, stats.plays) == (2, 12, 8)
    assert (stats.not_music, stats.incognito, stats.unusable) == (2, 1, 1)
    titles = {p.title for p in plays}
    assert "D.A.N.C.E." not in titles  # incognito
    assert "Broken Row" not in titles  # bad timestamp


def test_spotify_play_fields() -> None:
    plays = by_title(spotify_plays())
    city = plays["Midnight City"]
    assert city.user == USER
    assert (city.artist, city.album, city.source) == ("M83", "Hurry Up, We're Dreaming", "spotify")
    # `ts` in the export is the end of the play; ours is the start.
    assert city.ts == parse_utc_ms("2023-05-01T18:04:05Z") - 243000
    assert (city.ms_played, city.end_reason, city.skipped) == (243000, "trackdone", False)
    assert city.start_reason == "clickrow"
    assert city.duration_ms is None  # Spotify doesn't say how long a track is

    skip = plays["1901"]
    assert (skip.end_reason, skip.skipped) == (EndReason.FWDBTN, True)
    # skipped: null falls back to the end reason.
    assert (plays["The Less I Know The Better"].skipped, plays["Lisztomania"].skipped) == (
        False,
        True,
    )
    assert plays["Let It Happen"].end_reason == EndReason.ENDPLAY  # unexpected-exit
    assert plays["Lisztomania"].ms_played == 0


def test_spotify_rejects_a_non_array_file() -> None:
    with pytest.raises(ValueError):
        list(parse_spotify([b'{"not": "a list"}'], USER))


# --- Apple ---------------------------------------------------------------------


def apple_plays(stats: AppleStats | None = None) -> list[Play]:
    return list(parse_apple([next(APPLE_DIR.rglob("*.csv")).read_bytes()], USER, stats))


def test_apple_counts() -> None:
    stats = AppleStats()
    plays = apple_plays(stats)
    assert [p.title for p in plays] == [
        "Midnight City",
        "Digital Love",
        "Dancing On My Own",
        "Call Your Girlfriend",
        "Hang With Me",
        "Indestructible",
    ]
    assert (stats.rows, stats.plays, stats.not_plays, stats.not_music) == (12, 6, 2, 2)
    assert (stats.unusable, stats.merged_segments) == (1, 1)


def test_apple_play_fields_and_end_reasons() -> None:
    plays = by_title(apple_plays())
    city = plays["Midnight City"]
    assert (city.artist, city.source, city.duration_ms) == ("M83", "apple", 243960)
    assert city.ts == parse_utc_ms("2023-05-01T18:01:00.000Z")
    assert (city.end_reason, city.skipped, city.start_reason) == ("trackdone", False, "unknown")
    assert (plays["Call Your Girlfriend"].end_reason, plays["Call Your Girlfriend"].skipped) == (
        EndReason.FWDBTN,
        True,
    )
    assert plays["Indestructible"].end_reason == EndReason.CLICKROW


def test_apple_paused_and_resumed_segments_become_one_play() -> None:
    dancing = by_title(apple_plays())["Dancing On My Own"]
    assert dancing.ts == parse_utc_ms("2023-06-10T12:00:00Z")
    assert dancing.ms_played == 280000
    assert dancing.end_reason == EndReason.TRACKDONE


NEWER_HEADER = (
    "Container Artist Name,Song Name,Album Name,Event Start Timestamp,Event End Timestamp,"
    "Event Type,Play Duration Milliseconds,Media Duration In Milliseconds,End Reason Type\n"
)


def test_apple_reads_renamed_columns() -> None:
    csv = NEWER_HEADER + (
        "Robyn,Hang With Me,Body Talk,,2023-06-10T12:12:24Z,PLAY_END,259000,259000,"
        "TRACK_SKIPPED_BACKWARDS\n"
    )
    [play] = parse_apple([csv.encode()], USER)
    assert (play.artist, play.title, play.album) == ("Robyn", "Hang With Me", "Body Talk")
    # No start timestamp: derived from the end and the play length.
    assert play.ts == parse_utc_ms("2023-06-10T12:12:24Z") - 259000
    assert (play.end_reason, play.skipped) == (EndReason.BACKBTN, True)


def test_apple_without_an_artist_column_is_rejected() -> None:
    with pytest.raises(ValueError, match="artist"):
        list(parse_apple([b"Song Name,Event Start Timestamp\nA,2023-01-01T00:00:00Z\n"], USER))


def test_apple_scrub_without_continuation_stays_a_play() -> None:
    csv = NEWER_HEADER + (
        "Robyn,Hang With Me,,2023-06-10T12:00:00Z,,PLAY_END,60000,259000,SCRUB_BEGIN\n"
        "Robyn,Indestructible,,2023-06-10T12:01:00Z,,PLAY_END,60000,215000,"
        "NATURAL_END_OF_TRACK\n"
    )
    plays = list(parse_apple([csv.encode()], USER))
    assert [(p.title, p.end_reason) for p in plays] == [
        ("Hang With Me", EndReason.UNKNOWN),
        ("Indestructible", EndReason.TRACKDONE),
    ]
