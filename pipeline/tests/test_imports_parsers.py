import json
import uuid
import zipfile
from pathlib import Path

import pytest

from kwamz_pipeline.imports.apple import PLAY_ACTIVITY_FILE, AppleStats, parse_apple
from kwamz_pipeline.imports.archive import ExportError, find_export_files, write_minimal_zip
from kwamz_pipeline.imports.job import parse_export, process_export
from kwamz_pipeline.imports.plays import EndReason, Play, Source, parse_utc_ms
from kwamz_pipeline.imports.spotify import SpotifyStats, parse_spotify
from kwamz_pipeline.r2 import DirStore
from kwamz_pipeline.testing.exports import (
    APPLE_DIR,
    SPOTIFY_DIR,
    USER_KEY,
    FakeResolver,
    apple_zip,
    spotify_zip,
)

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
        assert len(z.namelist()) == 2  # Play Activity and Daily Tracks
    again = find_export_files(out)
    assert parse_export(again, Source.APPLE, USER) == parse_export(found, Source.APPLE, USER)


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
    activity = next(APPLE_DIR.rglob(PLAY_ACTIVITY_FILE))
    return list(parse_apple([activity.read_bytes()], USER, stats))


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


# --- Apple: plays without an artist column ---------------------------------------
# Recent exports leave the artist out of Play Activity. It comes from the row's
# "Track Description" ("Artist - Title") when there is one, or else from the Daily
# Tracks file. All names below are made up.

DESCRIPTION_HEADER = (
    "Track Description,Event Start Timestamp,Event Type,Play Duration Milliseconds,"
    "End Reason Type\n"
)


def test_apple_artist_and_title_from_the_track_description() -> None:
    csv = DESCRIPTION_HEADER + (
        "Pale Fern - Slow Water,2023-06-10T12:00:00Z,PLAY_END,200000,NATURAL_END_OF_TRACK\n"
    )
    [play] = parse_apple([csv.encode()], USER)
    assert (play.artist, play.title) == ("Pale Fern", "Slow Water")


def test_apple_empty_artist_column_falls_back_to_the_description() -> None:
    csv = (
        "Artist Name,Song Name,Track Description,Event Start Timestamp,"
        "Play Duration Milliseconds\n"
        "Robyn,Hang With Me,Robyn - Hang With Me,2023-06-10T12:00:00Z,200000\n"
        ",Slow Water,Pale Fern - Slow Water,2023-06-10T13:00:00Z,200000\n"
    )
    plays = list(parse_apple([csv.encode()], USER))
    assert [(p.artist, p.title) for p in plays] == [
        ("Robyn", "Hang With Me"),
        ("Pale Fern", "Slow Water"),
    ]


def test_apple_row_with_an_empty_description_is_unusable() -> None:
    stats = AppleStats()
    csv = DESCRIPTION_HEADER + ",2023-06-10T12:00:00Z,PLAY_END,200000,NATURAL_END_OF_TRACK\n"
    assert list(parse_apple([csv.encode()], USER, stats)) == []
    assert (stats.rows, stats.unusable) == (1, 1)


# Shaped like a recent Play Activity file: the artist column is there but empty.
NO_ARTIST_HEADER = (
    "Container Artist Name,Song Name,Event Start Timestamp,Event Type,"
    "Play Duration Milliseconds,UTC Offset In Seconds\n"
)
DAILY_HEADER = "Track Identifier,Media type,Date Played,End Reason Type,Track Description\n"


def no_artist_row(title: str, start: str) -> str:
    return f",{title},{start},PLAY_END,200000,-28800\n"


def test_apple_artist_from_daily_tracks_around_the_play_day() -> None:
    # Two artists have a song called "Intro"; only one has it within a day of the play.
    daily = DAILY_HEADER + (
        "1,AUDIO,20230610,NATURAL_END_OF_TRACK,Pale Fern - Intro\n"
        "2,AUDIO,20230620,NATURAL_END_OF_TRACK,Glass Owl - Intro\n"
    )
    csv = NO_ARTIST_HEADER + no_artist_row("Intro", "2023-06-10T23:30:00Z")
    [play] = parse_apple([csv.encode()], USER, daily_tracks=[daily.encode()])
    assert (play.artist, play.title) == ("Pale Fern", "Intro")


def test_apple_play_just_after_midnight_utc_matches_the_day_before() -> None:
    # Daily Tracks dates rows by the UTC day; a play just after midnight may be filed
    # under the day before, so the day before and after count too.
    daily = DAILY_HEADER + (
        "1,AUDIO,20230610,NATURAL_END_OF_TRACK,Pale Fern - Intro\n"
        "2,AUDIO,20230620,NATURAL_END_OF_TRACK,Glass Owl - Intro\n"
    )
    csv = NO_ARTIST_HEADER + no_artist_row("Intro", "2023-06-11T00:05:00Z")
    [play] = parse_apple([csv.encode()], USER, daily_tracks=[daily.encode()])
    assert play.artist == "Pale Fern"


def test_apple_two_artists_around_the_play_day_is_ambiguous() -> None:
    # Two artists with the same title on the play's day (or the day next to it): no
    # guess, and no fall back to the title alone.
    stats = AppleStats()
    for other_day in ("20230610", "20230611"):
        daily = DAILY_HEADER + (
            "1,AUDIO,20230610,NATURAL_END_OF_TRACK,Pale Fern - Intro\n"
            f"2,AUDIO,{other_day},NATURAL_END_OF_TRACK,Glass Owl - Intro\n"
        )
        csv = NO_ARTIST_HEADER + no_artist_row("Intro", "2023-06-10T12:00:00Z")
        assert list(parse_apple([csv.encode()], USER, stats, daily_tracks=[daily.encode()])) == []
    assert (stats.ambiguous_artist, stats.no_artist_found) == (2, 0)


def test_apple_titles_match_without_accents() -> None:
    daily = DAILY_HEADER + "1,AUDIO,20230101,NATURAL_END_OF_TRACK,Pale Fern - Café\n"
    csv = NO_ARTIST_HEADER + no_artist_row("Cafe", "2023-06-10T12:00:00Z")
    [play] = parse_apple([csv.encode()], USER, daily_tracks=[daily.encode()])
    assert (play.artist, play.title) == ("Pale Fern", "Cafe")


def test_apple_description_without_a_separator_leaves_the_artist_to_daily_tracks() -> None:
    header = "Song Name,Track Description,Event Start Timestamp,Play Duration Milliseconds\n"
    csv = header + "Slow Water,Slow Water,2023-06-10T12:00:00Z,200000\n"
    daily = DAILY_HEADER + "1,AUDIO,20230610,NATURAL_END_OF_TRACK,Pale Fern - Slow Water\n"
    [play] = parse_apple([csv.encode()], USER, daily_tracks=[daily.encode()])
    assert (play.artist, play.title) == ("Pale Fern", "Slow Water")
    stats = AppleStats()
    assert list(parse_apple([csv.encode()], USER, stats)) == []
    assert (stats.no_artist_found, stats.unusable) == (1, 0)


@pytest.mark.parametrize(
    ("header", "daily"),
    [
        ("Artist Name,Event Start Timestamp\n", [DAILY_HEADER.encode()]),  # no song name
        ("Song Name,Event Start Timestamp\n", []),  # no artist from anywhere
    ],
)
def test_apple_without_a_song_name_or_artist_source_is_rejected(
    header: str, daily: list[bytes]
) -> None:
    with pytest.raises(ValueError, match="artist or song name"):
        list(parse_apple([header.encode()], USER, daily_tracks=daily))


def test_apple_song_name_column_with_daily_tracks_is_accepted() -> None:
    header = "Song Name,Event Start Timestamp\n"
    assert list(parse_apple([header.encode()], USER, daily_tracks=[DAILY_HEADER.encode()])) == []


def test_apple_artist_from_daily_tracks_by_title_alone() -> None:
    # Not in Daily Tracks that day, but only one artist has a song with that title.
    # Titles are compared normalised (case, punctuation, "feat." credits).
    daily = DAILY_HEADER + "1,AUDIO,20230101,TRACK_SKIPPED_FORWARDS,Pale Fern - Slow water!\n"
    csv = NO_ARTIST_HEADER + no_artist_row("Slow Water (feat. Glass Owl)", "2023-06-10T12:00:00Z")
    [play] = parse_apple([csv.encode()], USER, daily_tracks=[daily.encode()])
    assert (play.artist, play.title) == ("Pale Fern", "Slow Water (feat. Glass Owl)")


def test_apple_ambiguous_and_missing_artists_are_counted() -> None:
    daily = DAILY_HEADER + (
        "1,AUDIO,20230101,NATURAL_END_OF_TRACK,Pale Fern - Intro\n"
        "2,AUDIO,20230102,NATURAL_END_OF_TRACK,Glass Owl - Intro\n"
        "3,VIDEO,20230610,NATURAL_END_OF_TRACK,Glass Owl - Live Video\n"
    )
    csv = NO_ARTIST_HEADER + (
        no_artist_row("Intro", "2023-06-10T12:00:00Z")  # two artists, neither that day
        + no_artist_row("Never Logged", "2023-06-10T13:00:00Z")
        + no_artist_row("Live Video", "2023-06-10T14:00:00Z")  # music videos don't count
    )
    stats = AppleStats()
    assert list(parse_apple([csv.encode()], USER, stats, daily_tracks=[daily.encode()])) == []
    assert (stats.rows, stats.ambiguous_artist, stats.no_artist_found) == (3, 1, 2)
    assert stats.unusable == 0


def test_apple_artist_column_wins_over_daily_tracks() -> None:
    daily = DAILY_HEADER + "1,AUDIO,20230610,NATURAL_END_OF_TRACK,Pale Fern - Intro\n"
    csv = NO_ARTIST_HEADER + "Glass Owl,Intro,2023-06-10T12:00:00Z,PLAY_END,200000,0\n"
    [play] = parse_apple([csv.encode()], USER, daily_tracks=[daily.encode()])
    assert play.artist == "Glass Owl"


def test_apple_without_daily_tracks_still_imports_what_it_can() -> None:
    csv = NO_ARTIST_HEADER + no_artist_row("Intro", "2023-06-10T12:00:00Z")
    stats = AppleStats()
    assert list(parse_apple([csv.encode()], USER, stats)) == []
    assert (stats.no_artist_found, stats.unusable) == (1, 0)


def test_daily_tracks_are_kept_with_the_play_activity(tmp_path: Path) -> None:
    found = find_export_files(apple_zip(tmp_path))
    assert found.sources == [Source.APPLE]
    [(name, _)] = found.apple_daily_tracks
    assert name.endswith("Apple Music Activity/Apple Music - Play History Daily Tracks.csv")
    out = tmp_path / "min.zip"
    write_minimal_zip(found, Source.APPLE, out)
    again = find_export_files(out)
    assert [name for name, _ in again.apple_daily_tracks] == [name]


def test_mac_copies_of_daily_tracks_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "export.zip"
    activity = next(APPLE_DIR.rglob(PLAY_ACTIVITY_FILE)).read_bytes()
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"Apple Music Activity/{PLAY_ACTIVITY_FILE}", activity)
        z.writestr("Apple Music Activity/Apple Music - Play History Daily Tracks.csv", "a")
        z.writestr("Apple Music Activity/._Apple Music - Play History Daily Tracks.csv", "b")
        z.writestr("__MACOSX/Apple Music Activity/Apple Music - Play History Daily Tracks.csv", "c")
    found = find_export_files(path)
    assert [name for name, _ in found.apple_daily_tracks] == [
        "Apple Music Activity/Apple Music - Play History Daily Tracks.csv"
    ]


def test_minimal_zip_keeps_only_the_columns_the_parser_reads(tmp_path: Path) -> None:
    activity = (
        "Apple ID Number,Client IP Address,Device Identifier,Song Name,Container Artist Name,"
        "Event Start Timestamp,Event Type,Play Duration Milliseconds\n"
        "123456,10.0.0.1,DEVICE-1,Intro,,2023-06-10T12:00:00Z,PLAY_END,200000\n"
    )
    daily = (
        "Country,Track Identifier,Hours,Media type,Date Played,End Reason Type,"
        "Track Description\n"
        "XX,1,12,AUDIO,20230610,NATURAL_END_OF_TRACK,Pale Fern - Intro\n"
    )
    folder = tmp_path / "export"
    folder.mkdir()
    (folder / PLAY_ACTIVITY_FILE).write_text(activity)
    (folder / "Apple Music - Play History Daily Tracks.csv").write_text(daily)
    found = find_export_files(folder)
    out = tmp_path / "min.zip"
    write_minimal_zip(found, Source.APPLE, out)
    with zipfile.ZipFile(out) as z:
        kept = {name: z.read(name).decode() for name in z.namelist()}
    headers = {name: text.splitlines()[0].split(",") for name, text in kept.items()}
    assert headers == {
        PLAY_ACTIVITY_FILE: [
            "Song Name",
            "Container Artist Name",
            "Event Start Timestamp",
            "Event Type",
            "Play Duration Milliseconds",
        ],
        "Apple Music - Play History Daily Tracks.csv": [
            "Media type",
            "Date Played",
            "Track Description",
        ],
    }
    text = "".join(kept.values())
    assert "10.0.0.1" not in text and "DEVICE-1" not in text and "123456" not in text
    plays, _ = parse_export(find_export_files(out), Source.APPLE, USER)
    assert [(p.artist, p.title) for p in plays] == [("Pale Fern", "Intro")]


def test_minimal_zip_keeps_only_the_spotify_fields_the_parser_reads(tmp_path: Path) -> None:
    found = find_export_files(SPOTIFY_DIR)
    out = tmp_path / "min.zip"
    write_minimal_zip(found, Source.SPOTIFY, out)
    again = find_export_files(out)
    for content in again.contents(Source.SPOTIFY):
        for row in json.loads(content):
            assert not {"ip_addr", "username", "spotify_track_uri", "platform"} & set(row)
    assert list(parse_spotify(again.contents(Source.SPOTIFY), USER)) == list(
        parse_spotify(found.contents(Source.SPOTIFY), USER)
    )


def test_daily_tracks_alone_are_not_an_apple_history(tmp_path: Path) -> None:
    path = tmp_path / "other.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("Apple Music - Play History Daily Tracks.csv", DAILY_HEADER)
    assert find_export_files(path).sources == []


def test_parse_export_fills_artists_from_daily_tracks(tmp_path: Path) -> None:
    folder = tmp_path / "Apple Music Activity"
    folder.mkdir()
    (folder / "Apple Music Play Activity.csv").write_text(
        NO_ARTIST_HEADER + no_artist_row("Intro", "2023-06-10T12:00:00Z")
    )
    (folder / "Apple Music - Play History Daily Tracks.csv").write_text(
        DAILY_HEADER + "1,AUDIO,20230610,NATURAL_END_OF_TRACK,Pale Fern - Intro\n"
    )
    plays, stats = parse_export(find_export_files(tmp_path), Source.APPLE, USER)
    assert [(p.artist, p.title) for p in plays] == [("Pale Fern", "Intro")]
    assert (stats["plays"], stats["ambiguous_artist"], stats["no_artist_found"]) == (1, 0, 0)


def test_undecodable_daily_tracks_are_skipped_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    folder = tmp_path / "export"
    folder.mkdir()
    (folder / PLAY_ACTIVITY_FILE).write_text(
        NO_ARTIST_HEADER + no_artist_row("Intro", "2023-06-10T12:00:00Z")
    )
    (folder / "Apple Music - Play History Daily Tracks.csv").write_bytes(b"\xff\xfe\x00bad")
    plays, stats = parse_export(find_export_files(folder), Source.APPLE, USER)
    assert plays == [] and stats["no_artist_found"] == 1
    assert "Apple Music - Play History Daily Tracks.csv" in caplog.text


def test_no_artists_says_to_include_daily_tracks(tmp_path: Path) -> None:
    folder = tmp_path / "export"
    folder.mkdir()
    (folder / PLAY_ACTIVITY_FILE).write_text(
        NO_ARTIST_HEADER + no_artist_row("Intro", "2023-06-10T12:00:00Z")
    )
    with pytest.raises(ExportError, match="Daily Tracks"):
        process_export(
            find_export_files(folder),
            Source.APPLE,
            import_id=uuid.uuid4(),
            user=USER,
            resolver=FakeResolver(),
            user_key=USER_KEY,
            store=DirStore(tmp_path / "store"),
            workdir=tmp_path / "work",
        )
