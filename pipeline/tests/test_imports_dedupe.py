from kwamz_pipeline.imports.apple import parse_apple
from kwamz_pipeline.imports.archive import find_export_files
from kwamz_pipeline.imports.dedupe import DedupeStats, dedupe
from kwamz_pipeline.imports.plays import EndReason, Play, Source
from kwamz_pipeline.imports.spotify import parse_spotify
from kwamz_pipeline.testing.exports import APPLE_DIR, SPOTIFY_DIR

MIN = 60_000


def play(source: Source, ts: int, title: str = "Song", artist: str = "Artist") -> Play:
    return Play(
        user="u",
        artist=artist,
        title=title,
        ts=ts,
        ms_played=200_000,
        end_reason=EndReason.TRACKDONE,
        skipped=False,
        source=source,
    )


SPOTIFY, APPLE = Source.SPOTIFY, Source.APPLE


def test_apple_copy_within_two_minutes_is_dropped_and_spotify_kept() -> None:
    stats = DedupeStats()
    kept = dedupe([play(APPLE, 2 * MIN), play(SPOTIFY, 0)], stats=stats)
    assert [p.source for p in kept] == [SPOTIFY]
    assert stats.cross_source_duplicates == 1


def test_exactly_two_minutes_is_a_duplicate_and_more_is_not() -> None:
    assert len(dedupe([play(SPOTIFY, 0), play(APPLE, 2 * MIN)])) == 1
    assert len(dedupe([play(SPOTIFY, 0), play(APPLE, 2 * MIN + 1)])) == 2
    assert len(dedupe([play(SPOTIFY, 0), play(APPLE, -2 * MIN - 1)])) == 2


def test_different_songs_are_not_duplicates() -> None:
    assert len(dedupe([play(SPOTIFY, 0, "A"), play(APPLE, 0, "B")])) == 2


def test_same_source_overlap_is_kept_but_exact_duplicates_are_dropped() -> None:
    stats = DedupeStats()
    kept = dedupe([play(SPOTIFY, 0), play(SPOTIFY, MIN), play(SPOTIFY, 0)], stats=stats)
    assert [p.ts for p in kept] == [0, MIN]
    assert (stats.exact_duplicates, stats.cross_source_duplicates) == (1, 0)


def test_text_match_ignores_case_accents_and_feat_credits() -> None:
    kept = dedupe(
        [
            play(SPOTIFY, 0, "Midnight City (feat. Someone)", "M83"),
            play(APPLE, 30_000, "midnight city", "m83"),
        ]
    )
    assert len(kept) == 1


def test_resolved_song_matches_even_when_titles_differ() -> None:
    a, b = play(SPOTIFY, 0, "Song (2011 Mix)"), play(APPLE, 10_000, "Song - Single Edit")
    assert len(dedupe([a, b])) == 2
    assert len(dedupe([a, b], song_key=lambda _p: "same-song-id")) == 1


def test_each_spotify_play_absorbs_one_apple_play_the_nearest() -> None:
    # A song played twice back to back on Apple, once on Spotify.
    kept = dedupe([play(SPOTIFY, 0), play(APPLE, 90_000), play(APPLE, -30_000)])
    assert sorted((p.source, p.ts) for p in kept) == [(APPLE, 90_000), (SPOTIFY, 0)]


def test_fixture_exports_overlap_once() -> None:
    spotify = list(parse_spotify(find_export_files(SPOTIFY_DIR).contents(SPOTIFY), "u"))
    apple = list(parse_apple(find_export_files(APPLE_DIR).contents(APPLE), "u"))
    stats = DedupeStats()
    kept = dedupe(spotify + apple, stats=stats)
    assert len(kept) == len(spotify) + len(apple) - 1
    assert stats.cross_source_duplicates == 1
    city = [p for p in kept if p.title == "Midnight City"]
    assert [p.source for p in city] == [SPOTIFY]
    # Same song on Apple 15 min after Spotify: a real second play, kept.
    assert sorted(p.source for p in kept if p.title == "Digital Love") == [APPLE, SPOTIFY]
    assert [p.ts for p in kept] == sorted(p.ts for p in kept)
