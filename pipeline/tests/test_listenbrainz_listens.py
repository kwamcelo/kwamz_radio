from datetime import datetime
from pathlib import Path

import orjson
import pytest

from kwamz_pipeline.listenbrainz.listens import ScanStats, Window, iter_listens, parse_listen
from kwamz_pipeline.testing.listenbrainz_dump import (
    ARTIST_X,
    WINDOW_END,
    WINDOW_START,
    rec,
    ts,
)

WINDOW = Window(WINDOW_START, WINDOW_END)


def line(doc: object) -> bytes:
    return orjson.dumps(doc)


def test_mbid_mapping_wins_over_submitted_mbids() -> None:
    listen = parse_listen(
        line(
            {
                "user_id": 7,
                "user_name": "someone",
                "listened_at": 1_700_000_000,
                "track_metadata": {
                    "additional_info": {"recording_mbid": rec(1), "artist_mbids": [rec(2)]},
                    "mbid_mapping": {"recording_mbid": rec(3), "artist_mbids": [ARTIST_X]},
                },
            }
        )
    )
    assert listen is not None
    assert (listen.user, listen.ts, listen.recording_mbid, listen.artist_mbid) == (
        "id:7",
        1_700_000_000,
        rec(3),
        ARTIST_X,
    )


def test_submitted_mbids_are_used_and_normalised_without_a_mapping() -> None:
    listen = parse_listen(
        line(
            {
                "user_name": "someone",
                "listened_at": "2024-02-01T10:00:00",
                "track_metadata": {"additional_info": {"recording_mbid": f" {rec(10).upper()} "}},
            }
        )
    )
    assert listen is not None
    assert listen.user == "name:someone"
    assert listen.ts == ts("2024-02-01T10:00:00")
    assert listen.recording_mbid == rec(10)
    assert listen.artist_mbid is None


@pytest.mark.parametrize(
    "doc",
    [
        {"user_name": "u", "listened_at": 1, "track_metadata": {"artist_name": "a"}},
        {"user_name": "u", "listened_at": 1, "track_metadata": {"additional_info": {}}},
        {
            "user_name": "u",
            "listened_at": 1,
            "track_metadata": {"additional_info": {"recording_mbid": "nope"}},
        },
        {"user_name": "u", "track_metadata": {"additional_info": {"recording_mbid": rec(1)}}},
        {"listened_at": 1, "track_metadata": {"additional_info": {"recording_mbid": rec(1)}}},
        [1, 2, 3],
    ],
)
def test_unusable_listens_are_rejected(doc: object) -> None:
    assert parse_listen(line(doc)) is None


def test_window_must_be_aware_and_ordered() -> None:
    with pytest.raises(ValueError):
        Window(datetime(2024, 1, 1), datetime(2024, 2, 1))
    with pytest.raises(ValueError):
        Window(WINDOW_END, WINDOW_START)


def test_scan_filters_fixture_dump(fixture_dump: Path) -> None:
    stats = ScanStats()
    listens = list(iter_listens(fixture_dump, WINDOW, stats))

    assert all(WINDOW.start_ts <= listen.ts < WINDOW.end_ts for listen in listens)
    assert stats.members == [
        "listenbrainz-listens-dump-1-20240701-000000-full/listens/1.listens",
        "listenbrainz-listens-dump-1-20240701-000000-full/listens/2.listens",
    ]
    assert (stats.lines, stats.matched, stats.outside_window, stats.unusable, stats.bad_lines) == (
        20,
        14,
        2,
        3,
        1,
    )
    assert {listen.user for listen in listens} == {"id:1", "name:bob"}


def test_scan_reads_a_plain_tar(fixture_dump: Path, tmp_path: Path) -> None:
    import zstandard

    plain = tmp_path / "dump.tar"
    plain.write_bytes(
        zstandard.ZstdDecompressor().decompressobj().decompress(fixture_dump.read_bytes())
    )
    assert len(list(iter_listens(plain, WINDOW))) == 14


def test_parses_the_real_dump_line_shape() -> None:
    # As in listenbrainz-listens-dump-2789 (2026-11): "timestamp", not "listened_at", and
    # only a client-submitted recording MBID (the dumps carry no server mapping).
    line = orjson.dumps(
        {
            "user_id": 142888,
            "user_name": "someone",
            "timestamp": 1101862775,
            "track_metadata": {
                "track_name": "Song",
                "artist_name": "Artist",
                "additional_info": {"recording_mbid": rec(1), "artist_mbids": [rec(2)]},
            },
            "recording_msid": "1550254b-1771-4679-a0dd-e84014969c95",
        }
    )
    listen = parse_listen(line)
    assert listen is not None
    assert (listen.user, listen.ts, listen.recording_mbid) == ("id:142888", 1101862775, rec(1))
