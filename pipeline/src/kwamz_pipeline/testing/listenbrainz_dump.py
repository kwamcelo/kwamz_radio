"""A tiny ListenBrainz listens dump for tests, in the real archive layout.

The window under test is 2024-01-01 to 2024-07-01. Expected outcome, per user:

alice (user_id 1, server-mapped MBIDs):
  A1  three listens, gaps of 10 and exactly 30 min       -> one session, kept (3)
  A2  31 min later, two listens                          -> own session, dropped (< 3)
  A3  three listens + one exact duplicate + one unmapped -> one session, kept (3);
      the duplicate is dropped, the unmapped listen never counts
  (alice's A3 lives in a second .listens file: users may span files)
bob (no user_id, client-submitted MBIDs only, no artist MBIDs):
  B1  2023-12-31 23:55 (outside window) + two listens on 2024-01-01
                                                         -> two in window, dropped
  B2  2024-03-31 23:50, 2024-04-01 00:05, 00:20          -> one session, kept (3),
      partitioned under its start month (March)
  B3  a listen exactly at the window end                 -> excluded
carol: only unusable listens (bad MBID, no timestamp) plus a malformed line.

Totals: 9 listens kept, 2 users, 3 sessions, 6 unique recordings, 2 artists.
"""

import io
import tarfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import orjson
import zstandard

WINDOW_START = datetime(2024, 1, 1, tzinfo=UTC)
WINDOW_END = datetime(2024, 7, 1, tzinfo=UTC)

ARTIST_X = "aaaaaaaa-0000-4000-8000-000000000001"
ARTIST_Y = "bbbbbbbb-0000-4000-8000-000000000002"


def rec(n: int) -> str:
    """Recording MBID n; the first hex digit varies so recordings land in several buckets."""
    return f"{n:x}" * 8 + "-0000-4000-8000-" + f"{n:012x}"


def ts(value: str) -> int:
    return int(datetime.fromisoformat(value).replace(tzinfo=UTC).timestamp())


def mapped(user_id: int, name: str, at: str, recording: str, artist: str) -> dict[str, Any]:
    return {
        "user_id": user_id,
        "user_name": name,
        "listened_at": ts(at),
        "recording_msid": "00000000-0000-0000-0000-000000000000",
        "track_metadata": {
            "artist_name": "Someone",
            "track_name": "Something",
            "additional_info": {"recording_mbid": rec(15)},  # ignored: mapping wins
            "mbid_mapping": {"recording_mbid": recording, "artist_mbids": [artist]},
        },
    }


def submitted(name: str, at: str, recording: str) -> dict[str, Any]:
    return {
        "user_name": name,
        "listened_at": ts(at),
        "track_metadata": {
            "artist_name": "Someone",
            "track_name": "Something",
            "additional_info": {"recording_mbid": recording.upper()},
        },
    }


def unmapped(user_id: int, name: str, at: str) -> dict[str, Any]:
    return {
        "user_id": user_id,
        "user_name": name,
        "listened_at": ts(at),
        "track_metadata": {"artist_name": "Someone", "track_name": "Unknown"},
    }


FILE_1: list[dict[str, Any]] = [
    # A1
    mapped(1, "alice", "2024-02-01T10:00:00", rec(1), ARTIST_X),
    mapped(1, "alice", "2024-02-01T10:10:00", rec(2), ARTIST_X),
    mapped(1, "alice", "2024-02-01T10:40:00", rec(3), ARTIST_Y),
    # A2
    mapped(1, "alice", "2024-02-01T11:11:00", rec(4), ARTIST_X),
    mapped(1, "alice", "2024-02-01T11:15:00", rec(5), ARTIST_X),
    # B1
    submitted("bob", "2023-12-31T23:55:00", rec(1)),
    submitted("bob", "2024-01-01T00:05:00", rec(2)),
    submitted("bob", "2024-01-01T00:10:00", rec(3)),
    # B2 (out of order on purpose)
    submitted("bob", "2024-04-01T00:20:00", rec(8)),
    submitted("bob", "2024-03-31T23:50:00", rec(6)),
    submitted("bob", "2024-04-01T00:05:00", rec(7)),
    # B3
    submitted("bob", "2024-07-01T00:00:00", rec(9)),
    # carol
    {
        "user_name": "carol",
        "listened_at": ts("2024-02-01T10:00:00"),
        "track_metadata": {"additional_info": {"recording_mbid": "not-a-uuid"}},
    },
    {"user_name": "carol", "track_metadata": {"additional_info": {"recording_mbid": rec(1)}}},
]

FILE_2: list[dict[str, Any]] = [
    # A3
    mapped(1, "alice", "2024-05-10T20:00:00", rec(1), ARTIST_X),
    mapped(1, "alice", "2024-05-10T20:04:00", rec(2), ARTIST_X),
    mapped(1, "alice", "2024-05-10T20:04:00", rec(2), ARTIST_X),  # duplicate
    unmapped(1, "alice", "2024-05-10T20:06:00"),
    mapped(1, "alice", "2024-05-10T20:08:00", rec(6), ARTIST_Y),
]

USER_KEY = b"test-key-0123456789abcdef"


def listens_file(listens: list[dict[str, Any]]) -> bytes:
    return b"".join(orjson.dumps(listen) + b"\n" for listen in listens)


def write_dump(path: Path, files: dict[str, bytes]) -> Path:
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    path.write_bytes(zstandard.ZstdCompressor().compress(raw.getvalue()))
    return path


DUMP_ROOT = "listenbrainz-listens-dump-1-20240701-000000-full"


def write_fixture_dump(directory: Path) -> Path:
    """Write the fixture dump into `directory`; returns the .tar.zst path."""
    return write_dump(
        directory / f"{DUMP_ROOT}.tar.zst",
        {
            f"{DUMP_ROOT}/COPYING": b"CC0\n",
            f"{DUMP_ROOT}/listens/1.listens": listens_file(FILE_1) + b'{"recording_mbid": oops\n',
            f"{DUMP_ROOT}/listens/2.listens": listens_file(FILE_2),
        },
    )
