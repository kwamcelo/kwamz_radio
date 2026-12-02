"""A tiny ListenBrainz *spark* dump for tests, in the real archive layout.

The real dump is an uncompressed tar of `<dump>/N.parquet` (N = 0 is the oldest) plus
SCHEMA_SEQUENCE, TIMESTAMP and COPYING. The Parquet files together are one stream of
listens sorted by time, cut into ~180 MB pieces. SPARK_SCHEMA is the exact schema of the
real files (read from dump 2789, 2026-11-15).

Pieces in `fixture_pieces()` (window 2024-01-01 .. 2024-07-01):

piece 0, 2024-01-10:
  user 1  three listens 10 min apart                      -> session, kept (3)
          + an exact duplicate of the 2nd                 -> dropped as duplicate
          + one listen ListenBrainz couldn't map (no MBID)-> never counts
  user 2  23:50, 23:55 (no artist MBID on the 2nd) ...    -> continues in piece 1
piece 1, 2024-01-11:
  user 2  ... 00:05                                       -> one session of 3 across
                                                             the piece boundary, kept
  user 1  12:00, 12:05                                    -> session, dropped (< 3)
  user 3  15:00, 15:05, 15:10                             -> session, kept (3)
piece 2, 2024-02-02:
  user 1  20:00, 20:03, 20:06                             -> session, kept (3); held
                                                             back into piece 1 first

Totals: 12 listens kept, 4 sessions, 3 users, 9 recordings; artists X 6, Y 5.
"""

import io
import tarfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

SPARK_SCHEMA = pa.schema(
    [
        pa.field("listened_at", pa.timestamp("ns"), nullable=False),
        pa.field("created", pa.timestamp("ns"), nullable=False),
        pa.field("user_id", pa.int64(), nullable=False),
        pa.field("recording_msid", pa.string(), nullable=False),
        pa.field("artist_name", pa.string(), nullable=False),
        pa.field("artist_credit_id", pa.int64()),
        pa.field("release_name", pa.string()),
        pa.field("release_mbid", pa.string()),
        pa.field("recording_name", pa.string(), nullable=False),
        pa.field("recording_mbid", pa.string()),
        pa.field("artist_credit_mbids", pa.list_(pa.string())),
    ]
)

DUMP = "listenbrainz-spark-dump-2789-20261115-000003-full"
WINDOW_START = datetime(2024, 1, 1, tzinfo=UTC)
WINDOW_END = datetime(2024, 7, 1, tzinfo=UTC)
ARTIST_X = "aaaaaaaa-0000-4000-8000-000000000001"
ARTIST_Y = "bbbbbbbb-0000-4000-8000-000000000002"


def rec(n: int) -> str:
    """Recording MBID n; the first hex digit varies so counts land in several buckets."""
    return f"{n:x}" * 8 + "-0000-4000-8000-" + f"{n:012x}"


def at(value: str) -> datetime:
    return datetime.fromisoformat(value)  # naive, like the dump's timestamp[ns]


def row(
    user_id: int,
    when: str,
    recording: str | None,
    artists: list[str] | None = None,
) -> dict[str, Any]:
    stamp = at(when)
    return {
        "listened_at": stamp,
        "created": stamp,
        "user_id": user_id,
        "recording_msid": "00000000-0000-4000-8000-000000000000",
        "artist_name": "Someone",
        "artist_credit_id": 1,
        "release_name": "Album",
        "release_mbid": None,
        "recording_name": "Song",
        "recording_mbid": recording,
        "artist_credit_mbids": [ARTIST_X] if artists is None else artists,
    }


def fixture_pieces() -> dict[int, list[dict[str, Any]]]:
    return {
        0: [
            row(1, "2024-01-10 10:00:00", rec(1)),
            row(1, "2024-01-10 10:10:00", rec(2)),
            row(1, "2024-01-10 10:10:00", rec(2)),  # exact duplicate
            row(1, "2024-01-10 10:15:00", None),  # unmapped
            row(1, "2024-01-10 10:20:00", rec(3)),
            row(2, "2024-01-10 23:50:00", rec(1), [ARTIST_Y]),
            row(2, "2024-01-10 23:55:00", rec(6), []),  # no artist credit MBID
        ],
        1: [
            row(2, "2024-01-11 00:05:00", rec(7), [ARTIST_Y, ARTIST_X]),
            row(1, "2024-01-11 12:00:00", rec(4)),
            row(1, "2024-01-11 12:05:00", rec(5)),
            row(3, "2024-01-11 15:00:00", rec(1), [ARTIST_Y]),
            row(3, "2024-01-11 15:05:00", rec(8), [ARTIST_Y]),
            row(3, "2024-01-11 15:10:00", rec(9), [ARTIST_Y]),
        ],
        2: [
            row(1, "2024-02-02 20:00:00", rec(1)),
            row(1, "2024-02-02 20:03:00", rec(10)),
            row(1, "2024-02-02 20:06:00", rec(11)),
        ],
    }


def parquet_bytes(rows: list[dict[str, Any]], schema: pa.Schema = SPARK_SCHEMA) -> bytes:
    buffer = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), buffer)
    return buffer.getvalue()


def spark_tar(
    pieces: dict[int, list[dict[str, Any]]] | dict[int, bytes],
    *,
    dump: str = DUMP,
    long_names: bool = False,
) -> bytes:
    """The archive as bytes. Members get pax headers like the real one; `long_names`
    makes their paths longer than ustar's 100 characters (so the path lives in the pax
    header)."""
    buffer = io.BytesIO()
    root = dump + ("/" + "x" * 120 if long_names else "")
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as tar:

        def add(name: str, data: bytes) -> None:
            info = tarfile.TarInfo(f"{root}/{name}")
            info.size = len(data)
            info.mtime = 1_794_715_205
            info.pax_headers = {"comment": "kwamz test"}  # forces a pax header
            tar.addfile(info, io.BytesIO(data))

        add("SCHEMA_SEQUENCE", b"1")
        add("TIMESTAMP", b"2026-11-15 00:00:03.080727+00:00")
        add("COPYING", b"CC0")
        for index, content in sorted(pieces.items()):
            data = content if isinstance(content, bytes) else parquet_bytes(content)
            add(f"{index}.parquet", data)
    return buffer.getvalue()


def write_parquet(path: Path, rows: list[dict[str, Any]], schema: pa.Schema = SPARK_SCHEMA) -> Path:
    path.write_bytes(parquet_bytes(rows, schema))
    return path
