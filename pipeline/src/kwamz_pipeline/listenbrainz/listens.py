"""Streaming reader for ListenBrainz listens dumps.

A listens dump (full or incremental) is a `.tar.zst` holding `*.listens` files, each
with one JSON listen per line. Its lines carry what clients submitted, so only the few
that sent a recording MBID themselves are usable: the full history comes from the spark
dump instead (`spark.py`), which ListenBrainz has already mapped to MBIDs.

We never extract a dump: the archive is decompressed and read member by member, line by
line.
"""

import re
import tarfile
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

import orjson
import zstandard

_MBID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


@dataclass(frozen=True, slots=True)
class Listen:
    # Raw ListenBrainz user identifier. Only ever used as input to the keyed hash.
    user: str
    ts: int  # unix seconds, UTC
    recording_mbid: str
    artist_mbid: str | None


@dataclass(frozen=True, slots=True)
class Window:
    """Half-open date window [start, end) on `listened_at`."""

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        if self.start.tzinfo is None or self.end.tzinfo is None:
            raise ValueError("window bounds must be timezone-aware")
        if self.start >= self.end:
            raise ValueError("window start must be before end")

    @property
    def start_ts(self) -> int:
        return int(self.start.timestamp())

    @property
    def end_ts(self) -> int:
        return int(self.end.timestamp())


# Give up early when nothing at all is usable: the format isn't what we expect.
EARLY_CHECK_LINES = 1_000_000


class NothingUsable(RuntimeError):
    """Not a single usable listen in the first EARLY_CHECK_LINES lines."""


@dataclass(slots=True)
class ScanStats:
    lines: int = 0
    bad_lines: int = 0
    unusable: int = 0
    outside_window: int = 0
    matched: int = 0
    members: list[str] = field(default_factory=lambda: list[str]())


def _mbid(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip().lower()
    return value if _MBID.fullmatch(value) else None


def _first_mbid(values: object) -> str | None:
    if isinstance(values, list):
        for v in values:  # pyright: ignore[reportUnknownVariableType]
            mbid = _mbid(v)
            if mbid:
                return mbid
    return None


def _timestamp(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return int(value)
    if isinstance(value, str):
        if value.isdigit():
            return int(value)
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return int(parsed.timestamp())
    return None


def parse_listen(line: bytes) -> Listen | None:
    """Parse one dump line. Returns None if it has no usable user, time or recording MBID.

    The server-resolved `mbid_mapping` wins over client-submitted `additional_info`;
    the artist MBID is taken from the same source as the recording MBID.
    """
    doc: Any = orjson.loads(line)
    if not isinstance(doc, dict):
        return None
    meta: Any = doc.get("track_metadata") or {}
    if not isinstance(meta, dict):
        return None

    recording = artist = None
    for source_key in ("mbid_mapping", "additional_info"):
        source: Any = meta.get(source_key)
        if isinstance(source, dict):
            recording = _mbid(source.get("recording_mbid"))
            if recording:
                artist = _first_mbid(source.get("artist_mbids"))
                break
    if recording is None:
        return None

    # The dumps call it "timestamp"; the API (and older dumps) "listened_at".
    ts = _timestamp(doc["timestamp"] if "timestamp" in doc else doc.get("listened_at"))
    if ts is None:
        return None

    user_id, user_name = doc.get("user_id"), doc.get("user_name")
    if isinstance(user_id, int) and not isinstance(user_id, bool):
        user = f"id:{user_id}"
    elif isinstance(user_name, str) and user_name:
        user = f"name:{user_name}"
    else:
        return None
    return Listen(user=user, ts=ts, recording_mbid=recording, artist_mbid=artist)


def open_archive(path: Path) -> tuple[IO[bytes], tarfile.TarFile]:
    """Open a `.tar.zst` (or plain `.tar`) dump for streaming, without random access."""
    raw = path.open("rb")
    stream: IO[bytes] = raw
    if path.name.endswith(".zst"):
        stream = zstandard.ZstdDecompressor().stream_reader(raw, read_across_frames=True)  # pyright: ignore[reportAssignmentType]
    return raw, tarfile.open(fileobj=stream, mode="r|")


def iter_listens(path: Path, window: Window, stats: ScanStats | None = None) -> Iterator[Listen]:
    """Yield the listens in a dump that have a recording MBID and fall inside `window`."""
    stats = stats if stats is not None else ScanStats()
    start, end = window.start_ts, window.end_ts
    raw, tar = open_archive(path)
    try:
        for member in tar:
            if not (member.isfile() and member.name.endswith(".listens")):
                continue
            stats.members.append(member.name)
            fileobj = tar.extractfile(member)
            if fileobj is None:
                continue
            for line in fileobj:
                stats.lines += 1
                if stats.lines == EARLY_CHECK_LINES and stats.matched == 0:
                    raise NothingUsable(
                        f"no usable listen in the first {EARLY_CHECK_LINES:,} lines of {path}"
                    )
                # Cheap pre-filter: most unmapped listens never need JSON parsing.
                if b"recording_mbid" not in line:
                    stats.unusable += 1
                    continue
                try:
                    listen = parse_listen(line)
                except orjson.JSONDecodeError:
                    stats.bad_lines += 1
                    continue
                if listen is None:
                    stats.unusable += 1
                elif not start <= listen.ts < end:
                    stats.outside_window += 1
                else:
                    stats.matched += 1
                    yield listen
    finally:
        tar.close()
        raw.close()
