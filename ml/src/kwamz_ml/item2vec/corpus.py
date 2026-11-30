"""Listening sessions as item2vec "sentences": one list of recording MBIDs per session.

Reads the sessions Parquet written by B1 (`kwamz_pipeline.listenbrainz.sessions`):

    <root>/sessions/year=YYYY/month=MM/part-NNNN.parquet
    columns: user_hash, session_id, ts (timestamp[ms, UTC]), recording_mbid, artist_mbid

Any other source (e.g. imported exports) can join by writing the same columns under the
same layout. Files are read one at a time, so memory is bounded by the largest file, and
the corpus can be iterated again for every training epoch.
"""

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

COLUMNS = ["session_id", "ts", "recording_mbid"]
_PARTITION = re.compile(r"year=(\d{4})[/\\]month=(\d{1,2})")


@dataclass(frozen=True)
class Window:
    """Sessions that *start* in [start, end). None = unbounded."""

    start: datetime | None = None
    end: datetime | None = None

    def keeps_month(self, year: int, month: int) -> bool:
        """Whether a partition (sessions starting in that month) can hold kept sessions."""
        first = datetime(year, month, 1, tzinfo=UTC)
        after = datetime(year + month // 12, month % 12 + 1, 1, tzinfo=UTC)
        if self.end is not None and first >= self.end:
            return False
        return not (self.start is not None and after <= self.start)

    def bounds_ms(self) -> tuple[int, int]:
        """[start, end) in epoch milliseconds, unbounded ends widened to the int64 range."""
        lo = int(self.start.timestamp() * 1000) if self.start else -(2**63)
        hi = int(self.end.timestamp() * 1000) if self.end else 2**63 - 1
        return lo, hi


def session_files(roots: Sequence[Path], window: Window = Window()) -> list[Path]:
    """Every sessions Parquet file under the roots, skipping partitions outside the window.

    A root may be a B1 output folder (with a `sessions/` subfolder) or the sessions
    folder itself.
    """
    files: list[Path] = []
    for root in roots:
        base = root / "sessions" if (root / "sessions").is_dir() else root
        if not base.is_dir():
            raise FileNotFoundError(f"no sessions folder at {root}")
        for path in sorted(base.rglob("*.parquet")):
            match = _PARTITION.search(path.relative_to(base).as_posix())
            if match and not window.keeps_month(int(match[1]), int(match[2])):
                continue
            files.append(path)
    return files


def read_sessions(path: Path, window: Window = Window()) -> list[list[str]]:
    """The sessions in one file, each in listening order."""
    table = pq.read_table(path, columns=COLUMNS)
    if table.num_rows == 0:
        return []
    table = table.sort_by([("session_id", "ascending"), ("ts", "ascending")])
    ids = np.asarray(table.column("session_id").to_pylist(), dtype=object)
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    bounds = [*starts.tolist(), table.num_rows]
    recordings: list[str] = table.column("recording_mbid").to_pylist()
    ts_ms = np.asarray(table.column("ts").cast(pa.int64()).to_numpy(), dtype=np.int64)
    lo_ms, hi_ms = window.bounds_ms()
    sessions: list[list[str]] = []
    for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
        if lo_ms <= ts_ms[lo] < hi_ms:
            sessions.append(recordings[lo:hi])
    return sessions


class SessionCorpus:
    """Re-iterable corpus for gensim. Sessions shorter than 2 tracks carry no
    co-occurrence and are skipped."""

    def __init__(self, roots: Sequence[Path], window: Window = Window()) -> None:
        self.files = session_files(roots, window)
        self.window = window

    def __iter__(self) -> Iterator[list[str]]:
        for path in self.files:
            for session in read_sessions(path, self.window):
                if len(session) >= 2:
                    yield session
