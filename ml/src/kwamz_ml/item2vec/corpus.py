"""Listening sessions as item2vec "sentences": one list of recording MBIDs per session.

Reads the sessions Parquet written by B1 (`kwamz_pipeline.listenbrainz.sessions`):

    <root>/sessions/year=YYYY/month=MM/part-NNNN.parquet
    columns: user_hash, session_id, ts (timestamp[ms, UTC]), recording_mbid, artist_mbid

Any other source (e.g. imported exports) can join by writing the same columns under the
same layout. Files are read one at a time, so memory is bounded by the largest file, and
the corpus can be iterated again for every training epoch.

Curated sessions (DJ mix tracklists, `kwamz_pipeline.mixesdb`) use the same layout but
count `curated_weight` times as much: Word2Vec has no per-sentence weight, so each one is
repeated (2.0 = twice; 1.5 = once, plus every other one a second time). The copies are
spread through the corpus, a slice after each listening file, and a session's copies a
whole pass of curated sessions apart, so no stretch of training sees only mixes and no
session is trained on twice in a row. They ignore the window (a mix's date isn't
listening history) and are held in memory (small next to the listening sessions).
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


DEFAULT_CURATED_WEIGHT = 2.0


class SessionCorpus:
    """Re-iterable corpus for gensim. Sessions shorter than 2 tracks carry no
    co-occurrence and are skipped. Every pass yields the same sessions in the same order
    (gensim counts them once, then trains on them each epoch)."""

    def __init__(
        self,
        roots: Sequence[Path],
        window: Window = Window(),
        *,
        curated: Sequence[Path] = (),
        curated_weight: float = DEFAULT_CURATED_WEIGHT,
    ) -> None:
        if curated and curated_weight <= 0:
            raise ValueError("curated_weight must be positive")
        self.files = session_files(roots, window)
        self.window = window
        self.curated_roots = list(curated)
        self.curated_files = session_files(curated) if curated else []
        self.curated_weight = curated_weight
        self._curated: list[list[str]] | None = None

    def curated_stream(self) -> list[list[str]]:
        """Every curated session `curated_weight` times: whole passes over them, then
        the fractional part spread evenly over one more."""
        if self._curated is None:
            sessions = [
                s for path in self.curated_files for s in read_sessions(path) if len(s) >= 2
            ]
            whole = int(self.curated_weight + 1e-9)
            stream = [s for _ in range(whole) for s in sessions]
            owed, part = 0.0, self.curated_weight - whole
            if part > 1e-9:
                for session in sessions:
                    owed += part
                    if owed >= 1 - 1e-9:
                        owed -= 1
                        stream.append(session)
            self._curated = stream
        return self._curated

    def __iter__(self) -> Iterator[list[str]]:
        curated = self.curated_stream() if self.curated_files else []
        slices = max(len(self.files), 1)
        for i in range(slices):
            if i < len(self.files):
                for session in read_sessions(self.files[i], self.window):
                    if len(session) >= 2:
                        yield session
            yield from curated[len(curated) * i // slices : len(curated) * (i + 1) // slices]
