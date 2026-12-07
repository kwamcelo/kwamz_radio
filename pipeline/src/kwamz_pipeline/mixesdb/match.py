"""Tracklist tracks -> item2vec model songs, by title + artist.

Matched the way seeds are found by name (`SongIndex.rows_named`): the title normalised by
the song resolver's `normalize` must be equal, and the artist credits must name the same
artists or all of one's among the other's ("Prospa Feat. RAHH" and "Prospa & RAHH").
Only names.parquet and five item columns are read, not the vectors.

Matched mixes become curated "sessions" in the trainer's layout
(`sessions/year=YYYY/month=MM/part-00000.parquet`: user_hash, session_id, ts,
recording_mbid, artist_mbid), one per mix, tracks in tracklist order.
"""

import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from kwamz_core.resolver import normalize
from kwamz_core.song_index import ITEMS_FILE, NameTable, credited_names

# Versions that only change the length, not the song.
_LENGTH_VERSION = re.compile(r"\s*[(\[](original|extended)( mix| version)?[)\]]\s*$", re.I)
SOURCE = "mixesdb"  # user_hash of every curated session
SESSIONS_SCHEMA = pa.schema(
    [
        pa.field("user_hash", pa.string()),
        pa.field("session_id", pa.string()),
        pa.field("ts", pa.timestamp("ms", tz="UTC")),
        pa.field("recording_mbid", pa.string()),
        pa.field("artist_mbid", pa.string()),
    ]
)


class NameMatcher:
    """Model songs by title + artist (core's `NameTable`), from an index folder."""

    def __init__(self, names: NameTable, items: pa.Table) -> None:
        if not names.available:
            raise ValueError("names.parquet is missing or stale: rerun `item2vec names`")
        self._names = names
        self.keys: list[str | None] = items["key"].to_pylist()
        self._listens = items["listens"].to_numpy()
        self.artist_mbids = items["artist_mbid"]

    @classmethod
    def load(cls, folder: Path) -> "NameMatcher":
        items = pq.read_table(
            folder / ITEMS_FILE, columns=["key", "title", "artist", "listens", "artist_mbid"]
        )
        return cls(NameTable.load(folder, items), items)

    def match(self, artist: str, title: str) -> int | None:
        """The row of the most-listened model song with this title and artist, if any.
        A DJ's "(Original Mix)" or "(Extended Mix)" falls back to the plain title; real
        remixes and edits stay as written."""
        found = self._match(artist, title)
        if found is None and (plain := _LENGTH_VERSION.sub("", title)) != title:
            found = self._match(artist, plain)
        return found

    def _match(self, artist: str, title: str) -> int | None:
        rows = self._names.rows(title, artist)
        if len(rows) == 0:
            return None
        return int(rows[np.argmax(self._listens[rows])])


@dataclass
class SeedStats:
    tracks: int = 0  # tracklist tracks credited to the seed artist
    matched: int = 0
    mixes: int = 0  # mixes with at least one of the seed's tracks
    co_occurring: set[str] = field(default_factory=set)  # other model songs in those mixes

    def summary(self) -> dict[str, int | float]:
        return {
            "tracks": self.tracks,
            "matched": self.matched,
            "match_rate": round(self.matched / self.tracks, 3) if self.tracks else 0.0,
            "mixes": self.mixes,
            "co_occurring_songs": len(self.co_occurring),
        }


def credits_artist(artist: str, seed: str) -> bool:
    return normalize(seed) in credited_names(artist)


def match_tracklists(
    tracklists: pa.Table, matcher: NameMatcher, seeds: Sequence[str] = ()
) -> tuple[pa.Table, dict[str, object]]:
    """Each track's model key (null when unmatched), plus a report: overall and per-seed
    match rates, and how many distinct model songs share a mix with each seed's tracks."""
    artists: list[str] = tracklists["artist"].to_pylist()
    titles: list[str] = tracklists["title"].to_pylist()
    mix_ids: list[int] = tracklists["mix_id"].to_pylist()
    cache: dict[tuple[str, str], int | None] = {}
    rows: list[int | None] = []
    for artist, title in zip(artists, titles, strict=True):
        pair = (artist, title)
        if pair not in cache:
            cache[pair] = matcher.match(artist, title)
        rows.append(cache[pair])
    keys = [matcher.keys[r] if r is not None else None for r in rows]
    matches = tracklists.append_column("key", pa.array(keys, pa.string())).append_column(
        "row", pa.array(rows, pa.int64())
    )

    by_mix: dict[int, list[int]] = defaultdict(list)
    for i, mix_id in enumerate(mix_ids):
        by_mix[mix_id].append(i)
    stats = {seed: SeedStats() for seed in seeds}
    for indices in by_mix.values():
        for seed, s in stats.items():
            own = [i for i in indices if credits_artist(artists[i], seed)]
            if not own:
                continue
            s.mixes += 1
            s.tracks += len(own)
            s.matched += sum(keys[i] is not None for i in own)
            mine = set(own)
            s.co_occurring.update(
                k for i in indices if i not in mine and (k := keys[i]) is not None
            )
    matched = sum(k is not None for k in keys)
    report: dict[str, object] = {
        "mixes": len(by_mix),
        "mixes_with_matches": sum(any(keys[i] for i in ix) for ix in by_mix.values()),
        "tracks": len(keys),
        "distinct_tracks": len(cache),
        "matched": matched,
        "match_rate": round(matched / len(keys), 3) if keys else 0.0,
        "distinct_songs": len({k for k in keys if k}),
        "seeds": {seed: s.summary() for seed, s in stats.items()},
    }
    return matches, report


def _mix_day(date: str) -> datetime:
    """A mix's date as a day: unknown parts ("XX", "199X") become the earliest."""
    year = date[:4].replace("X", "0")
    parts = date.split("-")
    month = parts[1] if len(parts) > 1 and parts[1].isdigit() else "01"
    day = parts[2] if len(parts) > 2 and parts[2].isdigit() else "01"
    try:
        return datetime(int(year), int(month), int(day), tzinfo=UTC)
    except ValueError:
        return datetime(int(year), 1, 1, tzinfo=UTC)


def curated_sessions(matches: pa.Table, matcher: NameMatcher) -> pa.Table:
    """One session per mix of its matched tracks in order (mixes with fewer than 2 carry no
    co-occurrence and are left out). `ts` is the mix's day plus one second per position."""
    columns: dict[str, list[object]] = {name: [] for name in SESSIONS_SCHEMA.names}
    table = matches.filter(pa.compute.is_valid(matches["row"])).sort_by(  # pyright: ignore[reportAttributeAccessIssue]
        [("mix_id", "ascending"), ("position", "ascending")]
    )
    groups: dict[int, list[int]] = defaultdict(list)
    for i, mix_id in enumerate(table["mix_id"].to_pylist()):
        groups[mix_id].append(i)
    dates, positions = table["date"].to_pylist(), table["position"].to_pylist()
    keys, rows = table["key"].to_pylist(), table["row"].to_pylist()
    for mix_id, indices in groups.items():
        if len(indices) < 2:
            continue
        day = _mix_day(dates[indices[0]])
        for i in indices:
            columns["user_hash"].append(SOURCE)
            columns["session_id"].append(f"{SOURCE}:{mix_id}")
            columns["ts"].append(day + timedelta(seconds=positions[i]))
            columns["recording_mbid"].append(keys[i])
            columns["artist_mbid"].append(matcher.artist_mbids[rows[i]].as_py())
    return pa.table(columns, schema=SESSIONS_SCHEMA)


def write_sessions(sessions: pa.Table, out: Path) -> list[Path]:
    """The trainer's layout, one file per month a mix is dated in."""
    written: list[Path] = []
    months: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, ts in enumerate(sessions["ts"].to_pylist()):
        months[(ts.year, ts.month)].append(i)
    for (year, month), indices in sorted(months.items()):
        folder = out / "sessions" / f"year={year:04d}" / f"month={month:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "part-00000.parquet"
        pq.write_table(sessions.take(pa.array(indices)), path)
        written.append(path)
    return written


def seed_list(text: str | None) -> list[str]:
    return [s.strip() for s in (text or "").split(",") if s.strip()]


def mentions(titles: Iterable[str], seeds: Sequence[str]) -> list[bool]:
    """Whether each title names one of the seeds as a word ("Prospa @ fabric")."""
    wanted = [f" {normalize(s)} " for s in seeds if normalize(s)]
    return [any(w in f" {normalize(t)} " for w in wanted) for t in titles]
