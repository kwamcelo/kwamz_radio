"""The owner's daily Apple Music play history → the replays file (`kwamz_core.replays`).

Reads `Apple Music - Play History Daily Tracks.csv` (zipped or not) row by row: one row
per song and day, with the song's Apple Music ID, the day (the owner's own calendar
day), how the day's play of it ended and its play count. (The export's Play Activity
CSV has no song IDs and, in recent exports, no artist names either.)

* A day counts for a song if it was played to the end that day: any of its rows for
  that day has Apple's NATURAL_END_OF_TRACK as end reason (the C2 import's `trackdone`).
  A row gives one end reason for the day, so a day whose row ended in a skip is left
  out, even if the song was heard out earlier that day. Repeated rows for one song and
  day count the day once (their play counts add up).
* Rows that can't be read are skipped: no "Artist - Title" description (it can't be
  named; rare), no date, or a play count that isn't a whole number.
* A song counts if it was played to the end on at least `min_days` different days. One
  day of looping a song is one mood; coming back to it on five different days is liking
  it. So a loop counts once per day, and since each day needs a full play, it is also at
  least `min_days` plays.
* A song is its normalised title and artist (as the song resolver compares them, from
  the row's "Artist - Title" description), so the single and the album version of one
  song count together. Its Apple IDs are the ones it was played as, plus library tracks
  with the same title and artist. Music videos are left out.
"""

import csv
import io
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TextIO

from kwamz_core.replays import ReplayedSong, Replays
from kwamz_core.resolver import normalize
from kwamz_pipeline.imports.apple import end_reason
from kwamz_pipeline.imports.plays import EndReason
from kwamz_pipeline.personal import TRACKS_FILE, PersonalExportError, _find, _read_json, _tracks

DAILY_TRACKS_FILE = "Apple Music - Play History Daily Tracks.csv"
COLUMNS = ("Track Identifier", "Date Played", "End Reason Type", "Track Description")
MIN_DAYS = 5

type SongKey = tuple[str, str]  # normalised title, artist


@dataclass(frozen=True)
class ReplayReport:
    days_played: int  # rows: songs played on a day (music videos left out)
    days_to_the_end: int  # of those, played to the end
    songs: int  # distinct songs played to the end at least once
    replayed: int  # songs over the threshold (written)
    in_library: int  # replayed songs that are in the library too


@dataclass
class _Song:
    days: set[str] = field(default_factory=set)
    plays: int = 0
    apple_ids: set[str] = field(default_factory=set)
    spellings: Counter[tuple[str, str]] = field(default_factory=Counter)


def split_description(description: str) -> tuple[str, str]:
    """ "Artist - Title" → (title, artist). An artist with " - " in it is split wrongly,
    which only costs the name match of a song the model has no Apple ID for."""
    artist, _, title = description.partition(" - ")
    return title.strip(), artist.strip()


def _count(value: str | None) -> int | None:
    """A play count; empty is 0, anything but a whole number is None."""
    text = (value or "").strip()
    if not text:
        return 0
    try:
        return int(text)
    except ValueError:
        return None


def count_days(rows: Iterable[dict[str, str]]) -> tuple[dict[SongKey, _Song], int, int]:
    """Per song played to the end at least once: its days, plays and Apple IDs; plus the
    rows read and those played to the end."""
    songs: dict[SongKey, _Song] = defaultdict(_Song)
    total = full = 0
    for row in rows:
        if (row.get("Media type") or "").strip().upper() == "VIDEO":
            continue
        total += 1
        if end_reason(row.get("End Reason Type") or "") != EndReason.TRACKDONE:
            continue
        title, artist = split_description(row.get("Track Description") or "")
        key = (normalize(title), normalize(artist))
        day = (row.get("Date Played") or "").strip()
        plays = _count(row.get("Play Count"))
        if not all(key) or not day or plays is None:
            continue
        full += 1
        song = songs[key]
        song.days.add(day)
        song.plays += max(plays, 1)
        if apple_id := (row.get("Track Identifier") or "").strip():
            song.apple_ids.add(apple_id)
        song.spellings[(title, artist)] += 1
    return songs, total, full


@contextmanager
def _open_text(path: Path) -> Iterator[TextIO]:
    if path.suffix != ".zip":
        with path.open(encoding="utf-8-sig", newline="") as f:
            yield f
        return
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith(".csv")]
        if len(names) != 1:
            raise PersonalExportError(f"{path}: expected one CSV file, found {len(names)}")
        with z.open(names[0]) as raw:
            yield io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")


def read_replays(folder: Path, min_days: int = MIN_DAYS) -> tuple[Replays, ReplayReport]:
    """The songs the owner played to the end on at least `min_days` days, from an export
    folder (searched recursively)."""
    library: dict[SongKey, set[str]] = defaultdict(set)
    for track in _tracks(_read_json(_find(folder, TRACKS_FILE))).values():
        if all(track.key):
            library[track.key].add(track.apple_id)
    path = _find(folder, DAILY_TRACKS_FILE)
    with _open_text(path) as text:
        reader = csv.DictReader(text)
        if missing := [c for c in COLUMNS if c not in (reader.fieldnames or [])]:
            raise PersonalExportError(f"{path}: no {', '.join(missing)} column")
        songs, total, full = count_days(reader)
    kept = [(key, s) for key, s in sorted(songs.items()) if len(s.days) >= min_days]
    replayed = tuple(
        ReplayedSong(
            title=title,
            artist=artist,
            apple_ids=tuple(sorted(s.apple_ids | library.get(key, set()))),
            full_plays=s.plays,
            days=len(s.days),
        )
        for key, s in kept
        # the export's most common spelling of the song (ties: the first in order)
        for title, artist in [min(s.spellings, key=lambda n: (-s.spellings[n], n))]
    )
    report = ReplayReport(
        days_played=total,
        days_to_the_end=full,
        songs=len(songs),
        replayed=len(replayed),
        in_library=sum(key in library for key, _ in kept),
    )
    return Replays(replayed, min_days), report
