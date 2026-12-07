"""Apple Music Play Activity CSV (Apple Media Services privacy export).

Found inside the export as `.../Apple Music Activity/Apple Music Play Activity.csv`.
One row is one playback *segment*: pausing, scrubbing or other events split a play into
several rows. Apple has renamed columns between export versions, so each field is read
from the first column that exists (`COLUMNS`). Unknown columns are ignored, including
IP addresses and device identifiers, which are never stored.

Normalisation:
* Only `PLAY_END` rows (when an `Event Type` column exists) and audio (`Media Type`
  AUDIO, when it exists) count; music videos, lyrics views and non-music content types
  (`NON_MUSIC_CONTENT`) are dropped.
* Segments of one play are merged: the same track again within `RESUME_GAP_MS` after a
  segment that ended in a pause or scrub becomes one play (start of the first segment,
  summed play time, end reason of the last).
* Apple's `End Reason Type` is mapped onto the shared `EndReason` vocabulary.

Artist: recent exports have an artist column that is always empty. A row's artist is,
in order: the artist column; the row's "Artist - Title" `Track Description` (when the
file has one and it splits into both); or the Daily Tracks file (`DAILY_TRACKS_FILE`,
one row per song and UTC day with an "Artist - Title" description), by normalised
title: the one artist with that title from the day before the play to the day after,
else, if no artist has it then, the one artist with that title at all. Plays with
several such artists (`ambiguous_artist`) or none (`no_artist_found`) are dropped.
"""

import csv
import io
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta

from kwamz_core.resolver import normalize
from kwamz_pipeline.imports.plays import SKIP_REASONS, EndReason, Play, Source, parse_utc_ms

PLAY_ACTIVITY_FILE = "Apple Music Play Activity.csv"
DAILY_TRACKS_FILE = "Apple Music - Play History Daily Tracks.csv"

COLUMNS: dict[str, tuple[str, ...]] = {
    "artist": ("Artist Name", "Container Artist Name"),
    "title": ("Song Name", "Content Name"),
    "description": ("Track Description",),  # "Artist - Title"
    "album": ("Album Name", "Container Album Name"),
    "start": ("Event Start Timestamp",),
    "end": ("Event End Timestamp",),
    "played": ("Play Duration Milliseconds",),
    "duration": ("Media Duration In Milliseconds",),
    "end_reason": ("End Reason Type",),
    "event_type": ("Event Type",),
    "media_type": ("Media Type",),
    "content_type": ("Content Specific Type",),
}

# The Daily Tracks columns the artist lookup reads.
DAILY_TRACKS_COLUMNS = ("Media type", "Date Played", "Track Description")

# Lower-cased substrings of `Content Specific Type` that mean "not a song".
NON_MUSIC_CONTENT = ("video", "episode", "podcast", "audiobook", "show", "station")

_END_REASONS: dict[str, EndReason] = {
    "NATURAL_END_OF_TRACK": EndReason.TRACKDONE,
    "TRACK_SKIPPED_FORWARDS": EndReason.FWDBTN,
    "TRACK_BANNED": EndReason.FWDBTN,
    "TRACK_SKIPPED_BACKWARDS": EndReason.BACKBTN,
    "MANUALLY_SELECTED_PLAYBACK_OF_A_DIFF_ITEM": EndReason.CLICKROW,
    "PLAYBACK_MANUALLY_PAUSED": EndReason.ENDPLAY,
    "PLAYBACK_STOPPED_DUE_TO_SESSION_TIMEOUT": EndReason.ENDPLAY,
    "EXITED_APPLICATION": EndReason.ENDPLAY,
    "FAILED_TO_LOAD": EndReason.TRACKERROR,
}
# Segment ends after which the same track may carry on as the same play.
_CONTINUABLE = frozenset({"PLAYBACK_MANUALLY_PAUSED", "SCRUB_BEGIN", "SCRUB_END"})
RESUME_GAP_MS = 30 * 60 * 1000


@dataclass(slots=True)
class AppleStats:
    rows: int = 0
    plays: int = 0
    not_plays: int = 0  # other event types (PLAY_START, LYRIC_DISPLAY, ...)
    not_music: int = 0  # videos, podcasts, radio shows, ...
    unusable: int = 0  # no title, bad timestamp or play length
    ambiguous_artist: int = 0  # no artist; Daily Tracks has several for the title
    no_artist_found: int = 0  # no artist from any source
    merged_segments: int = 0


def end_reason(raw: str) -> EndReason:
    return _END_REASONS.get(raw.strip().upper(), EndReason.UNKNOWN)


def split_description(description: str) -> tuple[str, str]:
    """ "Artist - Title" → (title, artist). Splits at the first " - ", so an artist with
    " - " in its name is split wrongly (known and accepted: it's rare)."""
    artist, _, title = description.partition(" - ")
    return title.strip(), artist.strip()


def keep_columns(content: bytes, columns: Iterable[str]) -> bytes:
    """A CSV with only `columns` (those it has, in its own order)."""
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
    wanted = set(columns)
    kept = [c for c in reader.fieldnames or [] if c in wanted]
    out = io.StringIO()
    writer = csv.DictWriter(out, kept, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(reader)
    return out.getvalue().encode()


def play_activity_columns() -> list[str]:
    """Every Play Activity column the parser may read."""
    return [c for names in COLUMNS.values() for c in names]


def _days_around(ms: int) -> list[str]:
    """The UTC day of `ms` and the days either side, as "YYYYMMDD". Daily Tracks dates
    rows by the UTC day (checked on a real export: 95% of plays fall on their UTC day
    there, 74% on their local day); the days either side catch plays near midnight."""
    day = datetime.fromtimestamp(ms / 1000, UTC)
    return [(day + timedelta(days=d)).strftime("%Y%m%d") for d in (-1, 0, 1)]


_AMBIGUOUS = "\0"  # stands for "several artists" in the lookups below


def _note(lookup: dict[str, str], key: str, artist: str) -> None:
    if lookup.setdefault(key, artist) != artist:
        lookup[key] = _AMBIGUOUS


@dataclass(slots=True)
class DailyArtists:
    """Normalised artist by normalised title (and by day + title), from Daily Tracks
    files, music videos left out. `_AMBIGUOUS` when there are several."""

    by_title: dict[str, str] = field(default_factory=dict)
    by_day: dict[str, str] = field(default_factory=dict)  # "YYYYMMDD title"
    spellings: dict[str, str] = field(default_factory=dict)  # first one seen

    @classmethod
    def read(cls, files: Iterable[bytes]) -> "DailyArtists":
        artists = cls()
        for content in files:
            reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
            for row in reader:
                if (row.get("Media type") or "").strip().upper() == "VIDEO":
                    continue
                title, artist = split_description(row.get("Track Description") or "")
                key, name = normalize(title), normalize(artist)
                if not key or not name:
                    continue
                _note(artists.by_title, key, name)
                _note(artists.by_day, f"{(row.get('Date Played') or '').strip()} {key}", name)
                artists.spellings.setdefault(name, artist)
        return artists

    def find(self, title: str, ts: int) -> tuple[str | None, bool]:
        """(artist, ambiguous) for a play of `title` at `ts` (unix ms): the one artist
        with that title from the day before to the day after, else (if none) the one
        artist with that title."""
        key = normalize(title)
        days = (self.by_day.get(f"{day} {key}") for day in _days_around(ts))
        around = {name for name in days if name is not None}
        if not around and (anywhere := self.by_title.get(key)) is not None:
            around = {anywhere}
        if len(around) != 1 or _AMBIGUOUS in around:
            return None, bool(around)
        [name] = around
        return self.spellings[name], False


@dataclass(slots=True)
class _Segment:
    play: Play
    raw_end: str
    end_ms: int


def _int(value: str | None) -> int | None:
    try:
        return int(float(value)) if value not in (None, "") else None
    except ValueError:
        return None


def _segment(
    row: dict[str, str],
    cols: dict[str, str],
    user: str,
    stats: AppleStats,
    daily: DailyArtists | None,
) -> _Segment | None:
    def get(field: str) -> str:
        column = cols.get(field)
        return (row.get(column) or "").strip() if column else ""

    event = get("event_type").upper()
    if event and event != "PLAY_END":
        stats.not_plays += 1
        return None
    media = get("media_type").upper()
    content = get("content_type").lower()
    if (media and media != "AUDIO") or any(word in content for word in NON_MUSIC_CONTENT):
        stats.not_music += 1
        return None
    artist, title, played = get("artist"), get("title"), _int(get("played"))
    described_title, described_artist = split_description(get("description"))
    if not artist and described_title and described_artist:
        title, artist = title or described_title, described_artist
    if not title or played is None or played < 0:
        stats.unusable += 1
        return None
    try:
        start = parse_utc_ms(get("start")) if get("start") else None
        end = parse_utc_ms(get("end")) if get("end") else None
    except ValueError:
        start = end = None
    if start is None and end is not None:
        start = end - played
    if start is None:
        stats.unusable += 1
        return None
    if not artist and daily is not None:
        found, ambiguous = daily.find(title, start)
        artist = found or ""
        if ambiguous:
            stats.ambiguous_artist += 1
            return None
    if not artist:
        stats.no_artist_found += 1
        return None
    raw_end = get("end_reason").upper()
    reason = end_reason(raw_end)
    duration = _int(get("duration"))
    play = Play(
        user=user,
        artist=artist,
        title=title,
        ts=start,
        ms_played=played,
        end_reason=reason,
        skipped=reason in SKIP_REASONS,
        source=Source.APPLE,
        album=get("album") or None,
        duration_ms=duration if duration and duration > 0 else None,
    )
    return _Segment(play, raw_end, end if end is not None and end >= start else start + played)


def _merge(segments: list[_Segment], stats: AppleStats) -> Iterator[Play]:
    segments.sort(key=lambda s: s.play.ts)
    current: _Segment | None = None
    for seg in segments:
        if (
            current is not None
            and current.raw_end in _CONTINUABLE
            and (seg.play.artist, seg.play.title) == (current.play.artist, current.play.title)
            and 0 <= seg.play.ts - current.end_ms <= RESUME_GAP_MS
        ):
            stats.merged_segments += 1
            current = _Segment(
                replace(
                    current.play,
                    ms_played=current.play.ms_played + seg.play.ms_played,
                    end_reason=seg.play.end_reason,
                    skipped=seg.play.skipped,
                    duration_ms=current.play.duration_ms or seg.play.duration_ms,
                ),
                seg.raw_end,
                seg.end_ms,
            )
            continue
        if current is not None:
            yield current.play
        current = seg
    if current is not None:
        yield current.play


def parse_apple(
    files: Iterable[bytes],
    user: str,
    stats: AppleStats | None = None,
    daily_tracks: Iterable[bytes] = (),
) -> Iterator[Play]:
    """Music plays from the contents of Play Activity CSV files; `daily_tracks` (the
    contents of Daily Tracks CSV files) fill in missing artists."""
    stats = stats if stats is not None else AppleStats()
    daily_files = list(daily_tracks)
    daily = DailyArtists.read(daily_files) if daily_files else None
    segments: list[_Segment] = []
    for content in files:
        reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
        header = reader.fieldnames or []
        cols = {
            field: next(c for c in names if c in header)
            for field, names in COLUMNS.items()
            if any(c in header for c in names)
        }
        named = "description" in cols
        if not (named or "title" in cols) or not (named or "artist" in cols or daily is not None):
            raise ValueError("Apple Play Activity CSV has no artist or song name column")
        for row in reader:
            stats.rows += 1
            seg = _segment(row, cols, user, stats, daily)
            if seg is not None:
                segments.append(seg)
    for play in _merge(segments, stats):
        stats.plays += 1
        yield play
