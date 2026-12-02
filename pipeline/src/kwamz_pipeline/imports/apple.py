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
"""

import csv
import io
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace

from kwamz_pipeline.imports.plays import SKIP_REASONS, EndReason, Play, Source, parse_utc_ms

PLAY_ACTIVITY_FILE = "Apple Music Play Activity.csv"

COLUMNS: dict[str, tuple[str, ...]] = {
    "artist": ("Artist Name", "Container Artist Name"),
    "title": ("Song Name", "Content Name"),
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
    unusable: int = 0  # no artist / title, bad timestamp or play length
    merged_segments: int = 0


def end_reason(raw: str) -> EndReason:
    return _END_REASONS.get(raw.strip().upper(), EndReason.UNKNOWN)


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
    row: dict[str, str], cols: dict[str, str], user: str, stats: AppleStats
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
    if not artist or not title or played is None or played < 0:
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
    files: Iterable[bytes], user: str, stats: AppleStats | None = None
) -> Iterator[Play]:
    """Music plays from the contents of Play Activity CSV files."""
    stats = stats if stats is not None else AppleStats()
    segments: list[_Segment] = []
    for content in files:
        reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
        header = reader.fieldnames or []
        cols = {
            field: next(c for c in names if c in header)
            for field, names in COLUMNS.items()
            if any(c in header for c in names)
        }
        if "title" not in cols or "artist" not in cols:
            raise ValueError("Apple Play Activity CSV has no artist or song name column")
        for row in reader:
            stats.rows += 1
            seg = _segment(row, cols, user, stats)
            if seg is not None:
                segments.append(seg)
    for play in _merge(segments, stats):
        stats.plays += 1
        yield play
