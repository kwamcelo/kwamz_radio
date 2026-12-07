"""Spotify Extended Streaming History (`Streaming_History_Audio_*.json`).

Each file is a JSON array of play objects (see Spotify's "Understanding your data").
The fields used here:

    ts                                  when the play ended, UTC ("2023-05-01T18:04:05Z")
    ms_played                           how long it played
    master_metadata_track_name          null for podcasts / audiobooks
    master_metadata_album_artist_name
    master_metadata_album_album_name
    episode_name, spotify_episode_uri   set for podcast episodes
    audiobook_title, audiobook_uri      set for audiobooks (newer exports)
    reason_start, reason_end            e.g. "clickrow", "trackdone", "fwdbtn"
    skipped                             true / false / null
    incognito_mode                      private session

Everything else (IP address, user agent, country, platform, Spotify URIs, `username`)
is ignored and never stored (`keep_fields` drops it from what an upload keeps). No
Spotify API is called.
"""

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import orjson

from kwamz_pipeline.imports.plays import EndReason, Play, Source, parse_utc_ms

AUDIO_FILE = re.compile(r"(^|/)Streaming_History_Audio_[^/]*\.json$")

_END_REASONS: dict[str, EndReason] = {
    "trackdone": EndReason.TRACKDONE,
    "fwdbtn": EndReason.FWDBTN,
    "backbtn": EndReason.BACKBTN,
    "clickrow": EndReason.CLICKROW,
    "endplay": EndReason.ENDPLAY,
    "logout": EndReason.ENDPLAY,
    "remote": EndReason.ENDPLAY,
    "playbtn": EndReason.ENDPLAY,
    "appload": EndReason.ENDPLAY,
    "unexpected-exit": EndReason.ENDPLAY,
    "unexpected-exit-while-paused": EndReason.ENDPLAY,
    "trackerror": EndReason.TRACKERROR,
}


@dataclass(slots=True)
class SpotifyStats:
    files: int = 0
    rows: int = 0
    plays: int = 0
    not_music: int = 0  # podcast episodes, audiobooks, rows without a track
    incognito: int = 0  # private-session plays: skipped on purpose
    unusable: int = 0  # bad timestamp or play length


# Fields the parser reads, and those it only checks are set (podcasts, audiobooks).
FIELDS = (
    "ts",
    "ms_played",
    "master_metadata_track_name",
    "master_metadata_album_artist_name",
    "master_metadata_album_album_name",
    "reason_start",
    "reason_end",
    "skipped",
    "incognito_mode",
)
MARKERS = ("episode_name", "spotify_episode_uri", "audiobook_title", "audiobook_uri")


def keep_fields(content: bytes) -> bytes:
    """A history file with only the fields the parser reads; the podcast and audiobook
    fields become `true` when set."""
    rows = orjson.loads(content)
    if not isinstance(rows, list):
        raise ValueError("Spotify history file is not a JSON array")
    kept = [
        {k: row[k] for k in FIELDS if k in row} | {k: True for k in MARKERS if row.get(k)}
        if isinstance(row, dict)
        else row
        for row in rows
    ]
    return orjson.dumps(kept)


def is_audio_history(name: str) -> bool:
    return AUDIO_FILE.search(name) is not None


def end_reason(raw: str | None) -> EndReason:
    return _END_REASONS.get((raw or "").strip().lower(), EndReason.UNKNOWN)


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def parse_spotify(
    files: Iterable[bytes], user: str, stats: SpotifyStats | None = None
) -> Iterator[Play]:
    """Music plays from the contents of `Streaming_History_Audio_*.json` files."""
    stats = stats if stats is not None else SpotifyStats()
    for content in files:
        stats.files += 1
        rows = orjson.loads(content)
        if not isinstance(rows, list):
            raise ValueError("Spotify history file is not a JSON array")
        for row in rows:
            stats.rows += 1
            if not isinstance(row, dict):
                stats.unusable += 1
                continue
            play = _play(row, user, stats)
            if play is not None:
                stats.plays += 1
                yield play


def _play(row: dict[str, Any], user: str, stats: SpotifyStats) -> Play | None:
    title = _text(row.get("master_metadata_track_name"))
    artist = _text(row.get("master_metadata_album_artist_name"))
    if (
        not title
        or not artist
        or row.get("spotify_episode_uri")
        or row.get("episode_name")
        or row.get("audiobook_uri")
        or row.get("audiobook_title")
    ):
        stats.not_music += 1
        return None
    if row.get("incognito_mode") is True:
        stats.incognito += 1
        return None
    ms_played = row.get("ms_played")
    try:
        end_ts = parse_utc_ms(str(row["ts"]))
    except (KeyError, ValueError):
        end_ts = None
    if end_ts is None or not isinstance(ms_played, int) or ms_played < 0:
        stats.unusable += 1
        return None
    reason = end_reason(row.get("reason_end"))
    return Play(
        user=user,
        artist=artist,
        title=title,
        ts=end_ts - ms_played,
        ms_played=ms_played,
        end_reason=reason,
        # `skipped` is null in older rows; fall back to how the play ended.
        skipped=bool(row["skipped"])
        if isinstance(row.get("skipped"), bool)
        else reason in (EndReason.FWDBTN, EndReason.BACKBTN),
        source=Source.SPOTIFY,
        start_reason=_text(row.get("reason_start")).lower() or "unknown",
        album=_text(row.get("master_metadata_album_album_name")) or None,
    )
