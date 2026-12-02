"""The common play row every export parser produces.

Spotify and Apple exports describe plays differently; both are normalised to `Play`:

* `ts` is when the play **started** (UTC, unix ms). Spotify only gives the end time, so
  its start is `end - ms_played`.
* `end_reason` uses one small vocabulary (`END_REASONS`), modelled on Spotify's
  `reason_end`, so skips mean the same thing whatever the source.
* `skipped` is true when the listener skipped forwards or backwards out of the track.
"""

from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum


class Source(StrEnum):
    SPOTIFY = "spotify"
    APPLE = "apple"


class EndReason(StrEnum):
    TRACKDONE = "trackdone"  # played to the end
    FWDBTN = "fwdbtn"  # skipped forwards
    BACKBTN = "backbtn"  # skipped backwards
    CLICKROW = "clickrow"  # the listener picked something else to play
    ENDPLAY = "endplay"  # playback stopped (pause, app closed, logout, timeout, ...)
    TRACKERROR = "trackerror"  # failed to play
    UNKNOWN = "unknown"


SKIP_REASONS = frozenset({EndReason.FWDBTN, EndReason.BACKBTN})


@dataclass(frozen=True, slots=True)
class Play:
    # Whoever the plays belong to (the app user's id). Only ever used as input to the
    # keyed user hash before anything is written for training.
    user: str
    artist: str
    title: str
    ts: int  # play start, unix ms, UTC
    ms_played: int
    end_reason: EndReason
    skipped: bool
    source: Source
    # How the play started. Spotify's `reason_start` (e.g. "clickrow" = a song the
    # listener chose, used as an evaluation seed); "unknown" for Apple.
    start_reason: str = "unknown"
    album: str | None = None
    # Track length when the export says (Apple does, Spotify doesn't). A resolver hint.
    duration_ms: int | None = None


def parse_utc_ms(value: str) -> int:
    """ISO 8601 timestamp ("2023-05-01T18:00:00Z", with or without fraction/offset) to
    unix ms. Naive timestamps are read as UTC."""
    dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return int(dt.timestamp() * 1000)
