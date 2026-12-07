"""Fixture exports and a fake resolver for import tests.

The fixture files live in `pipeline/tests/fixtures/exports/` (made-up plays in the
documented formats). `spotify_zip` / `apple_zip` package them the way the services do:

* Spotify: `my_spotify_data.zip` → `Spotify Extended Streaming History/*.json` (plus a
  PDF read-me and the video history, which are ignored).
* Apple: `Apple Media Services information.zip` → `Apple_Media_Services.zip` →
  `Apple Music Activity/Apple Music Play Activity.csv` and a small Daily Tracks file
  (`DAILY_TRACKS_CSV`, plus other files, ignored).

Expected outcome (see the tests):
  Spotify: 12 rows → 8 music plays (2 podcast/audiobook, 1 incognito, 1 bad timestamp).
  Apple:   12 rows → 6 plays (2 non-play events, 2 non-music, 1 without a name, and one
           paused-then-resumed play merged from 2 segments).
  Midnight City is in both, 58 s apart → one cross-source duplicate.
"""

import zipfile
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from kwamz_core.resolver import MatchMethod, MissReason, Resolution
from kwamz_core.songs import Song

FIXTURES = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "exports"
SPOTIFY_DIR = FIXTURES / "spotify"
APPLE_DIR = FIXTURES / "apple"
USER_KEY = b"test-user-hash-key-0123456789"
# The fixture Play Activity has artist columns, so this only has to be kept, not used.
DAILY_TRACKS_CSV = (
    "Track Identifier,Media type,Date Played,End Reason Type,Track Description\n"
    "1,AUDIO,20230501,NATURAL_END_OF_TRACK,M83 - Midnight City\n"
)


def spotify_zip(dest_dir: Path) -> Path:
    path = dest_dir / "my_spotify_data.zip"
    with zipfile.ZipFile(path, "w") as z:
        for file in sorted(SPOTIFY_DIR.rglob("*.json")):
            z.write(file, file.relative_to(SPOTIFY_DIR).as_posix())
        z.writestr(
            "Spotify Extended Streaming History/ReadMeFirst_ExtendedStreamingHistory.pdf",
            b"%PDF-1.4 not a real pdf",
        )
    return path


def apple_zip(dest_dir: Path) -> Path:
    inner = dest_dir / "Apple_Media_Services.zip"
    with zipfile.ZipFile(inner, "w") as z:
        for file in sorted(APPLE_DIR.rglob("*.csv")):
            z.write(file, file.relative_to(APPLE_DIR).as_posix())
        z.writestr(
            "Apple Music Activity/Apple Music - Play History Daily Tracks.csv", DAILY_TRACKS_CSV
        )
        z.writestr("Apple Music Activity/Apple Music Library Tracks.json", b"[]")
        z.writestr("Stores Activity/Other Purchases.csv", b"Item,Price\n")
    outer = dest_dir / "Apple Media Services information.zip"
    with zipfile.ZipFile(outer, "w") as z:
        z.write(inner, f"Apple Media Services information/{inner.name}")
        z.writestr("Apple Media Services information/README.txt", b"About your data")
    inner.unlink()
    return outer


def song_id(title: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"song:{title}"))


def mbid(title: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"mbid:{title}"))


ARTIST_MBID = str(uuid5(NAMESPACE_URL, "artist"))
UNMATCHED = frozenset({"Basement Demo"})
NOT_ON_APPLE = frozenset({"Hang With Me"})


class FakeResolver:
    """Every fixture song resolves (by title) except `UNMATCHED`; `NOT_ON_APPLE` songs
    resolve to an MBID only."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, int | None]] = []

    def resolve(self, artist: str, title: str, duration_ms: int | None = None) -> Resolution:
        self.calls.append((artist, title, duration_ms))
        if title in UNMATCHED:
            return Resolution(artist=artist, title=title, reason=MissReason.NOT_FOUND)
        on_apple = title not in NOT_ON_APPLE
        song = Song.model_validate(
            {
                "id": song_id(title),
                "mbid": mbid(title),
                "apple_id": str(uuid5(NAMESPACE_URL, f"apple:{title}").int % 10**9)
                if on_apple
                else None,
                "title": title,
                "artist": artist,
                "artist_mbid": ARTIST_MBID,
            }
        )
        return Resolution(
            artist=artist,
            title=title,
            duration_ms=duration_ms,
            song=song,
            method=MatchMethod.ISRC if on_apple else MatchMethod.MBID_ONLY,
            reason=None if on_apple else MissReason.NOT_FOUND,
            mbid=song.mbid,
        )
