"""The owner's Apple Music playlists → the personal co-occurrence file.

Reads two files of the Apple Media Services export, in `Apple Music Activity/`, each
either zipped (`<name>.zip`, as exported; preferred) or unzipped:

* `Apple Music Library Playlists.json`: each playlist's library track IDs.
* `Apple Music Library Tracks.json`: library track ID → Apple Music song ID.

Only playlists the owner made (`Container Type` "Playlist") count: favourites, Genius
mixes, smart, purchased and subscribed playlists don't say which songs go together.
A track's Apple ID is its `Apple Music Track Identifier`, else its `Purchased Track
Identifier`, else its `Tag Matched Track Identifier`; music videos and tracks with none
are dropped. Library copies of one song (same normalised title and artist, lengths
within `SAME_SONG_MS`; e.g. the single and the album version) are one song: each of
their Apple IDs gets all their playlists. The export has no ISRCs. Names are never kept.
"""

import json
import zipfile
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kwamz_core.personal import PersonalPlaylists
from kwamz_core.resolver import normalize

PLAYLISTS_FILE = "Apple Music Library Playlists.json"
TRACKS_FILE = "Apple Music Library Tracks.json"
OWN_PLAYLIST = "Playlist"
APPLE_ID_FIELDS = (
    "Apple Music Track Identifier",
    "Purchased Track Identifier",
    "Tag Matched Track Identifier",
)
SAME_SONG_MS = 3000


class PersonalExportError(Exception):
    pass


@dataclass(frozen=True)
class PlaylistReport:
    playlists: int  # the owner's own playlists with at least one song kept
    skipped_playlists: int  # other kinds, or none of their songs on Apple Music
    entries: int  # songs in those playlists (repeats within a playlist counted once)
    songs: int  # distinct Apple songs (any ID of one in a playlist)
    same_songs: int  # songs with more than one Apple ID in the library
    missing_tracks: int  # playlist entries without an Apple ID


@dataclass(frozen=True)
class _Track:
    apple_id: str
    key: tuple[str, str]  # normalised title, artist
    duration_ms: int | None


def _find(folder: Path, name: str) -> Path:
    for candidate in (f"{name}.zip", name):
        if found := sorted(folder.rglob(candidate)):
            return found[0]
    raise PersonalExportError(f"no {name} (or {name}.zip) under {folder}")


def _read_json(path: Path) -> Any:
    if path.suffix != ".zip":
        return json.loads(path.read_bytes())
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith(".json")]
        if len(names) != 1:
            raise PersonalExportError(f"{path}: expected one JSON file, found {len(names)}")
        return json.loads(z.read(names[0]))


def _tracks(rows: list[dict[str, Any]]) -> dict[int, _Track]:
    found: dict[int, _Track] = {}
    for row in rows:
        if row.get("Content Type", "Song") != "Song" or "Track Identifier" not in row:
            continue
        apple_id = next((row[f] for f in APPLE_ID_FIELDS if row.get(f)), None)
        if apple_id is None:
            continue
        key = (normalize(str(row.get("Title") or "")), normalize(str(row.get("Artist") or "")))
        duration = row.get("Track Duration")
        found[row["Track Identifier"]] = _Track(
            str(apple_id), key, duration if isinstance(duration, int) else None
        )
    return found


def same_songs(tracks: Iterable[_Track]) -> list[list[str]]:
    """Groups of Apple IDs that are one song: same title and artist (normalised), each
    within SAME_SONG_MS of the group's shortest. Tracks without a title, artist or
    length are never grouped."""
    by_key: dict[tuple[str, str], list[_Track]] = defaultdict(list)
    for t in tracks:
        if all(t.key) and t.duration_ms is not None:
            by_key[t.key].append(t)
    groups: list[list[str]] = []
    for copies in by_key.values():
        copies.sort(key=lambda t: (t.duration_ms, t.apple_id))
        group: list[_Track] = []
        for t in copies:
            if group and (t.duration_ms or 0) - (group[0].duration_ms or 0) > SAME_SONG_MS:
                groups.append(list(dict.fromkeys(g.apple_id for g in group)))
                group = []
            group.append(t)
        groups.append(list(dict.fromkeys(g.apple_id for g in group)))
    return [g for g in groups if len(g) > 1]


def read_playlists(folder: Path) -> tuple[PersonalPlaylists, PlaylistReport]:
    """The owner's playlists from an export folder (searched recursively)."""
    playlists = _read_json(_find(folder, PLAYLISTS_FILE))
    tracks = _tracks(_read_json(_find(folder, TRACKS_FILE)))
    kept: list[list[str]] = []
    missing = 0
    for playlist in playlists:
        if playlist.get("Container Type") != OWN_PLAYLIST:
            continue
        entries = list(dict.fromkeys(playlist.get("Playlist Item Identifiers") or []))
        ids = list(dict.fromkeys(tracks[e].apple_id for e in entries if e in tracks))
        missing += sum(e not in tracks for e in entries)
        if ids:
            kept.append(ids)
    groups = same_songs(tracks.values())
    result = PersonalPlaylists.from_playlists(kept).with_same_songs(groups)
    one = {a: g[0] for g in groups for a in g}
    report = PlaylistReport(
        playlists=len(result.sizes),
        skipped_playlists=len(playlists) - len(result.sizes),
        entries=sum(result.sizes),
        songs=len({one.get(a, a) for p in kept for a in p}),
        same_songs=len(groups),
        missing_tracks=missing,
    )
    return result, report
