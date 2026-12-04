"""The owner's playlists, as a local co-occurrence file (the personal layer).

Written by `python -m kwamz_pipeline.personal` from the owner's Apple Music export and
read by the API (ITEM2VEC_PERSONAL_DIR). It holds Apple song IDs only, no names: for
each song, the numbers of the playlists it is in, and each playlist's size. Apple IDs of
one song (a single and its album version, say) share their playlists and are listed
together under "same". It stays on the owner's machine: never in Supabase, R2 or the
shared model.

    playlists.json   {"format": 1, "sizes": [n, ...], "songs": {apple_id: [playlist, ...]},
                      "same": [[apple_id, ...], ...]}
"""

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

PLAYLISTS_FILE = "playlists.json"
FORMAT = 1
IMPORT_COMMAND = "uv run python -m kwamz_pipeline.personal playlists <export folder> --out {}"
# Weights are rounded so that songs sharing the same playlists tie exactly.
WEIGHT_DIGITS = 9


@dataclass(frozen=True)
class PersonalPlaylists:
    songs: dict[str, tuple[int, ...]]  # apple_id -> the playlists it is in
    sizes: tuple[int, ...]  # songs per playlist
    same: dict[str, tuple[str, ...]] = field(default_factory=dict)  # the song's other IDs

    @classmethod
    def from_playlists(cls, playlists: Iterable[Sequence[str]]) -> "PersonalPlaylists":
        """Each playlist as its songs' Apple IDs; repeats and empty playlists dropped."""
        kept = [list(dict.fromkeys(p)) for p in playlists]
        kept = [p for p in kept if p]
        songs: dict[str, list[int]] = {}
        for number, playlist in enumerate(kept):
            for apple_id in playlist:
                songs.setdefault(apple_id, []).append(number)
        return cls({a: tuple(n) for a, n in songs.items()}, tuple(len(p) for p in kept))

    def with_same_songs(self, groups: Iterable[Sequence[str]]) -> "PersonalPlaylists":
        """Each group's Apple IDs (one song) all get the union of the group's playlists."""
        songs, same = dict(self.songs), dict(self.same)
        for group in groups:
            ids = list(dict.fromkeys(group))
            if len(ids) < 2:
                continue
            union = tuple(sorted({n for a in ids for n in self.songs.get(a, ())}))
            for a in ids:
                same[a] = tuple(b for b in ids if b != a)
                if union:
                    songs[a] = union
        return PersonalPlaylists(songs, self.sizes, same)

    def same_song_groups(self) -> list[list[str]]:
        seen: set[str] = set()
        groups: list[list[str]] = []
        for a, others in self.same.items():
            if a not in seen:
                groups.append([a, *others])
                seen.update(groups[-1])
        return groups

    def save(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / PLAYLISTS_FILE
        data = {
            "format": FORMAT,
            "sizes": self.sizes,
            "songs": self.songs,
            "same": self.same_song_groups(),
        }
        path.write_text(json.dumps(data, separators=(",", ":")))
        return path

    @classmethod
    def load(cls, folder: Path) -> "PersonalPlaylists":
        path = folder / PLAYLISTS_FILE
        if not path.is_file():
            raise FileNotFoundError(
                f"no {path}: make it with `{IMPORT_COMMAND.format(folder)}`"
                " (or unset ITEM2VEC_PERSONAL_DIR)"
            )
        data = json.loads(path.read_text())
        if data.get("format") != FORMAT:
            raise ValueError(f"{path}: unknown format {data.get('format')}")
        songs = {str(a): tuple(int(n) for n in ns) for a, ns in data["songs"].items()}
        same = {str(a): tuple(str(b) for b in g if b != a) for g in data.get("same", []) for a in g}
        return cls(songs, tuple(int(n) for n in data["sizes"]), same)

    def co_occurring(self, apple_id: str) -> dict[str, float]:
        """The songs sharing a playlist with this one, each weighted by the playlists
        they share: 1 / log2(1 + size) each, so sharing more playlists counts most and a
        small playlist counts more than a big one. Never the song itself, by any ID."""
        mine = set(self.songs.get(apple_id, ()))
        if not mine:
            return {}
        itself = {apple_id, *self.same.get(apple_id, ())}
        weight = {n: 1.0 / math.log2(1 + self.sizes[n]) for n in mine}
        return {
            other: round(sum(weight[n] for n in sorted(shared)), WEIGHT_DIGITS)
            for other, playlists in self.songs.items()
            if other not in itself and (shared := mine.intersection(playlists))
        }
