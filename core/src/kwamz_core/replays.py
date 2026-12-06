"""The songs the owner plays to the end again and again (the replays file).

Written by `python -m kwamz_pipeline.personal replays` from the owner's Apple Music daily
play history and read by the API (in ITEM2VEC_PERSONAL_DIR): each song played to the end
on at least `min_days` different days, with its title and artist as the export spells
them, its Apple IDs (played as, or in the library) and its counts. It stays on the
owner's machine: never in Supabase, R2 or the shared model.

    replays.json   {"format": 1, "min_days": 5, "songs": [{"title": ..., "artist": ...,
                    "apple_ids": [...], "full_plays": n, "days": n}, ...]}
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

REPLAYS_FILE = "replays.json"
FORMAT = 1
IMPORT_COMMAND = "uv run python -m kwamz_pipeline.personal replays <export folder> --out {}"


@dataclass(frozen=True)
class ReplayedSong:
    title: str
    artist: str
    apple_ids: tuple[str, ...]
    full_plays: int  # Apple's play count on the days it was played to the end
    days: int  # different days with at least one


@dataclass(frozen=True)
class Replays:
    songs: tuple[ReplayedSong, ...]
    min_days: int

    def save(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / REPLAYS_FILE
        data = {
            "format": FORMAT,
            "min_days": self.min_days,
            "songs": [asdict(s) for s in self.songs],
        }
        path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), "utf-8")
        return path

    @classmethod
    def load(cls, folder: Path) -> "Replays":
        path = folder / REPLAYS_FILE
        if not path.is_file():
            raise FileNotFoundError(
                f"no {path}: make it with `{IMPORT_COMMAND.format(folder)}`"
                " (or unset ITEM2VEC_REPLAYS)"
            )
        data = json.loads(path.read_text("utf-8"))
        if data.get("format") != FORMAT:
            raise ValueError(f"{path}: unknown format {data.get('format')}")
        songs = tuple(
            ReplayedSong(
                str(s["title"]),
                str(s["artist"]),
                tuple(str(a) for a in s["apple_ids"]),
                int(s["full_plays"]),
                int(s["days"]),
            )
            for s in data["songs"]
        )
        return cls(songs, int(data["min_days"]))
