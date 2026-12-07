"""Find listening-history files in an export: a ZIP (nested ZIPs included), a folder or
a single file. Everything else in the export is never read.

* Spotify: `Streaming_History_Audio_*.json` (video history and podcasts-only files are
  ignored).
* Apple: `Apple Music Play Activity.csv`, which Apple ships inside a ZIP inside the
  Apple Media Services ZIP, plus `Apple Music - Play History Daily Tracks.csv` (kept
  with it to fill in artists, see `apple.py`; on its own it isn't a history).
"""

import logging
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from kwamz_pipeline.imports.apple import (
    DAILY_TRACKS_COLUMNS,
    DAILY_TRACKS_FILE,
    PLAY_ACTIVITY_FILE,
    keep_columns,
    play_activity_columns,
)
from kwamz_pipeline.imports.plays import Source
from kwamz_pipeline.imports.spotify import is_audio_history, keep_fields

log = logging.getLogger(__name__)

MAX_FILE_BYTES = 2 * 1024**3  # uncompressed size of one history file or nested ZIP
MAX_DEPTH = 3  # ZIPs inside ZIPs


class ExportError(ValueError):
    """The upload isn't a usable export. The message is shown to the uploader."""


@dataclass(slots=True)
class ExportFiles:
    files: dict[Source, list[tuple[str, bytes]]] = field(
        default_factory=lambda: {Source.SPOTIFY: [], Source.APPLE: []}
    )
    apple_daily_tracks: list[tuple[str, bytes]] = field(default_factory=list)

    def add(self, source: Source, name: str, content: bytes) -> None:
        self.files[source].append((name, content))

    def add_file(self, name: str, content: bytes) -> None:
        """Keep `name` if it's a history or Daily Tracks file."""
        if is_daily_tracks(name):
            self.apple_daily_tracks.append((name, content))
        elif (source := source_of(name)) is not None:
            self.add(source, name, content)

    @property
    def sources(self) -> list[Source]:
        return [s for s in Source if self.files[s]]

    def contents(self, source: Source) -> list[bytes]:
        return [content for _, content in sorted(self.files[source])]


def _skipped(path: PurePosixPath) -> bool:
    return path.name.startswith("._") or "__MACOSX" in path.parts


def source_of(name: str) -> Source | None:
    path = PurePosixPath(name)
    if _skipped(path):
        return None
    if is_audio_history(name):
        return Source.SPOTIFY
    if path.name.casefold() == PLAY_ACTIVITY_FILE.casefold():
        return Source.APPLE
    return None


def is_daily_tracks(name: str) -> bool:
    path = PurePosixPath(name)
    return not _skipped(path) and path.name.casefold() == DAILY_TRACKS_FILE.casefold()


def _scan_zip(path: Path, prefix: str, found: ExportFiles, depth: int, tmp: Path) -> None:
    try:
        archive = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as exc:
        raise ExportError("That file isn't a valid ZIP.") from exc
    with archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            name = f"{prefix}{info.filename}"
            wanted = source_of(name) is not None or is_daily_tracks(name)
            is_zip = info.filename.lower().endswith(".zip") and depth < MAX_DEPTH
            if not wanted and not is_zip:
                continue
            if info.file_size > MAX_FILE_BYTES:
                raise ExportError(f"{info.filename} is too large to import.")
            if wanted:
                found.add_file(name, archive.read(info))
                continue
            inner = tmp / f"{depth}-{len(list(tmp.iterdir()))}.zip"
            with archive.open(info) as src, inner.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            if zipfile.is_zipfile(inner):
                _scan_zip(inner, f"{name}/", found, depth + 1, tmp)
            inner.unlink()


def find_export_files(path: Path) -> ExportFiles:
    """History files in a ZIP, a folder (searched recursively) or a single file."""
    found = ExportFiles()
    if path.is_dir():
        for file in sorted(p for p in path.rglob("*") if p.is_file()):
            rel = file.relative_to(path).as_posix()
            if source_of(rel) is not None or is_daily_tracks(rel):
                found.add_file(rel, file.read_bytes())
            elif file.suffix.lower() == ".zip":
                _merge(found, find_export_files(file), f"{rel}/")
        return found
    source = source_of(path.name)
    if source is not None:
        found.add(source, path.name, path.read_bytes())
        return found
    with tempfile.TemporaryDirectory(prefix="kwamz-export-") as tmp:
        _scan_zip(path, "", found, 0, Path(tmp))
    return found


def _merge(into: ExportFiles, other: ExportFiles, prefix: str) -> None:
    for source, files in other.files.items():
        for name, content in files:
            into.add(source, f"{prefix}{name}", content)
    for name, content in other.apple_daily_tracks:
        into.apple_daily_tracks.append((f"{prefix}{name}", content))


def _trimmed(found: ExportFiles, source: Source) -> list[tuple[str, bytes]]:
    kept: list[tuple[str, bytes]] = []
    for name, content in sorted(found.files[source]):
        try:
            if source == Source.SPOTIFY:
                kept.append((name, keep_fields(content)))
            else:
                kept.append((name, keep_columns(content, play_activity_columns())))
        except (ValueError, UnicodeDecodeError) as exc:
            raise ExportError(f"{PurePosixPath(name).name} couldn't be read.") from exc
    if source == Source.APPLE:
        for name, content in sorted(found.apple_daily_tracks):
            try:
                kept.append((name, keep_columns(content, DAILY_TRACKS_COLUMNS)))
            except (ValueError, UnicodeDecodeError):
                log.warning("Leaving out %s: it couldn't be read", name)
    return kept


def write_minimal_zip(found: ExportFiles, source: Source, dest: Path) -> None:
    """A ZIP holding only `source`'s history files, and for Apple its Daily Tracks
    files, each with only the columns or fields the parser reads (what an upload
    keeps)."""
    kept = _trimmed(found, source)
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as out:
        for name, content in kept:
            out.writestr(name, content)
