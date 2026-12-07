"""One export import, end to end: parse → resolve (C1) → store plays → dedupe against the
user's other imports → sessionise (B1 rules) → R2.

Object layout (in R2, or a `DirStore`), `<user_hash>` being B1's keyed user hash:

    exports/uploads/<import id>.zip                  the uploaded history files (web only),
                                                     deleted once the import succeeds, or
                                                     by R2 30 days after upload
    exports/plays/<user_hash>/<import id>.parquet    every music play of one import, with
                                                     its resolved song (PLAYS_SCHEMA)
    exports/sessions/<user_hash>/                    the user's sessions, rebuilt from all
        sessions/year=YYYY/month=MM/part-0000.parquet  their imports each time (B1 schema)
        recording_counts.parquet, artist_counts.parquet, report.json

Sessions are rebuilt per user from every stored plays file, so Spotify/Apple duplicates
are dropped whichever export arrives first, and a later re-run picks up songs that a
retrain has since resolved.
"""

import json
import logging
import shutil
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID

import psycopg
import pyarrow as pa
import pyarrow.parquet as pq
from psycopg.types.json import Jsonb

from kwamz_core.resolver import MatchReport, Resolution, match_report
from kwamz_pipeline.imports.apple import AppleStats, parse_apple
from kwamz_pipeline.imports.archive import ExportError, ExportFiles, find_export_files
from kwamz_pipeline.imports.dedupe import DedupeStats, dedupe
from kwamz_pipeline.imports.plays import Play, Source
from kwamz_pipeline.imports.spotify import SpotifyStats, parse_spotify
from kwamz_pipeline.listenbrainz.listens import Listen
from kwamz_pipeline.listenbrainz.sessions import UserHasher, build_sessions
from kwamz_pipeline.r2 import ObjectStore, upload_tree

log = logging.getLogger(__name__)

UPLOADS_PREFIX = "exports/uploads"
# Uploads are deleted as soon as they are processed; ones that failed (kept for a retry)
# are deleted by an R2 lifecycle rule this many days after upload (`expire_uploads`).
UPLOAD_EXPIRY_DAYS = 30
UPLOAD_EXPIRY_RULE = "expire-export-uploads"
PLAYS_PREFIX = "exports/plays"
SESSIONS_PREFIX = "exports/sessions"

# Plays shorter than this don't go into training sessions (a scrobble-like threshold,
# matching what ListenBrainz listens mean). They stay in the plays file for evaluation.
MIN_SESSION_PLAY_MS = 30_000
# Commit resolver progress (songs rows, lookup cache) and the progress counter this often.
PROGRESS_EVERY = 100

PLAYS_SCHEMA = pa.schema(
    [
        ("user_hash", pa.string()),
        ("source", pa.string()),
        ("ts", pa.timestamp("ms", tz="UTC")),  # play start
        ("ms_played", pa.int64()),
        ("artist", pa.string()),
        ("title", pa.string()),
        ("album", pa.string()),
        ("end_reason", pa.string()),
        ("start_reason", pa.string()),
        ("skipped", pa.bool_()),
        ("song_id", pa.string()),
        ("recording_mbid", pa.string()),
        ("artist_mbid", pa.string()),
        ("playable", pa.bool_()),  # resolved to a song with an Apple Music ID
    ]
)


class Resolver(Protocol):
    """The part of `kwamz_core.resolver.SongResolver` an import needs."""

    def resolve(self, artist: str, title: str, duration_ms: int | None = None) -> Resolution: ...


@dataclass(frozen=True, slots=True)
class StoredPlay:
    """A play with its resolved song, as kept in a plays file."""

    source: Source
    ts: int  # unix ms
    ms_played: int
    artist: str
    title: str
    album: str | None
    end_reason: str
    start_reason: str
    skipped: bool
    song_id: str | None
    recording_mbid: str | None
    artist_mbid: str | None
    playable: bool


def app_user(training_id: UUID) -> str:
    """What gets hashed for an app user. The prefix keeps app users apart from
    ListenBrainz user names, which share the hash key."""
    return f"kwamz:{training_id}"


# --- parse ----------------------------------------------------------------------


def parse_export(
    found: ExportFiles, source: Source, user: str
) -> tuple[list[Play], dict[str, int]]:
    contents = found.contents(source)
    if source == Source.SPOTIFY:
        s_stats = SpotifyStats()
        try:
            plays = list(parse_spotify(contents, user, s_stats))
        except ValueError as exc:
            raise ExportError("A Spotify history file couldn't be read.") from exc
        return plays, asdict(s_stats)
    a_stats = AppleStats()
    daily: list[bytes] = []
    for name, content in sorted(found.apple_daily_tracks):
        try:
            content.decode("utf-8-sig")
        except UnicodeDecodeError:
            log.warning("Ignoring %s: it isn't UTF-8 text", name)
            continue
        daily.append(content)
    try:
        plays = list(parse_apple(contents, user, a_stats, daily))
    except (ValueError, UnicodeDecodeError) as exc:
        raise ExportError("The Apple Play Activity file couldn't be read.") from exc
    return plays, asdict(a_stats)


# --- resolve --------------------------------------------------------------------


def resolve_plays(
    plays: Sequence[Play],
    resolver: Resolver,
    progress: Callable[[int, int], None] = lambda _done, _total: None,
) -> tuple[list[StoredPlay], MatchReport]:
    """Resolve each distinct artist + title once; the report counts plays."""
    hints: dict[tuple[str, str], int | None] = {}
    counts: dict[tuple[str, str], int] = {}
    for p in plays:
        key = (p.artist, p.title)
        counts[key] = counts.get(key, 0) + 1
        if hints.get(key) is None:
            hints[key] = p.duration_ms
    results: dict[tuple[str, str], Resolution] = {}
    keys = sorted(counts)
    for i, key in enumerate(keys):
        results[key] = resolver.resolve(key[0], key[1], hints[key])
        if (i + 1) % PROGRESS_EVERY == 0:
            progress(i + 1, len(keys))
    progress(len(keys), len(keys))
    report = match_report((results[k] for k in keys), (counts[k] for k in keys))

    stored: list[StoredPlay] = []
    for p in plays:
        song = results[(p.artist, p.title)].song
        stored.append(
            StoredPlay(
                source=p.source,
                ts=p.ts,
                ms_played=p.ms_played,
                artist=p.artist,
                title=p.title,
                album=p.album,
                end_reason=str(p.end_reason),
                start_reason=p.start_reason,
                skipped=p.skipped,
                song_id=str(song.id) if song else None,
                recording_mbid=str(song.mbid) if song and song.mbid else None,
                artist_mbid=str(song.artist_mbid) if song and song.artist_mbid else None,
                playable=bool(song and song.apple_id),
            )
        )
    return stored, report


# --- plays files ------------------------------------------------------------------


def write_plays(plays: Sequence[StoredPlay], user_hash: str, path: Path) -> None:
    columns: dict[str, list[Any]] = {f.name: [] for f in fields(StoredPlay)}
    for p in plays:
        for name in columns:
            columns[name].append(getattr(p, name))
    columns["source"] = [str(s) for s in columns["source"]]
    arrays = [
        pa.array([user_hash] * len(plays), pa.string()),
        *(pa.array(columns[f.name], f.type) for f in PLAYS_SCHEMA if f.name != "user_hash"),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_arrays(arrays, schema=PLAYS_SCHEMA), path)


def read_plays(path: Path) -> list[StoredPlay]:
    table = pq.read_table(path, schema=PLAYS_SCHEMA)
    table = table.set_column(
        table.schema.get_field_index("ts"), "ts", table.column("ts").cast(pa.int64())
    )
    rows = table.drop_columns(["user_hash"]).to_pylist()
    return [StoredPlay(**{**row, "source": Source(row["source"])}) for row in rows]


# --- sessions -----------------------------------------------------------------------


@dataclass(slots=True)
class SessionsResult:
    plays_total: int = 0  # across all of the user's imports
    dedupe: DedupeStats = field(default_factory=DedupeStats)
    short_plays: int = 0  # under MIN_SESSION_PLAY_MS
    without_mbid: int = 0
    listens_kept: int = 0
    sessions: int = 0
    r2_prefix: str = ""


def rebuild_sessions(
    plays: Sequence[StoredPlay],
    user: str,
    *,
    user_key: bytes,
    store: ObjectStore,
    workdir: Path,
) -> SessionsResult:
    """Replace the user's sessions under `exports/sessions/<user_hash>/`."""
    user_hash = UserHasher(user_key, 1)(user)[0]
    result = SessionsResult(plays_total=len(plays), r2_prefix=f"{SESSIONS_PREFIX}/{user_hash}")
    unique = dedupe(plays, song_key=lambda p: p.song_id, stats=result.dedupe)
    listens: list[Listen] = []
    for p in unique:
        if p.ms_played < MIN_SESSION_PLAY_MS:
            result.short_plays += 1
        elif p.recording_mbid is None:
            result.without_mbid += 1
        else:
            listens.append(Listen(user, p.ts // 1000, p.recording_mbid, p.artist_mbid))

    out = workdir / "sessions-out"
    shutil.rmtree(out, ignore_errors=True)
    stats = build_sessions(listens, out, user_key=user_key, buckets=1)
    result.listens_kept, result.sessions = stats.listens_kept, stats.sessions
    report = {**asdict(result), **{f"sessions_{k}": v for k, v in asdict(stats).items()}}
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    old = set(store.list_keys(f"{result.r2_prefix}/"))
    new = set(upload_tree(store, out, result.r2_prefix))
    store.delete(sorted(old - new))
    return result


# --- one import ----------------------------------------------------------------------


@dataclass(slots=True)
class ImportOutcome:
    report: MatchReport
    plays_key: str
    stats: dict[str, Any]


def process_export(
    found: ExportFiles,
    source: Source,
    *,
    import_id: UUID,
    user: str,
    resolver: Resolver,
    user_key: bytes,
    store: ObjectStore,
    workdir: Path,
    other_plays_keys: Iterable[str] = (),
    progress: Callable[[int, int], None] = lambda _done, _total: None,
) -> ImportOutcome:
    """Everything an import does apart from bookkeeping in the `imports` table."""
    plays, parse_stats = parse_export(found, source, user)
    if not plays and parse_stats.get("no_artist_found", 0) > parse_stats.get("unusable", 0):
        raise ExportError(
            "The Apple Play Activity file has no artist names. Upload the whole Apple export"
            " ZIP, which also has the Daily Tracks file the artists come from."
        )
    if not plays:
        raise ExportError(f"No music plays were found in the {source.title()} history files.")
    stored, report = resolve_plays(plays, resolver, progress)

    user_hash = UserHasher(user_key, 1)(user)[0]
    plays_key = f"{PLAYS_PREFIX}/{user_hash}/{import_id}.parquet"
    plays_path = workdir / "plays.parquet"
    write_plays(stored, user_hash, plays_path)
    store.upload(plays_path, plays_key)

    everything = list(stored)
    for i, key in enumerate(other_plays_keys):
        path = workdir / f"other-{i}.parquet"
        store.download(key, path)
        everything.extend(read_plays(path))
    sessions = rebuild_sessions(everything, user, user_key=user_key, store=store, workdir=workdir)
    stats = {
        "parse": parse_stats,
        "match": report.model_dump(mode="json"),
        "sessions": asdict(sessions),
    }
    return ImportOutcome(report, plays_key, stats)


class LifecycleBucket(Protocol):
    def ensure_expiry(self, rule_id: str, prefix: str, days: int) -> bool: ...


def expire_uploads(bucket: LifecycleBucket, days: int = UPLOAD_EXPIRY_DAYS) -> bool:
    """Idempotently make the bucket delete uploads `days` after they were uploaded.

    The rule only matches keys under `exports/uploads/` (the trailing slash matters), so
    plays and sessions are never expired. Returns whether the bucket's rules changed.
    """
    return bucket.ensure_expiry(UPLOAD_EXPIRY_RULE, f"{UPLOADS_PREFIX}/", days)


def upload_key(import_id: UUID) -> str:
    return f"{UPLOADS_PREFIX}/{import_id}.zip"


def _set_progress(conn: psycopg.Connection, import_id: UUID, done: int, total: int) -> None:
    conn.execute(
        "update imports set stats = stats || %s where id = %s",
        (Jsonb({"progress": {"songs_done": done, "songs_total": total}}), import_id),
    )
    conn.commit()


def run_import(
    conn: psycopg.Connection,
    import_id: UUID,
    archive: Path | None,
    *,
    resolver: Resolver,
    user_key: bytes,
    store: ObjectStore,
    workdir: Path,
) -> str:
    """Process one `imports` row and record the outcome on it. Returns the final status.

    `archive` is the export on disk; None downloads the web upload
    (`exports/uploads/<id>.zip`), which is deleted once the import succeeds and kept
    for a retry if it fails. Commits on `conn` as it goes.
    """
    row = conn.execute(
        "select i.source, u.training_id, i.user_id, i.r2_key from imports i"
        " join users u on u.id = i.user_id where i.id = %s",
        (import_id,),
    ).fetchone()
    if row is None:
        raise LookupError(f"import {import_id} not found")
    source, training_id, user_id, r2_key = Source(row[0]), row[1], row[2], row[3]
    conn.execute(
        "update imports set status = 'processing', error = null, stats = '{}' where id = %s",
        (import_id,),
    )
    conn.commit()
    workdir.mkdir(parents=True, exist_ok=True)
    try:
        if archive is None:
            if r2_key is None:
                raise ExportError("The upload is no longer available; please upload it again.")
            archive = workdir / "upload.zip"
            if r2_key not in store.list_keys(r2_key):  # e.g. expired after 30 days
                raise ExportError("The upload is no longer available; please upload it again.")
            store.download(r2_key, archive)
        found = find_export_files(archive)
        others = [
            key
            for (key,) in conn.execute(
                "select plays_r2_key from imports where user_id = %s and id <> %s"
                " and status = 'done' and plays_r2_key is not null order by created_at",
                (user_id, import_id),
            ).fetchall()
        ]
        outcome = process_export(
            found,
            source,
            import_id=import_id,
            user=app_user(training_id),
            resolver=resolver,
            user_key=user_key,
            store=store,
            workdir=workdir,
            other_plays_keys=others,
            progress=lambda done, total: _set_progress(conn, import_id, done, total),
        )
    except Exception as exc:
        conn.rollback()
        message = (
            str(exc)
            if isinstance(exc, ExportError)
            else "Something went wrong while processing this export. The owner can retry it."
        )
        if not isinstance(exc, ExportError):
            log.exception("import %s failed", import_id)
        conn.execute(
            "update imports set status = 'failed', error = %s, finished_at = now() where id = %s",
            (message, import_id),
        )
        conn.commit()
        return "failed"

    report = outcome.report
    conn.execute(
        "update imports set status = 'done', total_rows = %s, matched_rows = %s,"
        " playable_rows = %s, plays_r2_key = %s, stats = stats || %s, error = null,"
        " finished_at = now() where id = %s",
        (
            report.total,
            report.matched,
            report.on_apple,
            outcome.plays_key,
            Jsonb(outcome.stats),
            import_id,
        ),
    )
    conn.commit()
    if r2_key is not None:
        store.delete([r2_key])
        conn.execute("update imports set r2_key = null where id = %s", (import_id,))
        conn.commit()
    return "done"
