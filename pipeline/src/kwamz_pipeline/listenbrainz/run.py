"""End-to-end run for one dump: filter → sessionise → report → upload to R2 → delete dump."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from kwamz_pipeline.listenbrainz.listens import ScanStats, Window, iter_listens
from kwamz_pipeline.listenbrainz.sessions import SessionStats, build_sessions
from kwamz_pipeline.r2 import Uploader, upload_tree

R2_PREFIX = "listenbrainz/sessions"
# Below this share of scanned lines kept, the run is treated as broken: nothing is
# uploaded and the dump is not deleted.
DEFAULT_MIN_KEPT = 0.5


class TooFewKept(RuntimeError):
    """The run kept too few listens to be trusted; the dump was left in place."""


@dataclass(frozen=True, slots=True)
class Report:
    dump: str
    window_start: str
    window_end: str
    lines_scanned: int
    bad_lines: int
    listens_unusable: int  # no recording MBID, user or timestamp
    listens_outside_window: int
    listens_matched: int  # recording MBID + inside window
    duplicates_dropped: int
    short_session_listens_dropped: int
    listens_kept: int
    users: int
    sessions: int
    unique_recordings: int
    unique_artists: int
    parquet_files: int
    output_bytes: int
    r2_prefix: str | None

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def dump_name(path: Path) -> str:
    name = path.name
    for suffix in (".zst", ".tar"):
        name = name.removesuffix(suffix)
    return name


def process_dump(
    dump: Path,
    out_dir: Path,
    window: Window,
    *,
    user_key: bytes,
    uploader: Uploader | None,
    delete_dump: bool = True,
    buckets: int = 256,
    min_kept: float = DEFAULT_MIN_KEPT,
) -> Report:
    """Process one dump into `out_dir/<dump name>/`; upload it and delete the dump if asked.

    The dump is deleted only after the output was written (and uploaded, if uploading),
    and only if at least `min_kept` of its lines became session listens: otherwise
    TooFewKept is raised with nothing uploaded or deleted (the report is still written).
    """
    name = dump_name(dump)
    run_dir = out_dir / name
    scan = ScanStats()
    sessions: SessionStats = build_sessions(
        iter_listens(dump, window, scan), run_dir, user_key=user_key, buckets=buckets
    )
    prefix = f"{R2_PREFIX}/{name}" if uploader is not None else None
    report = Report(
        dump=name,
        window_start=window.start.isoformat(),
        window_end=window.end.isoformat(),
        lines_scanned=scan.lines,
        bad_lines=scan.bad_lines,
        listens_unusable=scan.unusable,
        listens_outside_window=scan.outside_window,
        listens_matched=scan.matched,
        duplicates_dropped=sessions.duplicates_dropped,
        short_session_listens_dropped=sessions.short_session_listens_dropped,
        listens_kept=sessions.listens_kept,
        users=sessions.users,
        sessions=sessions.sessions,
        unique_recordings=sessions.unique_recordings,
        unique_artists=sessions.unique_artists,
        parquet_files=sessions.files,
        output_bytes=sum(p.stat().st_size for p in run_dir.rglob("*") if p.is_file()),
        r2_prefix=prefix,
    )
    (run_dir / "report.json").write_text(report.to_json() + "\n")
    kept_share = report.listens_kept / report.lines_scanned if report.lines_scanned else 0.0
    if kept_share < min_kept:
        raise TooFewKept(
            f"only {kept_share:.1%} of {report.lines_scanned:,} lines were kept "
            f"(minimum {min_kept:.0%}); nothing uploaded, {dump.name} not deleted. "
            f"See {run_dir / 'report.json'}"
        )

    if uploader is not None and prefix is not None:
        upload_tree(uploader, run_dir, prefix)
    if delete_dump:
        dump.unlink()
    return report
