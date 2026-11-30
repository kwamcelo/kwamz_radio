"""CLI: `uv run python -m kwamz_pipeline.imports {run,retry,expire-uploads} ...`.

`run` imports an export straight from disk (the owner's own exports): a ZIP as
downloaded, an unzipped folder, or a single history file. One `imports` row is created
per source found, so the result also shows on the web status page.

`expire-uploads` puts the 30-day expiry rule on `exports/uploads/` in the R2 bucket
(idempotent; plays and sessions are not affected).

See README.md ("Export imports").
"""

import argparse
import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from uuid import UUID

import psycopg

from kwamz_core.resolver import MatchReport
from kwamz_pipeline.imports.archive import ExportError, find_export_files
from kwamz_pipeline.imports.job import UPLOAD_EXPIRY_DAYS, Resolver, expire_uploads, run_import
from kwamz_pipeline.imports.plays import Source
from kwamz_pipeline.r2 import DirStore, ObjectStore, R2Uploader

USER_KEY_ENV = "LISTENBRAINZ_USER_HASH_KEY"


def _env(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        sys.exit(f"{name} is not set (see .env.example)")
    return value


def _resolver(conn: psycopg.Connection) -> Resolver:
    from kwamz_core.apple import AppleMusicClient, DeveloperTokenProvider
    from kwamz_core.resolver import SongResolver

    tokens = DeveloperTokenProvider(
        _env("APPLE_TEAM_ID"),
        _env("APPLE_MUSICKIT_KEY_ID"),
        Path(_env("APPLE_MUSICKIT_PRIVATE_KEY_PATH")).read_text(),
    )
    apple = AppleMusicClient(tokens, os.environ.get("APPLE_MUSIC_STOREFRONT") or "ca")
    return SongResolver(conn, apple)


def _store(args: argparse.Namespace) -> ObjectStore:
    return DirStore(args.out) if args.no_upload else R2Uploader.from_env()


def _summary(conn: psycopg.Connection, import_id: UUID) -> dict[str, object]:
    row = conn.execute(
        "select source, status, total_rows, matched_rows, playable_rows, error, stats"
        " from imports where id = %s",
        (import_id,),
    ).fetchone()
    assert row is not None
    source, status, total, matched, playable, error, stats = row
    out: dict[str, object] = {"import_id": str(import_id), "source": source, "status": status}
    if status == "done":
        report = MatchReport(total=total, matched=matched, on_apple=playable)
        out["summary"] = report.summary()
        out["stats"] = stats
    else:
        out["error"] = error
    return out


def cmd_run(args: argparse.Namespace, conn: psycopg.Connection, resolver: Resolver) -> None:
    try:
        found = find_export_files(args.path)
    except ExportError as exc:
        sys.exit(str(exc))
    sources = [s for s in found.sources if args.source in (None, s)]
    if not sources:
        sys.exit(f"no Spotify or Apple listening history found in {args.path}")
    if conn.execute("select 1 from users where id = %s", (args.user,)).fetchone() is None:
        sys.exit(f"no app user {args.user} (sign in to the app once first)")
    store, key = _store(args), _env(USER_KEY_ENV).encode()
    for source in sources:
        row = conn.execute(
            "insert into imports (user_id, source, consent_at) values (%s, %s, now()) returning id",
            (args.user, str(source)),
        ).fetchone()
        assert row is not None
        conn.commit()
        with tempfile.TemporaryDirectory(prefix="kwamz-import-") as tmp:
            run_import(
                conn,
                row[0],
                args.path,
                resolver=resolver,
                user_key=key,
                store=store,
                workdir=Path(tmp),
            )
        print(json.dumps(_summary(conn, row[0]), indent=2))


def cmd_retry(args: argparse.Namespace, conn: psycopg.Connection, resolver: Resolver) -> None:
    store, key = _store(args), _env(USER_KEY_ENV).encode()
    with tempfile.TemporaryDirectory(prefix="kwamz-import-") as tmp:
        run_import(
            conn,
            args.import_id,
            None,
            resolver=resolver,
            user_key=key,
            store=store,
            workdir=Path(tmp),
        )
    print(json.dumps(_summary(conn, args.import_id), indent=2))


def main(argv: list[str] | None = None, resolver: Resolver | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m kwamz_pipeline.imports")
    sub = parser.add_subparsers(required=True)

    def store_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--no-upload", action="store_true", help="write to --out, not R2")
        p.add_argument("--out", type=Path, default=Path("data/imports"))

    p = sub.add_parser("run", help="import an export from disk")
    p.add_argument("path", type=Path, help="export ZIP, unzipped folder or history file")
    p.add_argument("--user", type=UUID, required=True, help="app user id (users.id)")
    p.add_argument("--source", type=Source, choices=list(Source), help="only this source")
    store_args(p)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("retry", help="rerun a failed web upload")
    p.add_argument("import_id", type=UUID)
    store_args(p)
    p.set_defaults(func=cmd_retry)

    p = sub.add_parser("expire-uploads", help="make R2 delete uploads after N days")
    p.add_argument("--days", type=int, default=UPLOAD_EXPIRY_DAYS)
    p.set_defaults(func=None)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = parser.parse_args(argv)
    if args.func is None:
        changed = expire_uploads(R2Uploader.from_env(), args.days)
        state = "set" if changed else "already set"
        print(f"lifecycle rule {state}: exports/uploads/ expires after {args.days} days")
        return
    with psycopg.connect(_env("DATABASE_URL")) as conn:
        args.func(args, conn, resolver or _resolver(conn))


if __name__ == "__main__":
    main()
