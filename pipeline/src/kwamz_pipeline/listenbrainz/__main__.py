"""CLI: `uv run python -m kwamz_pipeline.listenbrainz {download,sessions,artists} ...`.

See README.md ("ListenBrainz ingestion") for the full run.
"""

import argparse
import json
import logging
import os
import sys
from dataclasses import asdict
from datetime import UTC, date, datetime, time
from pathlib import Path

import pyarrow.parquet as pq

from kwamz_pipeline.listenbrainz.listens import Window

USER_KEY_ENV = "LISTENBRAINZ_USER_HASH_KEY"
# Keep every listen by default: B2 can still pick a period from each session's timestamps.
# Nothing real predates scrobbling (Last.fm, 2002); earlier stamps are broken device clocks.
EARLIEST_LISTEN = date(2002, 1, 1)


def _day(value: str) -> datetime:
    return datetime.combine(date.fromisoformat(value), time(), tzinfo=UTC)


def default_window(today: date) -> Window:
    """Every plausible listen: from 2002 up to (not including) today."""
    return Window(_day(EARLIEST_LISTEN.isoformat()), _day(today.isoformat()))


def _user_key() -> bytes:
    key = os.environ.get(USER_KEY_ENV, "")
    if not key:
        sys.exit(f"{USER_KEY_ENV} is not set (see .env.example)")
    return key.encode()


def cmd_download(args: argparse.Namespace) -> None:
    from time import monotonic

    from kwamz_pipeline.listenbrainz.dumps import download, latest_dump_url
    from kwamz_pipeline.net import make_client

    with make_client() as client:
        url = args.url or latest_dump_url(client, args.kind)
        print(f"downloading {url} over {args.connections} connections", file=sys.stderr)
        started = monotonic()

        def progress(have: int, total: int) -> None:
            rate = have / max(monotonic() - started, 1e-9) / 1e6
            print(
                f"\r{have / 1e9:,.1f} / {total / 1e9:,.1f} GB ({100 * have / total:.1f}%)"
                f"  {rate:.1f} MB/s this run",
                end="",
                file=sys.stderr,
                flush=True,
            )

        path = download(client, url, args.dest, connections=args.connections, progress=progress)
        print(file=sys.stderr)
        print(path)


def cmd_sessions(args: argparse.Namespace) -> None:
    from kwamz_pipeline.listenbrainz.run import process_dump
    from kwamz_pipeline.r2 import R2Uploader

    window = default_window(datetime.now(UTC).date())
    window = Window(
        _day(args.start) if args.start else window.start,
        _day(args.end) if args.end else window.end,
    )
    uploader = None if args.no_upload else R2Uploader.from_env()
    report = process_dump(
        args.dump,
        args.out,
        window,
        user_key=_user_key(),
        uploader=uploader,
        delete_dump=not args.keep_dump,
        buckets=args.buckets,
    )
    print(report.to_json())


def cmd_artists(args: argparse.Namespace) -> None:
    import psycopg

    from kwamz_pipeline.listenbrainz.artists import ListenBrainzSimilar, MusicBrainz, ingest_artists
    from kwamz_pipeline.net import make_client

    counts = pq.read_table(args.counts).to_pylist()
    mbids = [r["artist_mbid"] for r in counts if r["listens"] >= args.min_listens][: args.top]
    db_url = os.environ.get("DATABASE_URL")
    if not db_url:
        sys.exit("DATABASE_URL is not set")
    with make_client() as http, psycopg.connect(db_url) as conn:
        stats = ingest_artists(
            conn, mbids, MusicBrainz(http), ListenBrainzSimilar(http), refresh=args.refresh
        )
    print(json.dumps({"artists_requested": len(mbids), **asdict(stats)}, indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m kwamz_pipeline.listenbrainz")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("download", help="download the newest (or a given) listens dump")
    p.add_argument("--kind", choices=["full", "incremental"], default="full")
    p.add_argument("--url", help="exact .tar.zst URL instead of the newest dump")
    p.add_argument("--dest", type=Path, default=Path("data/listenbrainz/dumps"))
    p.add_argument(
        "--connections",
        type=int,
        default=4,
        help="parallel range requests (the mirror refuses more than about 6 per address)",
    )
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("sessions", help="filter + sessionise a dump, upload to R2")
    p.add_argument("dump", type=Path, help="listens dump .tar.zst")
    p.add_argument("--out", type=Path, default=Path("data/listenbrainz/out"))
    p.add_argument(
        "--start", help=f"YYYY-MM-DD, inclusive (default: {EARLIEST_LISTEN}, i.e. all listens)"
    )
    p.add_argument("--end", help="YYYY-MM-DD, exclusive (default: today)")
    p.add_argument("--buckets", type=int, default=256, help="user buckets (memory vs files)")
    p.add_argument("--no-upload", action="store_true", help="skip the R2 upload")
    p.add_argument("--keep-dump", action="store_true", help="don't delete the dump")
    p.set_defaults(func=cmd_sessions)

    p = sub.add_parser("artists", help="MusicBrainz tags + similar artists into the DB")
    p.add_argument("counts", type=Path, help="artist_counts.parquet from `sessions`")
    p.add_argument("--top", type=int, default=50_000, help="most-listened artists to fetch")
    p.add_argument("--min-listens", type=int, default=1)
    p.add_argument("--refresh", action="store_true", help="refetch artists already done")
    p.set_defaults(func=cmd_artists)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
