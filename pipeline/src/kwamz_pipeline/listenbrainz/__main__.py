"""CLI: `uv run python -m kwamz_pipeline.listenbrainz {spark,spark-compact,artists,...} ...`.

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
from typing import TYPE_CHECKING

import pyarrow.parquet as pq

from kwamz_pipeline.listenbrainz.listens import Window

if TYPE_CHECKING:
    from kwamz_pipeline.r2 import Uploader

USER_KEY_ENV = "LISTENBRAINZ_USER_HASH_KEY"
# `spark` exits with this when the dump doesn't look as expected or has left the mirror
# (spark.DumpFormatError, spark.DumpGone): retrying won't help.
FORMAT_ERROR_EXIT = 3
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


def _window(args: argparse.Namespace) -> Window:
    window = default_window(datetime.now(UTC).date())
    return Window(
        _day(args.start) if args.start else window.start,
        _day(args.end) if args.end else window.end,
    )


def cmd_spark(args: argparse.Namespace) -> None:
    import shutil

    from kwamz_pipeline.listenbrainz import dumps, spark
    from kwamz_pipeline.net import make_client
    from kwamz_pipeline.r2 import R2Uploader

    logging.basicConfig(level=logging.WARNING)
    key = _user_key()
    # Only the compact copy is uploaded, once every piece is done.
    uploader = None if args.no_upload else R2Uploader.from_env()
    args.out.mkdir(parents=True, exist_ok=True)
    spark.clear_temp(args.out)
    fetch = dumps.curl_fetch if shutil.which("curl") else None
    with make_client(timeout=120) as client:
        # A run stays on the dump it started with, even once a newer one is out.
        url = args.url or spark.pinned_url(args.out) or spark.latest_spark_url(client)
        print(f"processing {url} piece by piece, newest first", file=sys.stderr)
        try:
            result = spark.run(
                client,
                url,
                args.out,
                _window(args),
                user_key=key,
                connections=args.connections,
                min_mapped=args.min_mapped,
                limit=args.pieces,
                progress=lambda line: print(line, file=sys.stderr, flush=True),
                fetch=fetch,
            )
        except (spark.DumpFormatError, spark.DumpGone) as error:
            # Not worth retrying: it needs a look. The download helper stops on this.
            print(f"stopped: {error}", file=sys.stderr)
            sys.exit(FORMAT_ERROR_EXIT)
    done = len(spark.done_pieces(args.out))
    print(
        json.dumps(
            {"processed": len(result.processed), "pieces_done": done, "pieces": result.total}
        )
    )
    if done >= result.total:
        print(spark.finalize(args.out, _window(args), pieces_total=result.total).to_json())
        _compact(args.out, uploader)


def _compact(out: Path, uploader: "Uploader | None") -> None:
    from kwamz_pipeline.listenbrainz import compact

    report = compact.build(
        out, uploader=uploader, progress=lambda line: print(line, file=sys.stderr, flush=True)
    )
    print(report.to_json())


def cmd_spark_finalize(args: argparse.Namespace) -> None:
    from kwamz_pipeline.listenbrainz import spark

    print(spark.finalize(args.out, _window(args)).to_json())


def cmd_spark_compact(args: argparse.Namespace) -> None:
    from kwamz_pipeline.listenbrainz import spark
    from kwamz_pipeline.r2 import R2Uploader

    uploader = None
    if not args.no_upload:
        done, total = len(spark.done_pieces(args.out)), spark.pieces_total(args.out)
        if total is None or done < total:
            sys.exit(f"only {done}/{total or '?'} pieces done: rerun with --no-upload to try it")
        uploader = R2Uploader.from_env()
    _compact(args.out, uploader)


def cmd_sessions(args: argparse.Namespace) -> None:
    from kwamz_pipeline.listenbrainz.run import process_dump
    from kwamz_pipeline.r2 import R2Uploader

    window = _window(args)
    uploader = None if args.no_upload else R2Uploader.from_env()
    report = process_dump(
        args.dump,
        args.out,
        window,
        user_key=_user_key(),
        uploader=uploader,
        delete_dump=not args.keep_dump,
        buckets=args.buckets,
        min_kept=args.min_kept,
    )
    print(report.to_json())


def cmd_artists(args: argparse.Namespace) -> None:
    import psycopg

    from kwamz_pipeline.listenbrainz.artists import (
        ArtistSource,
        DumpArtists,
        ListenBrainzSimilar,
        MusicBrainz,
        ingest_artists,
    )
    from kwamz_pipeline.net import make_client

    counts = pq.read_table(args.counts).to_pylist()
    mbids = [r["artist_mbid"] for r in counts if r["listens"] >= args.min_listens][: args.top]
    db_url = os.environ.get("DATABASE_URL")
    if not db_url:
        sys.exit("DATABASE_URL is not set")
    with make_client() as http, psycopg.connect(db_url) as conn:
        source: ArtistSource = (
            DumpArtists.load(args.mb_tags, args.names) if args.mb_tags else MusicBrainz(http)
        )
        stats = ingest_artists(conn, mbids, source, ListenBrainzSimilar(http), refresh=args.refresh)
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

    window_help = f"YYYY-MM-DD, inclusive (default: {EARLIEST_LISTEN}, i.e. all listens)"

    p = sub.add_parser(
        "spark",
        help="fetch + sessionise the spark dump piece by piece (newest first), upload to R2",
    )
    p.add_argument("--url", help="exact spark .tar URL (default: the run's dump, else the newest)")
    p.add_argument("--out", type=Path, default=Path("data/listenbrainz/spark"))
    p.add_argument("--start", help=window_help)
    p.add_argument("--end", help="YYYY-MM-DD, exclusive (default: today)")
    p.add_argument("--connections", type=int, default=4, help="parallel range requests")
    p.add_argument(
        "--min-mapped",
        type=float,
        default=0.5,
        help="stop if a piece has fewer listens with a recording MBID than this share",
    )
    p.add_argument("--pieces", type=int, help="stop after this many pieces (default: all)")
    p.add_argument(
        "--no-upload",
        action="store_true",
        help="don't upload the compact copy at the end (the sessions themselves never are)",
    )
    p.set_defaults(func=cmd_spark)

    p = sub.add_parser(
        "spark-finalize", help="total the counts of the pieces done so far (+ report.json)"
    )
    p.add_argument("--out", type=Path, default=Path("data/listenbrainz/spark"))
    p.add_argument("--start", help=window_help)
    p.add_argument("--end", help="YYYY-MM-DD, exclusive (default: today)")
    p.set_defaults(func=cmd_spark_finalize)

    p = sub.add_parser(
        "spark-compact",
        help="the small copy of the sessions for R2 (songs as numbers; under 10 GB)",
    )
    p.add_argument("--out", type=Path, default=Path("data/listenbrainz/spark"))
    p.add_argument(
        "--no-upload", action="store_true", help="only build it (works before every piece is done)"
    )
    p.set_defaults(func=cmd_spark_compact)

    p = sub.add_parser(
        "sessions",
        help="filter + sessionise a JSON listens dump (only client-submitted MBIDs; use spark)",
    )
    p.add_argument("dump", type=Path, help="listens dump .tar.zst")
    p.add_argument("--out", type=Path, default=Path("data/listenbrainz/out"))
    p.add_argument(
        "--start", help=f"YYYY-MM-DD, inclusive (default: {EARLIEST_LISTEN}, i.e. all listens)"
    )
    p.add_argument("--end", help="YYYY-MM-DD, exclusive (default: today)")
    p.add_argument("--buckets", type=int, default=256, help="user buckets (memory vs files)")
    p.add_argument("--no-upload", action="store_true", help="skip the R2 upload")
    p.add_argument("--keep-dump", action="store_true", help="don't delete the dump")
    p.add_argument(
        "--min-kept",
        type=float,
        default=0.5,
        help="upload and delete the dump only if at least this share of lines was kept",
    )
    p.set_defaults(func=cmd_sessions)

    p = sub.add_parser("artists", help="MusicBrainz tags + similar artists into the DB")
    p.add_argument("counts", type=Path, help="artist_counts.parquet from `sessions`")
    p.add_argument("--top", type=int, default=50_000, help="most-listened artists to fetch")
    p.add_argument("--min-listens", type=int, default=1)
    p.add_argument("--refresh", action="store_true", help="refetch artists already done")
    p.add_argument(
        "--mb-tags",
        type=Path,
        help="MusicBrainz names + tags from this artist_tags.parquet instead of the API",
    )
    p.add_argument(
        "--names", type=Path, help="with --mb-tags: items.parquet of a model index, for the"
        " names of artists without tags",
    )  # fmt: skip
    p.set_defaults(func=cmd_artists)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
