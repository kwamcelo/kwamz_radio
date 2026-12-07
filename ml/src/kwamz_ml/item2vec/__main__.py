"""CLI: `uv run python -m kwamz_ml.item2vec {train,publish,resolve,coverage,index,names,
listeners} ...`.

See README.md ("item2vec").
"""

import argparse
import json
import logging
import os
import sys
from collections.abc import Iterator
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import TYPE_CHECKING

import psycopg

from kwamz_ml.item2vec.corpus import DEFAULT_CURATED_WEIGHT
from kwamz_ml.item2vec.coverage import DEFAULT_BATCH, DEFAULT_TOP
from kwamz_ml.item2vec.index import DEFAULT_INDEX_DIR, DEFAULT_WORKERS
from kwamz_ml.item2vec.listeners import DEFAULT_COMPACT
from kwamz_ml.item2vec.train import TrainParams

if TYPE_CHECKING:
    from kwamz_core.apple import DeveloperTokenProvider
    from kwamz_core.resolver import SongResolver

DEFAULT_MODELS_DIR = Path("data/models/item2vec")


def _day(value: str) -> datetime:
    return datetime.combine(date.fromisoformat(value), time(), tzinfo=UTC)


def _database_url() -> str:
    url = os.environ.get("DATABASE_URL", "")
    if not url:
        sys.exit("DATABASE_URL is not set")
    return url


def _publish(folder: Path) -> None:
    from kwamz_ml.item2vec.publish import publish
    from kwamz_ml.item2vec.train import load

    with psycopg.connect(_database_url(), autocommit=True) as conn:
        print(publish(conn, load(folder)).summary())


def cmd_train(args: argparse.Namespace) -> None:
    from kwamz_ml.item2vec.corpus import SessionCorpus, Window
    from kwamz_ml.item2vec.train import default_version, save, train

    window = Window(_day(args.start) if args.start else None, _day(args.end) if args.end else None)
    corpus = SessionCorpus(
        args.sessions, window, curated=args.curated or (), curated_weight=args.curated_weight
    )
    params = TrainParams(
        min_count=args.min_count,
        window=args.window,
        epochs=args.epochs,
        negative=args.negative,
        sample=args.sample,
        ns_exponent=args.ns_exponent,
        max_vocab=args.max_vocab,
        workers=args.workers,
        seed=args.seed,
    )
    trained = train(corpus, params, args.version or default_version(corpus=corpus))
    folder = save(trained, args.models_dir)
    print(json.dumps(trained.meta["stats"]))
    print(f"saved {folder}")
    if args.publish:
        _publish(folder)


def cmd_publish(args: argparse.Namespace) -> None:
    _publish(args.model)


def _counts(args: argparse.Namespace) -> tuple[Iterator[tuple[str, int]], str]:
    """(recording MBID, listens) from a model's vocabulary or B1's recording counts."""
    from kwamz_ml.item2vec.coverage import counts_from_model, counts_from_parquet

    if args.model is not None:
        from kwamz_ml.item2vec.train import load

        trained = load(args.model)
        return counts_from_model(trained.vectors), f"model {trained.version} vocabulary"
    return counts_from_parquet(args.counts), f"{args.counts.name}"


def _apple_tokens() -> tuple["DeveloperTokenProvider", str]:
    """Apple Music credentials and storefront from the environment (as the API reads them)."""
    from kwamz_core.apple import DeveloperTokenProvider

    team, key_id = os.environ.get("APPLE_TEAM_ID", ""), os.environ.get("APPLE_MUSICKIT_KEY_ID", "")
    key_path = os.environ.get("APPLE_MUSICKIT_PRIVATE_KEY_PATH", "")
    if not (team and key_id and key_path):
        sys.exit(
            "APPLE_TEAM_ID, APPLE_MUSICKIT_KEY_ID and APPLE_MUSICKIT_PRIVATE_KEY_PATH are needed"
        )
    tokens = DeveloperTokenProvider(team, key_id, Path(key_path).read_text())
    return tokens, os.environ.get("APPLE_MUSIC_STOREFRONT", "ca")


def make_resolver(conn: psycopg.Connection) -> "SongResolver":
    """C1's resolver with Apple Music from the environment (as the API reads it)."""
    from kwamz_core.apple import AppleMusicClient
    from kwamz_core.resolver import SongResolver

    tokens, storefront = _apple_tokens()
    return SongResolver(conn, AppleMusicClient(tokens, storefront))


def cmd_resolve(args: argparse.Namespace) -> None:
    from kwamz_ml.item2vec.coverage import coverage, link_apple_only, pending, resolve_pending, top

    def progress(line: str) -> None:
        print(line, file=sys.stderr, flush=True)

    counts, label = _counts(args)
    ranked = top(counts, args.top)
    with psycopg.connect(_database_url(), autocommit=True) as conn:
        resolver = make_resolver(conn)
        if not args.no_reverse:
            link_apple_only(conn, resolver, dict(ranked), args.batch, progress)
        todo = pending(conn, ranked)
        progress(f"{len(todo):,} of the top {len(ranked):,} recordings still to resolve")
        resolve_pending(conn, resolver, todo, args.batch, progress)
        counts, label = _counts(args)
        print(coverage(conn, counts, label).summary())


def cmd_coverage(args: argparse.Namespace) -> None:
    from kwamz_ml.item2vec.coverage import coverage

    counts, label = _counts(args)
    with psycopg.connect(_database_url()) as conn:
        print(coverage(conn, counts, label).summary())


def cmd_index(args: argparse.Namespace) -> None:
    from kwamz_core.apple import AppleMusicClient
    from kwamz_ml.item2vec.index import IsrcCache, build_index
    from kwamz_ml.item2vec.train import load

    def progress(line: str) -> None:
        print(line, file=sys.stderr, flush=True)

    model = load(args.model)
    tokens, storefront = _apple_tokens()
    apple = AppleMusicClient(tokens, storefront)
    cache = IsrcCache(args.out / f"apple-isrc-{storefront}.sqlite")
    try:
        report = build_index(
            model, args.musicbrainz, args.out, cache, apple.songs_by_isrc,
            storefront=storefront, workers=args.workers, progress=progress,
        )  # fmt: skip
    finally:
        cache.close()
    print(report.summary())


def cmd_names(args: argparse.Namespace) -> None:
    from kwamz_ml.item2vec.index import write_names

    print(f"names.parquet written for {write_names(args.index):,} songs in {args.index}")


def cmd_listeners(args: argparse.Namespace) -> None:
    from kwamz_ml.item2vec.listeners import write_listeners

    def progress(done: int, total: int) -> None:
        if done % 100 == 0 or done == total:
            logging.info("listeners: %d of %d sessions files", done, total)

    songs, found = write_listeners(args.index, args.compact, work=args.work, progress=progress)
    print(f"listeners.parquet written for {songs:,} songs ({found:,} in the sessions)")


def _source(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", type=Path, help="model folder: rank by its vocabulary counts")
    group.add_argument(
        "--counts", type=Path, help="B1 recording_counts.parquet: rank by listens in the dump"
    )


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    defaults = TrainParams()
    parser = argparse.ArgumentParser(prog="python -m kwamz_ml.item2vec")
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train on sessions Parquet and save a model folder")
    t.add_argument("sessions", nargs="+", type=Path, help="B1 output or sessions folder(s)")
    t.add_argument("--start", help="only sessions starting on/after this date (YYYY-MM-DD)")
    t.add_argument("--end", help="only sessions starting before this date (YYYY-MM-DD)")
    t.add_argument(
        "--curated",
        nargs="+",
        type=Path,
        help="curated sessions (MixesDB tracklists: data/mixesdb/<date>); never personal data",
    )
    t.add_argument(
        "--curated-weight",
        type=float,
        default=DEFAULT_CURATED_WEIGHT,
        help=f"how many times a curated session counts (default {DEFAULT_CURATED_WEIGHT:g})",
    )
    t.add_argument("--version", help="model id (default item2vec-<today>[_mixes[-wN]])")
    t.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    t.add_argument("--min-count", type=int, default=defaults.min_count)
    t.add_argument("--window", type=int, default=defaults.window)
    t.add_argument("--epochs", type=int, default=defaults.epochs)
    t.add_argument("--negative", type=int, default=defaults.negative)
    t.add_argument("--sample", type=float, default=defaults.sample)
    t.add_argument("--ns-exponent", type=float, default=defaults.ns_exponent)
    t.add_argument("--max-vocab", type=int, default=defaults.max_vocab)
    t.add_argument("--workers", type=int, default=defaults.workers)
    t.add_argument("--seed", type=int, default=defaults.seed)
    t.add_argument("--publish", action="store_true", help="also publish to DATABASE_URL when done")
    t.set_defaults(func=cmd_train)

    p = sub.add_parser("publish", help="write a saved model to songs.embedding, make it active")
    p.add_argument("model", type=Path, help="model folder, e.g. data/models/item2vec/<version>")
    p.set_defaults(func=cmd_publish)

    r = sub.add_parser(
        "resolve", help="put the most-listened recordings into songs (resumable; runs for days)"
    )
    _source(r)
    r.add_argument("--top", type=int, default=DEFAULT_TOP, help=f"default {DEFAULT_TOP:,}")
    r.add_argument("--batch", type=int, default=DEFAULT_BATCH, help="items per commit")
    r.add_argument(
        "--no-reverse", action="store_true", help="skip linking Apple-only songs by ISRC first"
    )
    r.set_defaults(func=cmd_resolve)

    c = sub.add_parser("coverage", help="share of recordings / listens with a playable song row")
    _source(c)
    c.set_defaults(func=cmd_coverage)

    i = sub.add_parser(
        "index", help="build the local song index the API searches (Apple by ISRC; resumable)"
    )
    i.add_argument("model", type=Path, help="model folder, e.g. data/models/item2vec/<version>")
    i.add_argument(
        "--musicbrainz", type=Path, required=True,
        help="folder with recordings/isrcs/redirects.parquet (kwamz_pipeline.musicbrainz)",
    )  # fmt: skip
    i.add_argument("--out", type=Path, default=DEFAULT_INDEX_DIR)
    i.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="parallel Apple requests")
    i.set_defaults(func=cmd_index)

    n = sub.add_parser(
        "names", help="add names.parquet (find seeds by title + artist) to a built index"
    )
    n.add_argument("index", type=Path, help="index folder, e.g. data/item2vec-index/<version>")
    n.set_defaults(func=cmd_names)

    ls = sub.add_parser(
        "listeners", help="add listeners.parquet (distinct users per song) to a built index"
    )
    ls.add_argument("index", type=Path, help="index folder, e.g. data/item2vec-index/<version>")
    ls.add_argument(
        "--compact", type=Path, default=DEFAULT_COMPACT,
        help="compact sessions the model was trained on (kwamz_pipeline.listenbrainz)",
    )  # fmt: skip
    ls.add_argument("--work", type=Path, help="folder for temporary files (default: system temp)")
    ls.set_defaults(func=cmd_listeners)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
