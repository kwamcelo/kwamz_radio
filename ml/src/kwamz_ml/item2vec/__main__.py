"""CLI: `uv run python -m kwamz_ml.item2vec {train,publish} ...`. See README.md ("item2vec")."""

import argparse
import json
import logging
import os
import sys
from datetime import UTC, date, datetime, time
from pathlib import Path

from kwamz_ml.item2vec.train import TrainParams

DEFAULT_MODELS_DIR = Path("data/models/item2vec")


def _day(value: str) -> datetime:
    return datetime.combine(date.fromisoformat(value), time(), tzinfo=UTC)


def _database_url() -> str:
    url = os.environ.get("DATABASE_URL", "")
    if not url:
        sys.exit("DATABASE_URL is not set")
    return url


def _publish(folder: Path) -> None:
    import psycopg

    from kwamz_ml.item2vec.publish import publish
    from kwamz_ml.item2vec.train import load

    with psycopg.connect(_database_url(), autocommit=True) as conn:
        print(publish(conn, load(folder)).summary())


def cmd_train(args: argparse.Namespace) -> None:
    from kwamz_ml.item2vec.corpus import SessionCorpus, Window
    from kwamz_ml.item2vec.train import default_version, save, train

    window = Window(_day(args.start) if args.start else None, _day(args.end) if args.end else None)
    corpus = SessionCorpus(args.sessions, window)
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
    trained = train(corpus, params, args.version or default_version())
    folder = save(trained, args.models_dir)
    print(json.dumps(trained.meta["stats"]))
    print(f"saved {folder}")
    if args.publish:
        _publish(folder)


def cmd_publish(args: argparse.Namespace) -> None:
    _publish(args.model)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    defaults = TrainParams()
    parser = argparse.ArgumentParser(prog="python -m kwamz_ml.item2vec")
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train on sessions Parquet and save a model folder")
    t.add_argument("sessions", nargs="+", type=Path, help="B1 output or sessions folder(s)")
    t.add_argument("--start", help="only sessions starting on/after this date (YYYY-MM-DD)")
    t.add_argument("--end", help="only sessions starting before this date (YYYY-MM-DD)")
    t.add_argument("--version", help="model id (default item2vec-<today>)")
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

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
