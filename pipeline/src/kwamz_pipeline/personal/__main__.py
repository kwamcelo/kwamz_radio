"""CLI: `uv run python -m kwamz_pipeline.personal playlists|replays <export folder> [--out DIR]`.

Turns the owner's Apple Music playlists into `<out>/playlists.json`, and the songs they
play to the end again and again into `<out>/replays.json` (default data/personal,
git-ignored), which the API reads with ITEM2VEC_PERSONAL_DIR. Runs offline: nothing is
uploaded or looked up. See README.md ("Personal playlists", "Replays count as likes").
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from kwamz_pipeline.personal import PersonalExportError, read_playlists
from kwamz_pipeline.personal.replays import MIN_DAYS, read_replays


def cmd_playlists(args: argparse.Namespace) -> None:
    try:
        playlists, report = read_playlists(args.export)
    except PersonalExportError as exc:
        sys.exit(str(exc))
    path = playlists.save(args.out)
    print(json.dumps(asdict(report) | {"written": str(path)}, indent=2))


def cmd_replays(args: argparse.Namespace) -> None:
    try:
        replays, report = read_replays(args.export, args.min_days)
    except PersonalExportError as exc:
        sys.exit(str(exc))
    path = replays.save(args.out)
    print(json.dumps(asdict(report) | {"written": str(path)}, indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m kwamz_pipeline.personal")
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("playlists", help="the owner's playlists → playlists.json")
    p.add_argument("export", type=Path, help="Apple Media Services export folder")
    p.add_argument("--out", type=Path, default=Path("data/personal"))
    p.set_defaults(func=cmd_playlists)
    p = sub.add_parser("replays", help="songs played to the end on many days → replays.json")
    p.add_argument("export", type=Path, help="Apple Media Services export folder")
    p.add_argument("--out", type=Path, default=Path("data/personal"))
    p.add_argument("--min-days", type=int, default=MIN_DAYS, help="days with a full play")
    p.set_defaults(func=cmd_replays)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
