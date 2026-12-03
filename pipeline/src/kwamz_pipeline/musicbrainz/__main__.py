"""CLI: `uv run python -m kwamz_pipeline.musicbrainz extract <mbdump.tar.bz2> [--out DIR]`.

Download the dump first (README.md, "Song catalog"): the newest folder named in
https://data.metabrainz.org/pub/musicbrainz/data/fullexport/LATEST, file mbdump.tar.bz2.
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from time import monotonic


def cmd_extract(args: argparse.Namespace) -> None:
    from kwamz_pipeline.musicbrainz.dump import extract

    out = args.out or args.archive.parent
    started = monotonic()
    print(f"extracting {args.archive} into {out}", file=sys.stderr)
    report = extract(args.archive, out)
    print(json.dumps(asdict(report) | {"seconds": round(monotonic() - started)}, indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="kwamz_pipeline.musicbrainz")
    sub = parser.add_subparsers(dest="command", required=True)
    e = sub.add_parser("extract", help="recordings, ISRCs and redirects from mbdump.tar.bz2")
    e.add_argument("archive", type=Path)
    e.add_argument("--out", type=Path, help="output folder (default: next to the archive)")
    e.set_defaults(func=cmd_extract)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
