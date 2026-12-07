"""CLI: `uv run python -m kwamz_pipeline.discogs styles <discogs folder> --musicbrainz
<dump folder> [--out FILE]`.

The Discogs folder holds one month's releases and masters dumps, from
https://data.discogs.com/ (README.md, "Label filter"); the MusicBrainz folder the core
dump (mbdump.tar.bz2), only read.
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from time import monotonic


def cmd_styles(args: argparse.Namespace) -> None:
    from kwamz_pipeline.discogs.styles import extract_styles

    started = monotonic()
    print(f"counting Discogs styles in {args.folder}", file=sys.stderr)
    report = extract_styles(args.folder, args.musicbrainz, args.out)
    print(json.dumps(asdict(report) | {"seconds": round(monotonic() - started)}, indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="kwamz_pipeline.discogs")
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("styles", help="Discogs styles per MusicBrainz artist")
    s.add_argument("folder", type=Path, help="holds discogs_*_releases/masters.xml.gz")
    s.add_argument("--musicbrainz", type=Path, required=True, help="folder holding mbdump.tar.bz2")
    s.add_argument("--out", type=Path, help="default: <folder>/artist_styles.parquet")
    s.set_defaults(func=cmd_styles)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
