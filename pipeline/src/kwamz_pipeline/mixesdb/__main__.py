"""CLI: `uv run python -m kwamz_pipeline.mixesdb {pages,fetch,status,parse,match,update}`.

    pages   mix page URLs from the sitemap -> <cache>/pages.parquet
    fetch   mix pages into the cache, one request every 4 s (resumable);
            `fetch --all` is the full crawl, newest mixes first
    status  how much of the full crawl is cached
    parse   cached mix pages -> <cache>/<date>/tracklists.parquet
    match   tracks -> model songs -> matches.parquet, sessions/, report.json
    update  parse + match whatever is cached so far into <cache>/<today>, and point
            <cache>/latest at it (keeps the last 3 days' folders)

The cache defaults to data/mixesdb in the repo root, wherever this runs from. Tracklists
are CC BY-SA 3.0 US: see docs/data.md ("MixesDB tracklists") for the attribution duty.
"""

import argparse
import fcntl
import gzip
import json
import logging
import os
import re
import shutil
import sys
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING
from urllib.parse import quote

import pyarrow as pa
import pyarrow.parquet as pq

from kwamz_pipeline.mixesdb.fetch import (
    BASE,
    BadPage,
    Disallowed,
    Fetcher,
    FetchFailed,
    PageFailed,
    Refused,
    make_client,
)
from kwamz_pipeline.mixesdb.sitemap import MIX_TITLE, MixPage, mix_pages, sitemap_urls

if TYPE_CHECKING:
    from kwamz_pipeline.mixesdb.parse import Mix

SOURCE = "MixesDB"
LICENCE = "CC BY-SA 3.0 US"
LICENCE_URL = "https://creativecommons.org/licenses/by-sa/3.0/us/"
PAGES_FILE = "pages.parquet"
TRACKLISTS_FILE = "tracklists.parquet"
FAILED_FILE = "failed.json"  # url -> runs it failed in; BAD_AFTER runs = known-bad
BAD_AFTER = 3
DONE_FILE = "CRAWL_DONE"  # written once every page is cached or known-bad
STOPPED_FILE = "CRAWL_STOPPED"  # written when the site refused us: not restarted
LATEST = "latest"
KEEP_DAYS = 3  # dated update folders kept
EXIT_BUSY = 75  # another process is fetching (EX_TEMPFAIL): launchd tries again later
# One lock per computer, not per cache: two caches must not double the request rate.
LOCK_PATH = Path.home() / "Library" / "Caches" / "music-tracklists-mixesdb.lock"
_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_LINK = re.compile(r'href="(/w/[^"#?]+)"')
PAGES_SCHEMA = pa.schema([("url", pa.string()), ("title", pa.string()), ("date", pa.string())])
TRACKLISTS_SCHEMA = pa.schema(
    [
        ("mix_id", pa.int64()),
        ("mix_title", pa.string()),
        ("url", pa.string()),  # the source page, for attribution
        ("date", pa.string()),
        ("position", pa.int32()),
        ("artist", pa.string()),
        ("title", pa.string()),
    ]
)


def repo_root(start: Path = Path(__file__)) -> Path:
    """The uv workspace root above this file (else the current directory)."""
    for folder in start.resolve().parents:
        project = folder / "pyproject.toml"
        if project.exists() and "[tool.uv.workspace]" in project.read_text():
            return folder
    return Path.cwd()


DEFAULT_CACHE = repo_root() / "data" / "mixesdb"


def _fetcher(cache: Path, *, persistent: bool = False) -> Fetcher:
    """`persistent`: network errors and 429 back off forever instead of failing."""
    return Fetcher(cache, make_client(), retries=None if persistent else 6)


def _err(line: str) -> None:
    print(f"{datetime.now(UTC):%Y-%m-%d %H:%M:%S} {line}", file=sys.stderr, flush=True)


def _write_json(path: Path, value: object) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(tmp, path)


def host_lock() -> int | None:
    """This computer's MixesDB lock, held by every command that makes requests; None when
    another process holds it. The OS drops it when the process dies."""
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(LOCK_PATH, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    return fd


def write_pages(fetcher: Fetcher, refresh: bool = False) -> list[MixPage]:
    pages = list(mix_pages(sitemap_urls(fetcher, refresh=refresh)))
    table = pa.table(
        {
            "url": [p.url for p in pages],
            "title": [p.title for p in pages],
            "date": [p.date for p in pages],
        },
        schema=PAGES_SCHEMA,
    )
    fetcher.cache.mkdir(parents=True, exist_ok=True)
    tmp = fetcher.cache / f"{PAGES_FILE}.tmp"
    pq.write_table(table, tmp)
    os.replace(tmp, fetcher.cache / PAGES_FILE)
    return pages


def read_pages(fetcher: Fetcher) -> list[MixPage]:
    path = fetcher.cache / PAGES_FILE
    if not path.exists():
        return write_pages(fetcher)
    t = pq.read_table(path).to_pydict()
    return [MixPage(*row) for row in zip(t["url"], t["title"], t["date"], strict=True)]


def newest_first(pages: list[MixPage]) -> list[MixPage]:
    """Mixes by date, newest first, so recent music arrives early. Unknown parts sort as
    zeros ("2025-XX-XX" after every dated 2025 mix, "199X" as 1990); ties by title."""
    by_title = sorted(pages, key=lambda p: p.title)
    return sorted(by_title, key=lambda p: p.date.replace("X", "0"), reverse=True)


def category_url(name: str) -> str:
    return f"{BASE}/w/" + quote(f"Category:{name.strip().replace(' ', '_')}", safe=":()',!")


def category_mixes(fetcher: Fetcher, name: str) -> list[MixPage]:
    """The mixes linked from a category's first page (later pages need `?title=`, which
    robots.txt refuses)."""
    body = fetcher.get(category_url(name))
    if body is None:
        return []
    links = (BASE + path for path in _LINK.findall(body.decode(errors="replace")))
    return list(mix_pages(links))


def select(
    fetcher: Fetcher,
    pages: list[MixPage],
    artists: list[str],
    categories: list[str],
    since: int | None,
) -> list[MixPage]:
    """Artists' own mixes (titles naming them, their category), then the categories'
    mixes dated `since` or later."""
    from kwamz_pipeline.mixesdb.match import mentions

    chosen: list[MixPage] = []
    if artists:
        chosen += [p for p, hit in zip(pages, mentions([p.title for p in pages], artists),
                                       strict=True) if hit]  # fmt: skip
        for artist in artists:
            chosen += category_mixes(fetcher, artist)
    for name in categories:
        chosen += [
            p
            for p in category_mixes(fetcher, name)
            if since is None or (p.date[:4].isdigit() and int(p.date[:4]) >= since)
        ]
    return list(mix_pages(p.url for p in chosen))


def _list(text: str | None) -> list[str]:
    return [s.strip() for s in (text or "").split(",") if s.strip()]


def _with_host_lock() -> int:
    lock = host_lock()
    if lock is None:
        _err(f"another process is fetching from MixesDB ({LOCK_PATH})")
        sys.exit(EXIT_BUSY)
    return lock


def cmd_pages(args: argparse.Namespace) -> None:
    lock = _with_host_lock()
    try:
        pages = write_pages(_fetcher(args.cache), refresh=args.refresh)
    finally:
        os.close(lock)
    print(f"{len(pages):,} mix pages -> {args.cache / PAGES_FILE}")


class Failures:
    """Pages that failed, by how many runs they failed in (<cache>/failed.json). After
    BAD_AFTER runs a page is known-bad and no longer tried."""

    def __init__(self, cache: Path) -> None:
        self.path = cache / FAILED_FILE
        self.runs: dict[str, int] = json.loads(self.path.read_text()) if self.path.exists() else {}

    def known_bad(self, url: str) -> bool:
        return self.runs.get(url, 0) >= BAD_AFTER

    def record(self, url: str, *, hopeless: bool = False) -> None:
        self.runs[url] = BAD_AFTER if hopeless else self.runs.get(url, 0) + 1
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(self.path, self.runs)

    def clear(self, url: str) -> None:
        if self.runs.pop(url, None) is not None:
            _write_json(self.path, self.runs)


def fetch_pages(fetcher: Fetcher, chosen: list[MixPage], every: int = 25) -> dict[str, int]:
    """Fetch every chosen page not cached yet and not known-bad. A page that keeps failing
    is recorded and left for the next run; a refusal (401/403, robots.txt) is raised."""
    failures = Failures(fetcher.cache)
    todo = [p for p in chosen if not fetcher.is_cached(p.url) and not failures.known_bad(p.url)]
    bad = sum(failures.known_bad(p.url) for p in chosen)
    _err(f"{len(chosen):,} mix pages chosen, {len(chosen) - len(todo) - bad:,} already "
         f"cached, {bad:,} known-bad")  # fmt: skip
    started, missing, failed = monotonic(), 0, 0
    for done, page in enumerate(todo, start=1):
        try:
            if fetcher.get(page.url) is None:
                missing += 1
            failures.clear(page.url)
        except BadPage as exc:
            failures.record(page.url, hopeless=True)
            bad += 1
            _err(f"known-bad: {exc}")
        except PageFailed as exc:
            failures.record(page.url)
            if failures.known_bad(page.url):
                bad += 1
                _err(f"known-bad after {BAD_AFTER} runs: {exc}")
            else:
                failed += 1
                _err(f"left for the next run: {exc}")
        if done % every == 0 or done == len(todo):
            left = (monotonic() - started) / done * (len(todo) - done)
            _err(f"fetched {done:,}/{len(todo):,} ({missing} missing, {failed} failed, "
                 f"{bad} known-bad), ~{left / 3600:.1f} h left")  # fmt: skip
    return {"chosen": len(chosen), "fetched": len(todo), "missing": missing, "failed": failed,
            "known_bad": bad, "requests": fetcher.requests}  # fmt: skip


def cmd_fetch(args: argparse.Namespace) -> None:
    artists, categories = _list(args.only_artists), _list(args.categories)
    if args.all == bool(artists or categories):
        sys.exit("give either --all or --only-artists/--categories")
    if args.all:
        for name, why in ((STOPPED_FILE, "the site refused us"), (DONE_FILE, "it is done")):
            if (args.cache / name).exists():
                _err(f"not crawling: {why} ({args.cache / name})")
                return  # exit 0: launchd leaves it stopped
    lock = _with_host_lock()
    try:
        _fetch(args, artists, categories)
    finally:
        os.close(lock)


def _fetch(args: argparse.Namespace, artists: list[str], categories: list[str]) -> None:
    fetcher = _fetcher(args.cache, persistent=args.all)
    try:
        pages = read_pages(fetcher)
        if args.all:
            chosen = newest_first(pages)
        else:
            chosen = select(fetcher, pages, artists, categories, args.since)
        if args.limit is not None:
            chosen = chosen[: args.limit]
        report = fetch_pages(fetcher, chosen, every=100 if args.all else 25)
    except (Refused, Disallowed) as exc:
        # Exit 0 so launchd doesn't restart it: a person needs to look at this first.
        (args.cache / STOPPED_FILE).write_text(f"{datetime.now(UTC).isoformat()} {exc}\n")
        _err(f"stopped for good, the site refused us: {exc}")
        return
    except FetchFailed as exc:
        _err(f"stopped, try again later: {exc}")
        sys.exit(1)
    print(json.dumps(report), flush=True)
    if report["failed"]:
        sys.exit(1)  # pages left over: a rerun (or launchd) picks them up
    if args.all and args.limit is None:
        _write_json(args.cache / DONE_FILE, report)


def cmd_status(args: argparse.Namespace) -> None:
    pages = pq.read_table(args.cache / PAGES_FILE, columns=["url"])["url"].to_pylist()
    fetcher = Fetcher(args.cache, make_client())  # only reads the cache
    failures = Failures(args.cache)
    cached = sum(fetcher.is_cached(url) for url in pages)
    bad = sum(failures.known_bad(url) for url in pages)
    left = len(pages) - cached - bad
    stopped = args.cache / STOPPED_FILE
    why = stopped.read_text().strip() if stopped.exists() else None
    print(json.dumps({"pages": len(pages), "cached": cached, "known_bad": bad, "left": left,
                      "days_left_awake": round(left * 4 / 86400, 1),
                      "done": (args.cache / DONE_FILE).exists(), "stopped": why}))  # fmt: skip


def cached_mixes(cache: Path) -> Iterator[tuple[str, "Mix"]]:
    """Every cached mix page (an article whose title starts with a date), parsed, with
    its date as the title writes it."""
    from kwamz_pipeline.mixesdb.parse import parse_mix

    seen: set[int] = set()
    for path in sorted((cache / "pages").rglob("*.html.gz")):
        try:
            html = gzip.decompress(path.read_bytes()).decode(errors="replace")
        except (OSError, EOFError):
            continue  # unreadable: the next fetch replaces it
        if '"wgNamespaceNumber":0' not in html:
            continue
        mix = parse_mix(html)
        if mix is None or mix.mix_id in seen or not (match := MIX_TITLE.match(mix.title)):
            continue
        seen.add(mix.mix_id)
        yield match[1], mix


def parse_cache(cache: Path, out: Path, batch: int = 20_000) -> dict[str, object]:
    """Every cached mix's tracklist -> out/tracklists.parquet. Written in batches of
    mixes, so memory stays small on the full crawl, and renamed into place at the end."""
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"{TRACKLISTS_FILE}.tmp"
    mixes = lines = tracks = 0

    def empty() -> dict[str, list[object]]:
        return {name: [] for name in TRACKLISTS_SCHEMA.names}

    rows = empty()
    with pq.ParquetWriter(tmp, TRACKLISTS_SCHEMA) as writer:
        for date, mix in cached_mixes(cache):
            mixes += 1
            lines += mix.lines
            for track in mix.tracks:
                values = (mix.mix_id, mix.title, mix.url, date, track.position, track.artist,
                          track.title)  # fmt: skip
                for name, value in zip(TRACKLISTS_SCHEMA.names, values, strict=True):
                    rows[name].append(value)
            if mixes % batch == 0:
                tracks += len(rows["mix_id"])
                writer.write_table(pa.table(rows, schema=TRACKLISTS_SCHEMA))
                rows = empty()
        tracks += len(rows["mix_id"])
        writer.write_table(pa.table(rows, schema=TRACKLISTS_SCHEMA))
    os.replace(tmp, out / TRACKLISTS_FILE)
    return {"mixes": mixes, "lines": lines, "tracks": tracks, "out": str(out)}


def cmd_parse(args: argparse.Namespace) -> None:
    out = args.out or args.cache / f"{datetime.now(UTC):%Y-%m-%d}"
    print(json.dumps(parse_cache(args.cache, out)))


def match_folder(
    folder: Path, index: Path, seeds: list[str], *, recorded_as: Path | None = None
) -> dict[str, object]:
    """Match `folder`'s tracklists; `recorded_as` is the folder named in report.json when
    this one is a temporary name for it."""
    from kwamz_pipeline.mixesdb.match import (
        NameMatcher,
        curated_sessions,
        match_tracklists,
        write_sessions,
    )

    tracklists = pq.read_table(folder / TRACKLISTS_FILE)
    _err(f"loading names from {index}")
    matcher = NameMatcher.load(index)
    matches, report = match_tracklists(tracklists, matcher, seeds)
    pq.write_table(matches, folder / "matches.parquet")
    sessions = curated_sessions(matches, matcher)
    shutil.rmtree(folder / "sessions", ignore_errors=True)
    write_sessions(sessions, folder)
    report = {
        "source": SOURCE,
        "licence": LICENCE,
        "licence_url": LICENCE_URL,
        "folder": str((recorded_as or folder).resolve()),
        **report,
        "index": str(index),
        "sessions": len(set(sessions["session_id"].to_pylist())),
        "session_tracks": sessions.num_rows,
    }
    _write_json(folder / "report.json", report)
    return report


def cmd_match(args: argparse.Namespace) -> None:
    print(json.dumps(match_folder(args.folder, args.index, _list(args.seeds)), indent=2))


def cmd_update(args: argparse.Namespace) -> None:
    """parse + match on what's cached so far, built under a temporary name and renamed
    into <cache>/<today>, then point <cache>/latest at it (train with
    `--curated data/mixesdb/latest`). Safe while the crawl runs."""
    day = f"{datetime.now(UTC):%Y-%m-%d}"
    out, tmp = args.cache / day, args.cache / f".{day}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    _err(json.dumps(parse_cache(args.cache, tmp)))
    report = match_folder(tmp, args.index, _list(args.seeds), recorded_as=out)
    old = args.cache / f".{day}.old"
    shutil.rmtree(old, ignore_errors=True)
    if out.exists():
        out.rename(old)
    tmp.rename(out)
    shutil.rmtree(old, ignore_errors=True)
    link = args.cache / f".{LATEST}.tmp"
    link.unlink(missing_ok=True)
    link.symlink_to(day)
    os.replace(link, args.cache / LATEST)
    days = sorted(p for p in args.cache.iterdir() if p.is_dir() and _DAY.match(p.name))
    for stale in days[:-KEEP_DAYS]:
        shutil.rmtree(stale)
    print(json.dumps(report, indent=2))


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(prog="python -m kwamz_pipeline.mixesdb")
    parser.add_argument(
        "--cache", type=Path, default=DEFAULT_CACHE, help=f"default: {DEFAULT_CACHE}"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("pages", help="mix page URLs from the sitemap")
    p.add_argument("--refresh", action="store_true", help="refetch the sitemap")
    p.set_defaults(func=cmd_pages)

    f = sub.add_parser("fetch", help="fetch mix pages into the cache (1 request / 4 s)")
    f.add_argument("--all", action="store_true", help="the full crawl, newest mixes first")
    f.add_argument("--only-artists", help='comma-separated, e.g. "Prospa,Odeal"')
    f.add_argument("--categories", help='also these categories\' mixes, e.g. "R&B,Hip Hop"')
    f.add_argument("--since", type=int, help="categories' mixes from this year on")
    f.add_argument("--limit", type=int, help="at most this many mix pages")
    f.set_defaults(func=cmd_fetch)

    st = sub.add_parser("status", help="how much of the full crawl is cached")
    st.set_defaults(func=cmd_status)

    s = sub.add_parser("parse", help="tracklists from the cached pages")
    s.add_argument("--out", type=Path, help="default: <cache>/<today>")
    s.set_defaults(func=cmd_parse)

    m = sub.add_parser("match", help="tracks -> model songs, curated sessions and a report")
    m.add_argument("folder", type=Path, help="holds tracklists.parquet")
    m.add_argument("--index", type=Path, required=True, help="data/item2vec-index/<version>")
    m.add_argument("--seeds", help="artists to report on, comma-separated")
    m.set_defaults(func=cmd_match)

    u = sub.add_parser("update", help="parse + match what's cached so far")
    u.add_argument("--index", type=Path, required=True, help="data/item2vec-index/<version>")
    u.add_argument("--seeds", help="artists to report on, comma-separated")
    u.set_defaults(func=cmd_update)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
