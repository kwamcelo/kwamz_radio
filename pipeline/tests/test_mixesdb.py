import gzip
import json
import os
import shutil
import subprocess
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kwamz_core.testing.song_index import write_index
from kwamz_pipeline.mixesdb import __main__ as cli
from kwamz_pipeline.mixesdb.fetch import (
    BASE,
    ROBOTS_URL,
    USER_AGENT,
    BadPage,
    Disallowed,
    Fetcher,
    FetchFailed,
    PageFailed,
    Refused,
    make_client,
    retry_after,
)
from kwamz_pipeline.mixesdb.match import (
    NameMatcher,
    curated_sessions,
    match_tracklists,
    mentions,
    write_sessions,
)
from kwamz_pipeline.mixesdb.parse import parse_mix, split_line
from kwamz_pipeline.mixesdb.robots import Robots
from kwamz_pipeline.mixesdb.sitemap import SITEMAP_INDEX, MixPage, mix_page, sitemap_urls

FIXTURES = Path(__file__).parent / "fixtures" / "mixesdb"
MIX_HTML = (FIXTURES / "mix.html").read_text()
CATEGORY_HTML = (FIXTURES / "category.html").read_text()


@pytest.fixture(autouse=True)
def lock_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The per-computer lock, moved into the test's folder."""
    path = tmp_path / "host.lock"
    monkeypatch.setattr(cli, "LOCK_PATH", path)
    return path


# The rules that matter from MixesDB's robots.txt (December 2026), trimmed.
ROBOTS_TXT = """\
User-Agent: *
Crawl-delay: 4
Disallow: /db/
Disallow: /tools/
Disallow: /*?title=
Disallow: /*?action=
Disallow: /info.php
Disallow: /w/Category:Date
Disallow: /w/Category%3AHidden_categories
Disallow: /*?*oldid=
Disallow: /sitemap.txt

User-agent: ia_archiver
User-agent: Fetch
User-agent: HTTrack
Disallow: /

# wget in its recursive mode is a frequent problem
User-agent: wget
Disallow: /

Sitemap: https://www.mixesdb.com/sitemap/sitemap-index-mixesdb.xml
"""


# --- robots.txt ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "allowed"),
    [
        ("/w/2025-05-23_-_Prospa_@_Radio_1_Big_Weekend,_Liverpool", True),
        ("/w/Category:Prospa", True),
        ("/sitemap/sitemap-index-mixesdb.xml", True),
        ("/w/api.php?action=query&list=search", False),  # the API: wildcard rule
        ("/w/index.php?title=Category:Prospa&pagefrom=2026", False),
        ("/w/index.php?foo=1&oldid=12", False),
        ("/db/anything", False),
        ("/info.php", False),  # trailing space in the rule
        ("/w/Category:Date", False),
        ("/w/Category:Hidden_categories", False),  # rule written percent-encoded
        ("/w/Category%3ADate", False),  # URL percent-encoded, rule raw
        ("/sitemap.txt", False),
    ],
)
def test_robots_wildcards_and_encodings(path: str, allowed: bool) -> None:
    assert Robots(ROBOTS_TXT, USER_AGENT).allowed(BASE + path) is allowed


def test_robots_named_bots_and_delay() -> None:
    ours = Robots(ROBOTS_TXT, USER_AGENT)
    assert ours.crawl_delay == 4
    assert not Robots(ROBOTS_TXT, "Wget/1.21").allowed(f"{BASE}/w/Anything")
    assert not Robots(ROBOTS_TXT, "HTTrack 3.0").allowed(f"{BASE}/w/Anything")
    # Our product token isn't a named bot, even though "Fetch" is a word in some UAs.
    assert ours.allowed(f"{BASE}/w/Anything")


def test_robots_longest_rule_wins_allow_breaks_ties() -> None:
    text = "User-agent: *\nDisallow: /w/\nAllow: /w/2025\nDisallow: /w/2025-01$\n"
    robots = Robots(text, USER_AGENT)
    assert not robots.allowed(f"{BASE}/w/Other")
    assert robots.allowed(f"{BASE}/w/2025-02")
    assert not robots.allowed(f"{BASE}/w/2025-01")
    assert robots.allowed(f"{BASE}/w/2025-01-02")  # `$` anchors the end


# --- fetching --------------------------------------------------------------------------


class Site:
    """A fake MixesDB: url -> (status, body, headers) answers, in order when a list."""

    def __init__(self, pages: Mapping[str, object]) -> None:
        self.pages: dict[str, object] = {ROBOTS_URL: ROBOTS_TXT, **pages}
        self.hits: list[str] = []
        self.user_agents: set[str] = set()

    def handler(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.hits.append(url)
        self.user_agents.add(request.headers["user-agent"])
        answer = self.pages.get(url, 404)
        if isinstance(answer, list):
            answer = answer.pop(0) if len(answer) > 1 else answer[0]
        if isinstance(answer, int):
            return httpx.Response(answer)
        if isinstance(answer, tuple):
            status, headers = answer
            return httpx.Response(status, headers=headers)
        body = answer if isinstance(answer, bytes) else str(answer).encode()
        return httpx.Response(200, content=body)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def fetcher_for(tmp_path: Path, site: Site, clock: Clock | None = None) -> Fetcher:
    clock = clock or Clock()
    client = make_client(httpx.MockTransport(site.handler))
    return Fetcher(tmp_path / "cache", client, clock=clock.time, sleep=clock.sleep,
                   wall=clock.time)  # fmt: skip


MIX_URL = f"{BASE}/w/2025-05-23_-_Test_DJ_@_Test_Club,_Liverpool"


def test_fetch_caches_and_never_refetches(tmp_path: Path) -> None:
    site = Site({MIX_URL: MIX_HTML})
    fetcher = fetcher_for(tmp_path, site)
    assert fetcher.get(MIX_URL) == MIX_HTML.encode()
    assert fetcher.get(MIX_URL) == MIX_HTML.encode()
    assert site.hits == [ROBOTS_URL, MIX_URL]
    assert site.user_agents == {USER_AGENT}
    # A new run (new fetcher) reads the cache without asking the site, not even robots.txt.
    again = Site({})
    assert fetcher_for(tmp_path, again).get(MIX_URL) == MIX_HTML.encode()
    assert again.hits == []
    assert fetcher.path_for(MIX_URL).read_bytes()[:2] == b"\x1f\x8b"  # gzip


def test_fetch_waits_four_seconds_between_requests(tmp_path: Path) -> None:
    pages = {f"{BASE}/w/2025-0{i}-01_-_DJ_-_Show": MIX_HTML for i in range(1, 4)}
    clock = Clock()
    times: list[float] = []
    site = Site(pages)
    handler = site.handler

    def timed(request: httpx.Request) -> httpx.Response:
        times.append(clock.now)
        return handler(request)

    fetcher = Fetcher(tmp_path, make_client(httpx.MockTransport(timed)), clock=clock.time,
                      sleep=clock.sleep)  # fmt: skip
    for url in pages:
        fetcher.get(url)
    assert len(times) == 4  # robots.txt + 3 pages
    assert all(b - a >= 4 for a, b in zip(times, times[1:], strict=False))


def test_fetch_refuses_disallowed_urls(tmp_path: Path) -> None:
    site = Site({})
    fetcher = fetcher_for(tmp_path, site)
    with pytest.raises(Disallowed):
        fetcher.get(f"{BASE}/w/api.php?action=query&list=search&srsearch=Prospa")
    assert site.hits == [ROBOTS_URL]


def test_fetch_checks_redirect_targets(tmp_path: Path) -> None:
    target = f"{BASE}/w/index.php?title=Elsewhere"
    site = Site({MIX_URL: (301, {"location": target})})
    with pytest.raises(Disallowed):
        fetcher_for(tmp_path, site).get(MIX_URL)
    assert target not in site.hits


def test_fetch_follows_allowed_redirects(tmp_path: Path) -> None:
    moved = f"{BASE}/w/2025-05-23_-_Test_DJ_@_Elsewhere"
    site = Site({MIX_URL: (301, {"location": "/w/2025-05-23_-_Test_DJ_@_Elsewhere"}),
                 moved: MIX_HTML})  # fmt: skip
    fetcher = fetcher_for(tmp_path, site)
    assert fetcher.get(MIX_URL) == MIX_HTML.encode()
    assert fetcher.cached(MIX_URL) == MIX_HTML.encode()


def test_fetch_backs_off_on_429_and_5xx(tmp_path: Path) -> None:
    clock = Clock()
    site = Site({MIX_URL: [(429, {"retry-after": "120"}), 503, MIX_HTML]})
    fetcher = fetcher_for(tmp_path, site, clock)
    assert fetcher.get(MIX_URL) == MIX_HTML.encode()
    assert 120 in clock.sleeps  # Retry-After honoured
    assert 60 in clock.sleeps  # then our own backoff, doubled from 30 s
    assert fetcher.requests == 4


def test_fetch_gives_up_after_retries(tmp_path: Path) -> None:
    site = Site({MIX_URL: [500]})
    fetcher = Fetcher(tmp_path, make_client(httpx.MockTransport(site.handler)), retries=2,
                      clock=Clock().time, sleep=lambda s: None)  # fmt: skip
    with pytest.raises(FetchFailed):
        fetcher.get(MIX_URL)
    assert not fetcher.is_cached(MIX_URL)


def test_fetch_remembers_missing_pages(tmp_path: Path) -> None:
    site = Site({})
    fetcher = fetcher_for(tmp_path, site)
    assert fetcher.get(MIX_URL) is None
    assert fetcher.get(MIX_URL) is None
    assert site.hits == [ROBOTS_URL, MIX_URL]
    assert fetcher.is_cached(MIX_URL)


def test_fetch_stops_on_forbidden(tmp_path: Path) -> None:
    with pytest.raises(FetchFailed):
        fetcher_for(tmp_path, Site({MIX_URL: 403})).get(MIX_URL)


# --- sitemap ---------------------------------------------------------------------------


def sitemap(urls: list[str], index: bool = False) -> str:
    tag, item = ("sitemapindex", "sitemap") if index else ("urlset", "url")
    locs = "".join(f"<{item}><loc>{u}</loc></{item}>" for u in urls)
    return f'<?xml version="1.0"?><{tag} xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{locs}</{tag}>'


def test_mix_pages_only() -> None:
    assert mix_page(MIX_URL) is not None
    page = mix_page(f"{BASE}/w/2003-XX-XX_-_Someone_-_Tape")
    assert page is not None and page.date == "2003-XX-XX"
    assert mix_page(f"{BASE}/w/199X_-_Someone_-_Tape") is not None
    assert mix_page(f"{BASE}/w/2025-05-23_-_R%26B_Night") is not None
    for title in ("Category:Prospa", "User:Someone", "Help:General", "File:Cover.jpg",
                  "Chart:Top", "Some_Untitled_Page", "2026-08-07T17"):  # fmt: skip
        assert mix_page(f"{BASE}/w/{title}") is None
    assert mix_page(f"{BASE}/w/index.php?title=2025-01-01_-_X_-_Y") is None


def test_sitemap_urls_reads_gzipped_sitemaps(tmp_path: Path) -> None:
    part = f"{BASE}/sitemap/sitemap-mixesdb-0.xml.gz"
    pages = [MIX_URL, f"{BASE}/w/Category:Prospa"]
    site = Site({SITEMAP_INDEX: sitemap([part], index=True),
                 part: gzip.compress(sitemap(pages).encode())})  # fmt: skip
    assert list(sitemap_urls(fetcher_for(tmp_path, site))) == pages


# --- parsing ---------------------------------------------------------------------------


def test_parse_mix_page() -> None:
    mix = parse_mix(MIX_HTML)
    assert mix is not None
    assert mix.mix_id == 640313
    assert mix.title == "2025-05-23 - Test DJ @ Test Club, Liverpool"
    assert "House" in mix.categories
    assert mix.lines == 9
    assert [(t.position, t.artist, t.title) for t in mix.tracks] == [
        (1, "Test DJ", "If You Want My Loving"),
        (3, "Test DJ", "Motions"),
        (5, "Test DJ Feat. RAHH", "This Rhythm (Extended Mix)"),
        (6, "Josh Baker", "Something To Me"),
        (7, "Max Dean & Luke Dean & Locky", "Can't Decide"),
        (9, "Odeal", "Soh-Soh (Club Mix)"),
    ]


def test_parse_skips_pages_without_a_tracklist() -> None:
    assert parse_mix("<html>no config</html>") is None
    mix = parse_mix(MIX_HTML.replace('id="Tracklist"', 'id="Notes"'))
    assert mix is not None and mix.tracks == []


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("[1:02:03] A - B [Label] [Label 2]", ("A", "B")),
        ("01. A - B (C Remix)", ("A", "B (C Remix)")),
        ("+ A - B", ("A", "B")),  # layered over the track before
        ("A – B", ("A", "B")),  # en dash
        ("Jay-Z - Song", ("Jay-Z", "Song")),  # a hyphen inside a name isn't a separator
        ("A - B - C", ("A", "B - C")),
        ("Unknown Artist - B", None),
        ("A - ?", None),
        ("A - ??", None),
        ("No separator here", None),
        ("[??] - Title", None),
    ],
)
def test_split_line(line: str, expected: tuple[str, str] | None) -> None:
    assert split_line(line) == expected


# --- matching --------------------------------------------------------------------------


def model(tmp_path: Path) -> Path:
    items = [
        {"key": "k-loving", "title": "If You Want My Loving", "artist": "Test DJ",
         "listens": 5, "artist_mbid": "a-test"},
        {"key": "k-loving-2", "title": "If You Want My Loving", "artist": "Test DJ",
         "listens": 50, "artist_mbid": "a-test"},  # most listened recording wins
        {"key": "k-rhythm", "title": "This Rhythm (Extended Mix)", "artist": "Test DJ & RAHH"},
        {"key": "k-decide", "title": "Can't Decide", "artist": "Max Dean, Luke Dean, Locky"},
        {"key": "k-other", "title": "Something To Me", "artist": "Someone Else"},
    ]  # fmt: skip
    return write_index(tmp_path / "index", items, [[0.0] * 4] * len(items))


def tracklists(rows: list[tuple[int, str, int, str, str]]) -> pa.Table:
    cols = list(zip(*rows, strict=True))
    return pa.table({"mix_id": cols[0], "mix_title": [f"mix {i}" for i in cols[0]],
                     "url": [f"{BASE}/w/{i}" for i in cols[0]], "date": cols[1],
                     "position": cols[2], "artist": cols[3],
                     "title": cols[4]}, schema=cli.TRACKLISTS_SCHEMA)  # fmt: skip


def test_name_matcher(tmp_path: Path) -> None:
    matcher = NameMatcher.load(model(tmp_path))
    key: Callable[[int | None], str | None] = lambda r: None if r is None else matcher.keys[r]  # noqa: E731
    assert key(matcher.match("Test DJ", "If You Want My Loving")) == "k-loving-2"
    assert key(matcher.match("TEST DJ", "if you want my loving!")) == "k-loving-2"
    assert key(matcher.match("Test DJ Feat. RAHH", "This Rhythm (Extended Mix)")) == "k-rhythm"
    assert matcher.match("Test DJ", "This Rhythm") is None  # remixes kept as written
    assert key(matcher.match("Test DJ", "If You Want My Loving (Original Mix)")) == "k-loving-2"
    assert key(matcher.match("Test DJ", "If You Want My Loving (Extended)")) == "k-loving-2"
    assert matcher.match("Test DJ", "If You Want My Loving (Club Mix)") is None
    assert key(matcher.match("Max Dean & Luke Dean & Locky", "Can't Decide")) == "k-decide"
    assert matcher.match("Josh Baker", "Something To Me") is None  # another artist


def test_match_report_and_sessions(tmp_path: Path) -> None:
    matcher = NameMatcher.load(model(tmp_path))
    table = tracklists([
        (1, "2025-05-23", 1, "Test DJ", "If You Want My Loving"),
        (1, "2025-05-23", 3, "Josh Baker", "Something To Me"),
        (1, "2025-05-23", 4, "Max Dean & Luke Dean & Locky", "Can't Decide"),
        (1, "2025-05-23", 5, "Odeal", "Soh-Soh"),
        (2, "199X", 1, "Test DJ Feat. RAHH", "This Rhythm (Extended Mix)"),
        (2, "199X", 2, "Max Dean & Luke Dean & Locky", "Can't Decide"),
        (3, "2020-01", 1, "Test DJ", "If You Want My Loving"),  # one match: no session
    ])  # fmt: skip
    matches, report = match_tracklists(table, matcher, ["Test DJ", "Odeal", "Nobody"])
    assert matches["key"].to_pylist() == [
        "k-loving-2", None, "k-decide", None, "k-rhythm", "k-decide", "k-loving-2"]  # fmt: skip
    assert report["tracks"] == 7 and report["matched"] == 5 and report["mixes"] == 3
    assert report["seeds"] == {
        "Test DJ": {"tracks": 3, "matched": 3, "match_rate": 1.0, "mixes": 3,
                    "co_occurring_songs": 1},
        "Odeal": {"tracks": 1, "matched": 0, "match_rate": 0.0, "mixes": 1,
                  "co_occurring_songs": 2},  # not in the model, but its mix still counts
        "Nobody": {"tracks": 0, "matched": 0, "match_rate": 0.0, "mixes": 0,
                   "co_occurring_songs": 0},
    }  # fmt: skip

    sessions = curated_sessions(matches, matcher)
    assert sessions["session_id"].to_pylist() == ["mixesdb:1"] * 2 + ["mixesdb:2"] * 2
    assert sessions["recording_mbid"].to_pylist() == ["k-loving-2", "k-decide", "k-rhythm",
                                                      "k-decide"]  # fmt: skip
    written = write_sessions(sessions, tmp_path / "out")
    assert [p.relative_to(tmp_path / "out").as_posix() for p in written] == [
        "sessions/year=1990/month=01/part-00000.parquet",
        "sessions/year=2025/month=05/part-00000.parquet",
    ]
    # The listening sessions' columns, so the trainer reads them like any others.
    first = pq.read_table(written[0])
    assert first.schema.names == ["user_hash", "session_id", "ts", "recording_mbid", "artist_mbid"]
    assert first["artist_mbid"].to_pylist() == [None, None]
    assert pq.read_table(written[1])["artist_mbid"].to_pylist() == ["a-test", None]


def test_mentions() -> None:
    titles = ["2025-01-01 - Prospa @ fabric", "2025-01-01 - Prospanova - X",
              "2024-01-01 - Girls Of The Internet - Y",
              "2024-01-01 - Someone @ Oakland"]  # fmt: skip
    assert mentions(titles, ["Prospa", "The Internet", "oakland"]) == [True, False, True, True]


# --- CLI -------------------------------------------------------------------------------


def test_cli_fetch_parse_match(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = tmp_path / "mixesdb"
    part = f"{BASE}/sitemap/sitemap-mixesdb-0.xml.gz"
    other = f"{BASE}/w/2024-01-01_-_Someone_-_Unrelated_Show"
    in_category = f"{BASE}/w/2021-06-26_-_Test_DJ_-_Essential_Mix"
    site = Site({
        SITEMAP_INDEX: sitemap([part], index=True),
        part: gzip.compress(sitemap([MIX_URL, other, f"{BASE}/w/Category:Test_DJ"]).encode()),
        f"{BASE}/w/Category:Test_DJ": CATEGORY_HTML,
        MIX_URL: MIX_HTML,
        in_category: MIX_HTML.replace("640313", "640314").replace(
            "2025-05-23 - Test DJ @ Test Club, Liverpool", "2021-06-26 - Test DJ - Essential Mix"),
    })  # fmt: skip
    clock = Clock()
    monkeypatch.setattr(
        cli, "_fetcher",
        lambda c, **_: Fetcher(c, make_client(httpx.MockTransport(site.handler)), clock=clock.time,
                          sleep=clock.sleep),
    )  # fmt: skip

    cli.main(["--cache", str(cache), "pages"])
    assert pq.read_table(cache / "pages.parquet").num_rows == 2
    cli.main(["--cache", str(cache), "fetch", "--only-artists", "Test DJ,Nobody"])
    assert other not in site.hits  # not about the artists
    assert {MIX_URL, in_category} <= set(site.hits)
    assert f"{BASE}/w/2026-08-29_-_Someone,_Test_DJ_-_Dance_Department" in site.hits  # 404
    hits = len(site.hits)
    cli.main(["--cache", str(cache), "fetch", "--only-artists", "Test DJ,Nobody"])
    assert len(site.hits) == hits  # all cached: nothing refetched

    out = tmp_path / "run"
    cli.main(["--cache", str(cache), "parse", "--out", str(out)])
    table = pq.read_table(out / "tracklists.parquet")
    assert sorted(set(table["mix_id"].to_pylist())) == [640313, 640314]
    assert table.num_rows == 12
    assert set(table["date"].to_pylist()) == {"2025-05-23", "2021-06-26"}

    cli.main(["match", str(out), "--index", str(model(tmp_path)), "--seeds", "Test DJ"])
    report = json.loads((out / "report.json").read_text())
    assert report["mixes"] == 2 and report["matched"] == 6 and report["sessions"] == 2
    assert (out / "sessions" / "year=2021" / "month=06" / "part-00000.parquet").exists()


# --- the full crawl --------------------------------------------------------------------


def page(title: str) -> MixPage:
    found = mix_page(f"{BASE}/w/{title.replace(' ', '_')}")
    assert found is not None
    return found


def test_newest_first() -> None:
    titles = ["199X - A - Tape", "2025-05-23 - B - Show", "2025-XX-XX - C - Mix",
              "2025-05-23 - A - Show", "2026-01 - D - Mix", "2003-07-01 - E - X"]  # fmt: skip
    assert [p.title for p in cli.newest_first([page(t) for t in titles])] == [
        "2026-01 - D - Mix", "2025-05-23 - A - Show", "2025-05-23 - B - Show",
        "2025-XX-XX - C - Mix", "2003-07-01 - E - X", "199X - A - Tape"]  # fmt: skip


class Flaky(Site):
    """Fails with network errors (a laptop waking up) before answering normally."""

    def __init__(self, pages: Mapping[str, object], failures: int) -> None:
        super().__init__(pages)
        self.failures = failures

    def handler(self, request: httpx.Request) -> httpx.Response:
        if self.failures:
            self.failures -= 1
            raise httpx.ConnectError("network is down", request=request)
        return super().handler(request)


def test_persistent_fetch_waits_out_network_errors(tmp_path: Path) -> None:
    clock = Clock()
    site = Flaky({MIX_URL: MIX_HTML}, failures=20)  # more than a normal run's 6 retries
    fetcher = Fetcher(tmp_path, make_client(httpx.MockTransport(site.handler)), retries=None,
                      clock=clock.time, sleep=clock.sleep)  # fmt: skip
    assert fetcher.get(MIX_URL) == MIX_HTML.encode()
    assert max(clock.sleeps) == 600  # backoff capped at 10 min
    flaky = Flaky({MIX_URL: MIX_HTML}, failures=20)
    normal = Fetcher(tmp_path / "other", make_client(httpx.MockTransport(flaky.handler)),
                     clock=clock.time, sleep=clock.sleep)  # fmt: skip
    with pytest.raises(FetchFailed):
        normal.get(MIX_URL)


def test_persistent_fetch_still_stops_when_refused(tmp_path: Path) -> None:
    site = Site({MIX_URL: 403})
    fetcher = Fetcher(tmp_path, make_client(httpx.MockTransport(site.handler)), retries=None,
                      clock=Clock().time, sleep=lambda s: None)  # fmt: skip
    with pytest.raises(Refused):
        fetcher.get(MIX_URL)


def test_robots_is_read_again_every_day(tmp_path: Path) -> None:
    clock = Clock()
    site = Site({MIX_URL: MIX_HTML, f"{MIX_URL}_2": MIX_HTML})
    fetcher = fetcher_for(tmp_path, site, clock)
    fetcher.get(MIX_URL)
    clock.now += 25 * 3600
    site.pages[ROBOTS_URL] = "User-agent: *\nDisallow: /w/\n"
    with pytest.raises(Disallowed):
        fetcher.get(f"{MIX_URL}_2")
    assert site.hits.count(ROBOTS_URL) == 2


def test_other_client_errors_are_skipped_not_fatal(tmp_path: Path) -> None:
    site = Site({MIX_URL: 400})
    fetcher = fetcher_for(tmp_path, site)
    assert fetcher.get(MIX_URL) is None
    assert fetcher.is_cached(MIX_URL)


def crawl_site(titles: list[str]) -> Site:
    part = f"{BASE}/sitemap/sitemap-mixesdb-0.xml.gz"
    urls = [f"{BASE}/w/{t.replace(' ', '_')}" for t in titles]
    return Site({SITEMAP_INDEX: sitemap([part], index=True),
                 part: gzip.compress(sitemap(urls).encode()),
                 **dict.fromkeys(urls, MIX_HTML)})  # fmt: skip


def patch_fetcher(monkeypatch: pytest.MonkeyPatch, site: Site) -> list[bool]:
    """Fetchers on the fake site; returns whether each was asked to be persistent."""
    asked: list[bool] = []

    def make(cache: Path, *, persistent: bool = False) -> Fetcher:
        asked.append(persistent)
        return Fetcher(cache, make_client(httpx.MockTransport(site.handler)),
                       clock=Clock().time, sleep=lambda s: None)  # fmt: skip

    monkeypatch.setattr(cli, "_fetcher", make)
    return asked


def mix_hits(site: Site) -> list[str]:
    return [h for h in site.hits if "/w/" in h]


def test_full_crawl_newest_first_resumes_and_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site = crawl_site(["2019-01-01 - A - Old", "2026-03-01 - B - New", "2024-06-01 - C - Mid"])
    asked = patch_fetcher(monkeypatch, site)
    cache = tmp_path / "mixesdb"

    cli.main(["--cache", str(cache), "fetch", "--all", "--limit", "2"])  # as if killed early
    assert asked == [True]
    assert mix_hits(site) == [f"{BASE}/w/2026-03-01_-_B_-_New", f"{BASE}/w/2024-06-01_-_C_-_Mid"]
    assert not (cache / cli.DONE_FILE).exists()

    cli.main(["--cache", str(cache), "fetch", "--all"])  # resumes with the one left
    assert mix_hits(site)[2:] == [f"{BASE}/w/2019-01-01_-_A_-_Old"]
    assert (cache / cli.DONE_FILE).exists()
    before = len(mix_hits(site))
    cli.main(["--cache", str(cache), "fetch", "--all"])
    assert len(mix_hits(site)) == before  # nothing refetched


def test_full_crawl_stops_for_good_when_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site = crawl_site(["2026-03-01 - B - New"])
    site.pages[f"{BASE}/w/2026-03-01_-_B_-_New"] = 403
    patch_fetcher(monkeypatch, site)
    cache = tmp_path / "mixesdb"
    cli.main(["--cache", str(cache), "fetch", "--all"])  # returns (exit 0): no restart
    assert "403" in (cache / cli.STOPPED_FILE).read_text()
    assert not (cache / cli.DONE_FILE).exists()


def test_one_fetch_at_a_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = tmp_path / "mixesdb"
    held = cli.host_lock()
    assert held is not None
    patch_fetcher(monkeypatch, crawl_site([]))
    with pytest.raises(SystemExit) as exit_:
        cli.main(["--cache", str(cache), "fetch", "--all"])
    assert exit_.value.code == cli.EXIT_BUSY
    with pytest.raises(SystemExit):
        cli.main(["--cache", str(cache), "fetch"])  # neither --all nor a selection
    os.close(held)


def test_update_parses_and_matches_what_is_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_fetcher(monkeypatch, crawl_site(["2025-05-23 - Test DJ @ Test Club, Liverpool"]))
    cache = tmp_path / "mixesdb"
    cli.main(["--cache", str(cache), "fetch", "--all"])
    cli.main(["--cache", str(cache), "update", "--index", str(model(tmp_path)),
              "--seeds", "Test DJ"])  # fmt: skip
    latest = cache / cli.LATEST
    assert latest.is_symlink()
    assert pq.read_table(latest / "tracklists.parquet").num_rows == 6
    assert json.loads((latest / "report.json").read_text())["matched"] == 3
    assert (latest / "sessions").is_dir()
    report = json.loads((latest / "report.json").read_text())
    assert report["source"] == "MixesDB" and report["licence"] == "CC BY-SA 3.0 US"
    assert report["folder"] == str(latest.resolve())  # the dated folder, not the temp name
    urls = pq.read_table(latest / "tracklists.parquet")["url"].to_pylist()
    assert set(urls) == {MIX_URL}


# --- review fixes ----------------------------------------------------------------------


def test_user_agent_is_generic() -> None:
    assert USER_AGENT == "music-tracklist-research/0.1 (non-commercial)"
    assert make_client().headers["user-agent"] == USER_AGENT
    assert "kwamz" not in USER_AGENT.lower() and "kwamz" not in cli.LOCK_PATH.name


def test_full_crawl_respects_stopped_and_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site = crawl_site(["2026-03-01 - B - New"])
    patch_fetcher(monkeypatch, site)
    cache = tmp_path / "mixesdb"
    cache.mkdir()
    for marker in (cli.STOPPED_FILE, cli.DONE_FILE):
        (cache / marker).write_text("x")
        cli.main(["--cache", str(cache), "fetch", "--all"])  # returns: exit 0
        assert site.hits == []
        (cache / marker).unlink()


@pytest.mark.skipif(shutil.which("zsh") is None, reason="the launchd script is zsh")
def test_launchd_install_refuses_a_stopped_crawl(tmp_path: Path) -> None:
    (tmp_path / "data" / "mixesdb").mkdir(parents=True)
    (tmp_path / "data" / "mixesdb" / "CRAWL_STOPPED").write_text("403\n")
    script = Path(__file__).parents[1] / "scripts" / "mixesdb-launchd.sh"
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path / "home"),
           "KWAMZ_ROOT": str(tmp_path), "UV": "/bin/echo"}  # fmt: skip
    result = subprocess.run([str(script), "install"], env=env, capture_output=True, text=True,
                            check=False)  # fmt: skip
    assert result.returncode != 0
    assert "CRAWL_STOPPED" in result.stderr
    assert not (tmp_path / "home").exists()  # nothing written


def test_one_lock_per_computer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    held = cli.host_lock()
    assert held is not None
    patch_fetcher(monkeypatch, crawl_site([]))
    for command in (["pages"], ["fetch", "--all"], ["fetch", "--only-artists", "X"]):
        other_cache = tmp_path / f"cache-{len(command)}"  # another cache, same computer
        with pytest.raises(SystemExit) as exit_:
            cli.main(["--cache", str(other_cache), *command])
        assert exit_.value.code == cli.EXIT_BUSY
    os.close(held)
    assert cli.host_lock() is not None


def test_default_cache_is_in_the_repo_root() -> None:
    root = Path(__file__).resolve().parents[2]
    assert root / "data" / "mixesdb" == cli.DEFAULT_CACHE
    assert cli.repo_root(Path("/")) == Path.cwd()  # no workspace above: the current folder


def test_retry_after_is_honoured_in_full(tmp_path: Path) -> None:
    clock = Clock()
    site = Site({MIX_URL: [(429, {"retry-after": "1800"}), MIX_HTML]})
    assert fetcher_for(tmp_path, site, clock).get(MIX_URL) == MIX_HTML.encode()
    assert 1800 in clock.sleeps  # over our own 10 min cap


def test_retry_after_as_an_http_date() -> None:
    now = datetime(2026, 12, 7, 12, 0, tzinfo=UTC).timestamp()
    response = httpx.Response(503, headers={"retry-after": "Mon, 07 Dec 2026 12:15:00 GMT"})
    assert retry_after(response, now) == 900
    assert retry_after(httpx.Response(503, headers={"retry-after": "soon"}), now) is None
    assert retry_after(httpx.Response(503, headers={"retry-after": "120"}), now) == 120


def test_only_mixesdb_is_ever_asked(tmp_path: Path) -> None:
    site = Site({})
    fetcher = fetcher_for(tmp_path, site)
    for url in ("http://www.mixesdb.com/w/X", "https://mixesdb.com/w/X",
                "https://example.com/w/X", "ftp://www.mixesdb.com/w/X"):  # fmt: skip
        with pytest.raises(Disallowed):
            fetcher.get(url)
    assert site.hits == []
    redirected = Site({MIX_URL: (302, {"location": "https://example.com/w/X"})})
    with pytest.raises(BadPage):
        fetcher_for(tmp_path / "2", redirected).get(MIX_URL)
    assert "https://example.com/w/X" not in redirected.hits


def test_sitemap_keeps_only_mixesdb_locations(tmp_path: Path) -> None:
    part = f"{BASE}/sitemap/sitemap-mixesdb-0.xml.gz"
    evil = "https://example.com/sitemap.xml.gz"
    pages = [MIX_URL, "http://www.mixesdb.com/w/2025-01-01_-_A_-_B",
             "https://example.com/w/2025-01-01_-_A_-_B"]  # fmt: skip
    site = Site({SITEMAP_INDEX: sitemap([part, evil], index=True),
                 part: gzip.compress(sitemap(pages).encode())})  # fmt: skip
    assert list(sitemap_urls(fetcher_for(tmp_path, site))) == [MIX_URL]
    assert evil not in site.hits


def test_5xx_has_a_per_url_limit_even_in_the_full_crawl(tmp_path: Path) -> None:
    site = Site({MIX_URL: [500]})
    fetcher = Fetcher(tmp_path, make_client(httpx.MockTransport(site.handler)), retries=None,
                      clock=Clock().time, sleep=lambda s: None)  # fmt: skip
    with pytest.raises(PageFailed):
        fetcher.get(MIX_URL)
    assert site.hits.count(MIX_URL) == 6


def test_408_is_retried_not_marked_missing(tmp_path: Path) -> None:
    site = Site({MIX_URL: [408, MIX_HTML]})
    assert fetcher_for(tmp_path, site).get(MIX_URL) == MIX_HTML.encode()


def test_pages_that_keep_failing_become_known_bad(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site = crawl_site(["2026-03-01 - B - New", "2025-01-01 - A - Fine"])
    site.pages[f"{BASE}/w/2026-03-01_-_B_-_New"] = 503
    patch_fetcher(monkeypatch, site)
    cache = tmp_path / "mixesdb"
    for run in range(1, cli.BAD_AFTER):
        with pytest.raises(SystemExit) as exit_:  # exit 1: launchd runs it again
            cli.main(["--cache", str(cache), "fetch", "--all"])
        assert exit_.value.code == 1
        failed = json.loads((cache / cli.FAILED_FILE).read_text())
        assert failed == {f"{BASE}/w/2026-03-01_-_B_-_New": run}
    cli.main(["--cache", str(cache), "fetch", "--all"])  # the last try: known-bad, done
    assert (cache / cli.DONE_FILE).exists()
    hits = len(site.hits)
    (cache / cli.DONE_FILE).unlink()
    cli.main(["--cache", str(cache), "fetch", "--all"])  # never tried again
    assert f"{BASE}/w/2026-03-01_-_B_-_New" not in site.hits[hits:]
    assert (cache / cli.DONE_FILE).exists()


def test_a_redirect_loop_is_known_bad_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site = crawl_site(["2026-03-01 - B - Loop"])
    loop = f"{BASE}/w/2026-03-01_-_B_-_Loop"
    site.pages[loop] = (301, {"location": "/w/2026-03-01_-_B_-_Loop"})
    patch_fetcher(monkeypatch, site)
    cache = tmp_path / "mixesdb"
    cli.main(["--cache", str(cache), "fetch", "--all"])  # exit 0, not 1 forever
    assert json.loads((cache / cli.FAILED_FILE).read_text()) == {loop: cli.BAD_AFTER}
    assert (cache / cli.DONE_FILE).exists()


def test_robots_merges_every_matching_group() -> None:
    text = "User-agent: *\nDisallow: /db/\n\nUser-agent: other\nDisallow: /\n\n" \
           "User-agent: *\nDisallow: /tools/\nCrawl-delay: 6\n"  # fmt: skip
    robots = Robots(text, USER_AGENT)
    assert not robots.allowed(f"{BASE}/db/x")
    assert not robots.allowed(f"{BASE}/tools/x")
    assert robots.allowed(f"{BASE}/w/x")
    assert robots.crawl_delay == 6


def test_robots_allows_titles_with_an_encoded_question_mark() -> None:
    robots = Robots(ROBOTS_TXT, USER_AGENT)
    assert robots.allowed(f"{BASE}/w/2020_-_Who%3F_@_X")
    assert robots.allowed(f"{BASE}/w/2020_-_Who%3Ftitle=_@_X")  # still a title, not a query
    assert not robots.allowed(f"{BASE}/w/index.php?title=X")


def test_stale_names_are_refused(tmp_path: Path) -> None:
    folder = model(tmp_path)
    names = pq.read_table(folder / "names.parquet")
    pq.write_table(names.replace_schema_metadata({"items": "999"}), folder / "names.parquet")
    with pytest.raises(ValueError, match="stale"):
        NameMatcher.load(folder)


def test_requests_are_spaced_from_the_end_of_each_response(tmp_path: Path) -> None:
    clock = Clock()
    starts: list[float] = []
    site = Site({MIX_URL: MIX_HTML, f"{MIX_URL}_2": MIX_HTML})

    def slow(request: httpx.Request) -> httpx.Response:
        starts.append(clock.now)
        clock.now += 10  # a 10 s response
        return site.handler(request)

    fetcher = Fetcher(tmp_path, make_client(httpx.MockTransport(slow)), clock=clock.time,
                      sleep=clock.sleep, wall=clock.time)  # fmt: skip
    fetcher.get(MIX_URL)
    fetcher.get(f"{MIX_URL}_2")
    assert [b - a for a, b in zip(starts, starts[1:], strict=False)] == [14, 14]


def test_robots_age_is_wall_time(tmp_path: Path) -> None:
    clock, wall = Clock(), Clock()
    site = Site({MIX_URL: MIX_HTML, f"{MIX_URL}_2": MIX_HTML})
    fetcher = Fetcher(tmp_path, make_client(httpx.MockTransport(site.handler)),
                      clock=clock.time, sleep=clock.sleep, wall=wall.time)  # fmt: skip
    fetcher.get(MIX_URL)
    wall.now += 25 * 3600  # asleep a day: the monotonic clock didn't move
    fetcher.get(f"{MIX_URL}_2")
    assert site.hits.count(ROBOTS_URL) == 2


def test_an_unreadable_cache_file_is_fetched_again(tmp_path: Path) -> None:
    site = Site({MIX_URL: MIX_HTML})
    fetcher = fetcher_for(tmp_path, site)
    fetcher.get(MIX_URL)
    fetcher.path_for(MIX_URL).write_bytes(b"\x1f\x8b not really gzip")
    assert fetcher.get(MIX_URL) == MIX_HTML.encode()
    assert site.hits.count(MIX_URL) == 2
    assert not list(fetcher.path_for(MIX_URL).parent.glob("*.tmp"))


def test_parse_older_tracklist_markup() -> None:
    old = MIX_HTML.replace(
        '<div class="mw-heading mw-heading2"><h2 id="Tracklist">Tracklist</h2></div>',
        '<h2><span class="mw-headline" id="Tracklist">Tracklist</span></h2>',
    )
    mix = parse_mix(old)
    assert mix is not None and len(mix.tracks) == 6
    assert mix.url == MIX_URL


def test_update_keeps_the_last_three_days(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = tmp_path / "mixesdb"
    for day in ("2026-11-01", "2026-11-08", "2026-11-15", "2026-11-22"):
        (cache / day).mkdir(parents=True)
    (cache / "pages").mkdir()
    cli.main(["--cache", str(cache), "update", "--index", str(model(tmp_path))])
    kept = sorted(p.name for p in cache.iterdir() if p.is_dir() and not p.is_symlink())
    today = f"{datetime.now(UTC):%Y-%m-%d}"
    assert kept == sorted(["2026-11-15", "2026-11-22", "pages", today])
    assert (cache / cli.LATEST).resolve() == (cache / today).resolve()
    assert not list(cache.glob(".*"))  # no temporary folders left
