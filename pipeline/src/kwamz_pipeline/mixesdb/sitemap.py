"""Mix page URLs from MixesDB's sitemap (the API is off limits: robots.txt refuses
`/*?action=`).

A mix page's title starts with its date: "2025-05-23 - Prospa @ Radio 1 Big Weekend,
Liverpool", or a partial one ("2003-XX-XX", "199X"). Categories, users, help pages and
the like have a namespace prefix ("Category:Prospa") and are left out.
"""

import gzip
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from urllib.parse import unquote, urlsplit

from kwamz_pipeline.mixesdb.fetch import BASE, Fetcher, on_site

SITEMAP_INDEX = f"{BASE}/sitemap/sitemap-index-mixesdb.xml"
PAGE_PREFIX = "/w/"
_NS = "{http://www.sitemaps.org/schemas/sitemap/0.9}"
# "2025-05-23", "2025-05", "2025", "2003-XX-XX", "199X", then " - ".
MIX_TITLE = re.compile(r"^(\d{3}[\dX](?:-(?:\d{2}|XX)){0,2}) - \S")


@dataclass(frozen=True, slots=True)
class MixPage:
    url: str
    title: str
    date: str  # as the title writes it: "2025-05-23", "2003-XX-XX", "199X"


def _xml(body: bytes) -> ET.Element:
    if body[:2] == b"\x1f\x8b":
        body = gzip.decompress(body)
    return ET.fromstring(body)


def locations(body: bytes) -> list[str]:
    """Every <loc> in a sitemap or sitemap index that is on MixesDB itself (https)."""
    found = [(loc.text or "").strip() for loc in _xml(body).iter(f"{_NS}loc") if loc.text]
    return [url for url in found if on_site(url)]


def title_of(url: str) -> str | None:
    """The wiki title of a plain page URL (`/w/<Title>`); None for anything else."""
    parts = urlsplit(url)
    if not on_site(url) or parts.query or not parts.path.startswith(PAGE_PREFIX):
        return None
    return unquote(parts.path.removeprefix(PAGE_PREFIX)).replace("_", " ")


def mix_page(url: str) -> MixPage | None:
    title = title_of(url)
    if title is None or not (match := MIX_TITLE.match(title)):
        return None
    return MixPage(url, title, match[1])


def mix_pages(urls: Iterable[str]) -> Iterator[MixPage]:
    seen: set[str] = set()
    for url in urls:
        if (page := mix_page(url)) is not None and page.url not in seen:
            seen.add(page.url)
            yield page


def sitemap_urls(fetcher: Fetcher, *, refresh: bool = False) -> Iterator[str]:
    """Every page URL in the sitemap (one request per sitemap file, all cached)."""
    index = fetcher.get(SITEMAP_INDEX, refresh=refresh)
    if index is None:
        raise RuntimeError(f"no sitemap index at {SITEMAP_INDEX}")
    for sitemap in locations(index):
        body = fetcher.get(sitemap, refresh=refresh)
        if body is not None:
            yield from locations(body)
