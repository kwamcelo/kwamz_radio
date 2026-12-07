"""Tracklists out of cached MixesDB mix pages.

A mix page's tracklist is the list(s) under the "Tracklist" heading, one track per item:

    <h2 id="Tracklist">Tracklist</h2>
    <ol><li>[00] Prospa - If You Want My Loving [Circoloco]</li>
    <li>[05] <i>Prospa -&#160;?</i></li> ...

Each line loses its cue time ("[05]", "[1:02:03]") or number ("01."), and its label in
square brackets at the end; the rest is split at the first " - " into artist and title.
Remixes stay as written ("Title (X Remix)"). Unknown tracks ("?", "ID", "Unknown") are
skipped but keep their position, so positions show the gaps.
"""

import json
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import quote

from kwamz_pipeline.mixesdb.fetch import BASE

# The heading: `<h2 id="Tracklist">`, or in older markup
# `<h2><span class="mw-headline" id="Tracklist">`.
_TRACKLIST = re.compile(r'<(?:h2|span)[^>]*\bid="Tracklist"[^>]*>', re.I)
# The section ends at the next h2 heading (or its MediaWiki wrapper), or the content's end.
_SECTION_END = re.compile(
    r'<div class="mw-heading mw-heading2"|<h2[\s>]|<!--\s*NewPP|<!-- Render', re.I
)
# A cue time, a track number, or "+" (a track layered over the one before).
_CUE = re.compile(r"^\s*(?:\[[^\]]*\]|\d{1,3}[.)](?=\s)|\(?\d{1,2}:\d{2}(?::\d{2})?\)?|\+)\s*")
_LABEL = re.compile(r"\s*\[[^\]]*\]\s*$")
_SEPARATOR = re.compile(r"\s+[-–—]\s+")
_UNKNOWN = {"", "id", "unknown", "unknown artist", "unknown title", "tba", "n a"}
_CONFIG = re.compile(r'"(wgArticleId|wgPageName|wgTitle)":("(?:[^"\\]|\\.)*"|\d+)')
_URL_SAFE = ":/,@()'!&+;=$*~"  # left as MediaWiki writes them in page URLs
_CATEGORIES = re.compile(r'"wgCategories":(\[[^\]]*\])')


@dataclass(frozen=True, slots=True)
class Track:
    position: int  # 1-based, counting skipped lines
    artist: str
    title: str


@dataclass(frozen=True, slots=True)
class Mix:
    mix_id: int  # MediaWiki page id
    title: str
    url: str  # the source page, for attribution
    categories: list[str]
    lines: int  # tracklist lines, known or not
    tracks: list[Track]


class _Items(HTMLParser):
    """The text of each list item, top level only (a nested list joins its parent)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.items: list[str] = []
        self._depth = 0
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "li":
            self._depth += 1
            if self._depth == 1:
                self._text = []
        elif tag == "br" and self._depth:
            self._text.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag == "li" and self._depth:
            self._depth -= 1
            if self._depth == 0:
                self.items.append("".join(self._text))

    def handle_data(self, data: str) -> None:
        if self._depth:
            self._text.append(data)


def _unknown(text: str) -> bool:
    return " ".join(re.sub(r"[^\w]+", " ", text.casefold()).split()) in _UNKNOWN


def split_line(line: str) -> tuple[str, str] | None:
    """(artist, title) from one tracklist line; None when either is unknown."""
    text = " ".join(line.replace("\xa0", " ").split())
    while (stripped := _CUE.sub("", text, count=1)) != text:
        text = stripped
    while (stripped := _LABEL.sub("", text)) != text:
        text = stripped
    parts = _SEPARATOR.split(text, maxsplit=1)
    if len(parts) != 2:
        return None
    artist, title = (p.strip() for p in parts)
    if _unknown(artist) or _unknown(title):
        return None
    return artist, title


def tracklist_lines(html: str) -> list[str]:
    start = _TRACKLIST.search(html)
    if start is None:
        return []
    rest = html[start.end() :]
    end = _SECTION_END.search(rest)
    parser = _Items()
    parser.feed(rest[: end.start()] if end else rest)
    parser.close()
    return [" ".join(item.split()) for item in parser.items if item.strip()]


def parse_mix(html: str) -> Mix | None:
    """A mix page's id, title and known tracks; None for a page that isn't an article."""
    config = {key: json.loads(value) for key, value in _CONFIG.findall(html)}
    if "wgArticleId" not in config or not config["wgArticleId"]:
        return None
    title = config.get("wgTitle") or str(config.get("wgPageName", "")).replace("_", " ")
    categories = json.loads(m[1]) if (m := _CATEGORIES.search(html)) else []
    lines = tracklist_lines(html)
    tracks = [
        Track(position, *pair)
        for position, line in enumerate(lines, start=1)
        if (pair := split_line(line)) is not None
    ]
    page = str(config.get("wgPageName") or title.replace(" ", "_"))
    url = f"{BASE}/w/{quote(page, safe=_URL_SAFE)}"
    return Mix(int(config["wgArticleId"]), title, url, categories, len(lines), tracks)
