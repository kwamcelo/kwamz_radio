"""Artist metadata into `artists` / `similar_artists`.

- MusicBrainz artist lookup: name + tags (fine-grained, community-voted sub-genres).
- ListenBrainz Labs similar artists (CC0, from co-listening sessions).

Both APIs are called at most once per second. Each artist is committed on its own, and
artists already fetched are skipped, so an interrupted run can just be restarted.
"""

import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import httpx
import psycopg

from kwamz_pipeline.net import RateLimiter

log = logging.getLogger(__name__)

MB_ARTIST_URL = "https://musicbrainz.org/ws/2/artist/{mbid}"
LB_SIMILAR_URL = "https://labs.api.listenbrainz.org/similar-artists/json"
# Longest history window offered by ListenBrainz Labs, with its noise filter on.
LB_ALGORITHM = (
    "session_based_days_7500_session_300_contribution_5_threshold_10_limit_100_filter_True_skip_30"
)
SOURCE = "listenbrainz"


@dataclass(frozen=True, slots=True)
class ArtistInfo:
    mbid: str
    name: str
    tags: list[str]  # most-voted first


@dataclass(frozen=True, slots=True)
class SimilarArtist:
    mbid: str
    name: str
    score: float


class _Api:
    def __init__(
        self,
        client: httpx.Client,
        limiter: RateLimiter | None = None,
        retries: int = 5,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._client = client
        self._limiter = limiter or RateLimiter(1.0)
        self._retries = retries
        self._sleep = sleep

    def get_json(self, url: str, params: dict[str, str]) -> Any | None:
        """GET JSON; None on 400/404; retries 429/5xx and network errors (dropped
        connections, timeouts) with exponential backoff."""
        for attempt in range(self._retries + 1):
            self._limiter.wait()
            try:
                response = self._client.get(url, params=params)
            except httpx.TransportError:
                if attempt == self._retries:
                    raise
                self._sleep(2.0**attempt)
                continue
            if response.status_code in (400, 404):
                return None
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == self._retries:
                    response.raise_for_status()
                self._sleep(2.0**attempt)
                continue
            response.raise_for_status()
            return response.json()
        return None


class MusicBrainz(_Api):
    def artist(self, mbid: str) -> ArtistInfo | None:
        doc = self.get_json(MB_ARTIST_URL.format(mbid=mbid), {"inc": "tags", "fmt": "json"})
        if not isinstance(doc, dict) or not isinstance(doc.get("name"), str):
            return None
        tags: list[tuple[int, str]] = []
        for tag in doc.get("tags") or []:
            if isinstance(tag, dict):
                name, count = tag.get("name"), tag.get("count")
                if isinstance(name, str) and name and isinstance(count, int) and count > 0:
                    tags.append((count, name))
        tags.sort(key=lambda t: (-t[0], t[1]))
        return ArtistInfo(mbid=mbid, name=doc["name"], tags=[name for _, name in tags])


class ListenBrainzSimilar(_Api):
    def similar(self, mbid: str) -> list[SimilarArtist]:
        doc = self.get_json(LB_SIMILAR_URL, {"artist_mbids": mbid, "algorithm": LB_ALGORITHM})
        if not isinstance(doc, list):
            return []
        found: list[SimilarArtist] = []
        for item in doc:
            if not isinstance(item, dict):
                continue
            other, score = item.get("artist_mbid"), item.get("score")
            if not isinstance(other, str) or not isinstance(score, int | float) or other == mbid:
                continue
            name = item.get("name")
            found.append(SimilarArtist(other, name if isinstance(name, str) else "", float(score)))
        found.sort(key=lambda s: -s.score)
        # The reply can list an artist twice; keep its best score (the first, once sorted).
        best: dict[str, SimilarArtist] = {}
        for s in found:
            best.setdefault(s.mbid, s)
        return list(best.values())


@dataclass(slots=True)
class ArtistIngestStats:
    tagged: int = 0
    with_similar: int = 0
    similar_links: int = 0
    not_found: int = 0
    skipped: int = 0


def ingest_artists(
    conn: psycopg.Connection,
    mbids: Iterable[str],
    mb: MusicBrainz,
    lb: ListenBrainzSimilar,
    *,
    refresh: bool = False,
) -> ArtistIngestStats:
    """Fetch tags and similar artists for `mbids`. `conn` must not be inside a transaction."""
    mbids = list(dict.fromkeys(mbids))
    stats = ArtistIngestStats()
    with conn.transaction():
        rows = conn.execute(
            "select mbid::text, mb_fetched_at is not null, similar_fetched_at is not null"
            " from artists where mbid = any(%s::uuid[])",
            (mbids,),
        ).fetchall()
    done = {} if refresh else {mbid: (has_mb, has_similar) for mbid, has_mb, has_similar in rows}

    for i, mbid in enumerate(mbids, 1):
        has_mb, has_similar = done.get(mbid, (False, False))
        if has_mb and has_similar:
            stats.skipped += 1
            continue
        if not has_mb:
            info = mb.artist(mbid)
            if info is None:
                stats.not_found += 1
                continue
            with conn.transaction():
                conn.execute(
                    "insert into artists (mbid, name, mb_tags, mb_fetched_at)"
                    " values (%s, %s, %s, now())"
                    " on conflict (mbid) do update set name = excluded.name,"
                    " mb_tags = excluded.mb_tags, mb_fetched_at = excluded.mb_fetched_at",
                    (mbid, info.name, info.tags),
                )
            stats.tagged += 1
        if not has_similar:
            similar = lb.similar(mbid)
            with conn.transaction():
                _replace_similar(conn, mbid, similar)
            stats.with_similar += bool(similar)
            stats.similar_links += len(similar)
        if i % 100 == 0:
            log.info("artists: %d/%d done", i, len(mbids))
    return stats


def _replace_similar(conn: psycopg.Connection, mbid: str, similar: list[SimilarArtist]) -> None:
    with conn.cursor() as cur:
        # Similar artists we haven't looked up yet get a row with just their name.
        cur.executemany(
            "insert into artists (mbid, name) values (%s, %s) on conflict (mbid) do nothing",
            [(s.mbid, s.name) for s in similar],
        )
        cur.execute(
            "delete from similar_artists where artist_mbid = %s and source = %s", (mbid, SOURCE)
        )
        cur.executemany(
            "insert into similar_artists (artist_mbid, similar_artist_mbid, source, score, rank)"
            " values (%s, %s, %s, %s, %s)",
            [(mbid, s.mbid, SOURCE, s.score, rank) for rank, s in enumerate(similar)],
        )
        cur.execute("update artists set similar_fetched_at = now() where mbid = %s", (mbid,))
