"""Apple Music catalog access with a server-signed developer token."""

import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

import httpx
import jwt

from kwamz_core.songs import AppleRelease, AppleSong, SongContext

API_BASE = "https://api.music.apple.com"
# Apple allows up to ~6 months; a shorter life limits the damage of a leaked token.
TOKEN_LIFETIME_S = 30 * 24 * 3600
REFRESH_MARGIN_S = 3600
SEARCH_LIMIT = 25  # Apple's maximum per request
VIEW_LIMIT = 20
CHART_LIMIT = 50
# Tracks per `albums/{id}/tracks` page: Apple accepts up to 300 (checked 2026-12), so a
# release is normally one request; longer ones are read up to ALBUM_TRACKS_MAX.
ALBUM_TRACKS_LIMIT = 300
ALBUM_TRACKS_MAX = 300
ISRC_FILTER_LIMIT = 25  # ISRCs per `filter[isrc]` request
MUSIC_GENRE_ID = "34"  # the umbrella "Music" genre every song has


class AppleMusicUnavailable(Exception):
    """Apple Music is not configured or did not answer. `status` is the HTTP status when
    Apple answered with an error (e.g. 429 when rate-limited), else None."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class DeveloperTokenProvider:
    """Signs an ES256 developer token and reuses it until shortly before it expires."""

    def __init__(
        self,
        team_id: str,
        key_id: str,
        private_key: str,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._team_id = team_id
        self._key_id = key_id
        self._private_key = private_key
        self._clock = clock
        self._token: str | None = None
        self._expires_at = 0.0
        self._lock = threading.Lock()

    def get(self) -> str:
        with self._lock:
            now = self._clock()
            if self._token is None or now >= self._expires_at - REFRESH_MARGIN_S:
                self._expires_at = now + TOKEN_LIFETIME_S
                self._token = jwt.encode(
                    {"iss": self._team_id, "iat": int(now), "exp": int(self._expires_at)},
                    self._private_key,
                    algorithm="ES256",
                    headers={"kid": self._key_id},
                )
            return self._token


class AppleMusicClient:
    def __init__(
        self,
        tokens: DeveloperTokenProvider,
        storefront: str,
        http: httpx.Client | None = None,
    ) -> None:
        self._tokens = tokens
        self._storefront = storefront
        self._http = http or httpx.Client(base_url=API_BASE, timeout=10)

    @property
    def storefront(self) -> str:
        return self._storefront

    def search_songs(
        self, term: str, limit: int = SEARCH_LIMIT, offset: int = 0
    ) -> list[AppleSong]:
        params: dict[str, str | int] = {
            "term": term,
            "types": "songs",
            "limit": min(limit, SEARCH_LIMIT),
        }
        if offset:
            params["offset"] = offset
        body = self._get("search", params)
        return _songs(body.get("results", {}).get("songs", {}).get("data", []))

    def songs_by_isrc(self, isrcs: Sequence[str]) -> list[AppleSong]:
        """Catalog songs with any of these ISRCs (one ISRC can have several Apple IDs)."""
        found: list[AppleSong] = []
        for start in range(0, len(isrcs), ISRC_FILTER_LIMIT):
            batch = ",".join(isrcs[start : start + ISRC_FILTER_LIMIT])
            found += _songs(self._get("songs", {"filter[isrc]": batch}).get("data", []))
        return found

    def song_context(self, apple_id: str) -> SongContext:
        body = self._get(f"songs/{apple_id}", {"include": "artists,genres"})
        data = body.get("data") or [{}]
        rels = data[0].get("relationships", {})
        return SongContext(
            artist_ids=_ids(rels.get("artists", {})),
            genre_ids=[g for g in _ids(rels.get("genres", {})) if g != MUSIC_GENRE_ID],
        )

    def song_release(self, apple_id: str) -> AppleRelease | None:
        """The release this catalog song is on (its first album) with the release's
        songs, or None when Apple lists no album for it."""
        body = self._get(f"songs/{apple_id}", {"include": "albums"})
        data = body.get("data") or [{}]
        albums = data[0].get("relationships", {}).get("albums", {}).get("data", [])
        if not albums or "id" not in albums[0]:
            return None
        album = albums[0]
        attrs = album.get("attributes", {})
        tracks: list[AppleSong] = []
        offset = 0
        while offset < ALBUM_TRACKS_MAX:
            params: dict[str, str | int] = {"limit": ALBUM_TRACKS_LIMIT}
            if offset:
                params["offset"] = offset
            page = self._get(f"albums/{album['id']}/tracks", params)
            tracks += _songs(page.get("data", []))
            # Apple's `next` names the offset to ask for (it may page by less than asked).
            following = int(httpx.URL(page.get("next") or "").params.get("offset") or 0)
            if following <= offset:
                break
            offset = following
        return AppleRelease(
            album_id=album["id"],
            name=attrs.get("name", ""),
            artist=attrs.get("artistName", ""),
            compilation=bool(attrs.get("isCompilation", False)),
            tracks=tracks,
        )

    def artist_top_songs(self, artist_id: str) -> list[AppleSong]:
        body = self._get(f"artists/{artist_id}/view/top-songs", {"limit": VIEW_LIMIT})
        return _songs(body.get("data", []))

    def similar_artists(self, artist_id: str) -> list[str]:
        body = self._get(f"artists/{artist_id}/view/similar-artists", {"limit": VIEW_LIMIT})
        return _ids(body)

    def chart_songs(
        self, genre_id: str | None = None, limit: int = CHART_LIMIT, offset: int = 0
    ) -> list[AppleSong]:
        params: dict[str, str | int] = {"types": "songs", "limit": min(limit, CHART_LIMIT)}
        if genre_id:
            params["genre"] = genre_id
        if offset:
            params["offset"] = offset
        charts = self._get("charts", params).get("results", {}).get("songs", [])
        if not isinstance(charts, list) or not charts:
            return []
        return _songs(charts[0].get("data", []))

    def _get(self, path: str, params: dict[str, str | int]) -> dict[str, Any]:
        try:
            response = self._http.get(
                f"/v1/catalog/{self._storefront}/{path}",
                params=params,
                headers={"Authorization": f"Bearer {self._tokens.get()}"},
            )
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            raise AppleMusicUnavailable(str(exc), exc.response.status_code) from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise AppleMusicUnavailable(str(exc)) from exc


def _ids(resource: dict[str, Any]) -> list[str]:
    return [item["id"] for item in resource.get("data", []) if "id" in item]


def _songs(data: list[dict[str, Any]]) -> list[AppleSong]:
    return [_to_song(item) for item in data if item.get("type", "songs") == "songs"]


def _to_song(item: dict[str, Any]) -> AppleSong:
    attrs = item.get("attributes", {})
    return AppleSong(
        apple_id=item["id"],
        title=attrs.get("name", ""),
        artist=attrs.get("artistName", ""),
        isrc=attrs.get("isrc"),
        duration_ms=attrs.get("durationInMillis"),
        # Apple always appends the umbrella genre "Music".
        genres=[g for g in attrs.get("genreNames", []) if g != "Music"],
    )
