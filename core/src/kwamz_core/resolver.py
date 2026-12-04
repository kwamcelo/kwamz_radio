"""Song resolver: artist + title (+ duration) → a `songs` row.

Chain (docs/design.md, "Data"):
  1. ListenBrainz metadata lookup → recording MBID (+ artist MBIDs).
  2. MusicBrainz recording → ISRCs (and length).
  3. Apple catalog lookup by ISRC → apple_id.
  4. Fallback: Apple text search on artist + title, checked against the duration
     (±3 s) → song with an apple_id (and an MBID when step 1 found one).

Outcomes, in `Resolution.method`:
  * `isrc`         MBID + ISRC + apple_id (best).
  * `apple_search` apple_id from text search; MBID too if ListenBrainz knew the song.
  * `mbid_only`    MBID known, nothing on Apple. Usable for training, not for playback.
  * no song        nothing found: logged in `unmatched_songs` with a reason.

`resolve_mbid` runs the same chain from a recording MBID (steps 2–4; ListenBrainz
recordings for item2vec), and `link_isrc` goes the other way for Apple-ID-only rows:
ISRC → MusicBrainz recording MBID.

Every external lookup goes through a `LookupCache` (hits forever, misses for
`negative_ttl`). The resolver writes on the caller's connection and never commits.
No Spotify API is used anywhere.
"""

import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any, Literal, Protocol
from uuid import UUID

import psycopg
from psycopg.rows import class_row
from psycopg.types.json import Jsonb
from pydantic import BaseModel, TypeAdapter

from kwamz_core.musicbrainz import (
    ListenBrainzClient,
    MusicBrainzClient,
    Recording,
    RecordingMatch,
)
from kwamz_core.songs import SONG_COLUMNS, AppleSong, Song

DURATION_TOLERANCE_MS = 3000
NEGATIVE_TTL = timedelta(days=30)
SEARCH_LIMIT = 25


class AppleCatalog(Protocol):
    """The part of `kwamz_core.apple.AppleMusicClient` the resolver needs."""

    @property
    def storefront(self) -> str: ...

    def songs_by_isrc(self, isrcs: Sequence[str]) -> list[AppleSong]: ...

    def search_songs(self, term: str, limit: int = ..., offset: int = ...) -> list[AppleSong]: ...


class MatchMethod(StrEnum):
    ISRC = "isrc"
    APPLE_SEARCH = "apple_search"
    MBID_ONLY = "mbid_only"


class MissReason(StrEnum):
    """Why Apple (and, for unmatched rows, everything) came up empty."""

    NOT_FOUND = "not_found"  # no candidate with a matching artist and title
    AMBIGUOUS = "ambiguous_apple_match"  # candidates of clearly different lengths
    DURATION_MISMATCH = "duration_mismatch"  # candidates, but none within tolerance


class Resolution(BaseModel):
    artist: str
    title: str
    duration_ms: int | None = None
    song: Song | None = None
    method: MatchMethod | None = None
    # Why no Apple match was found (also set for `mbid_only` songs).
    reason: MissReason | None = None
    # The recording MBID the chain found. Usually `song.mbid`; differs when the Apple
    # song is already linked to another MBID (MusicBrainz duplicates share ISRCs).
    mbid: UUID | None = None

    @property
    def matched(self) -> bool:
        return self.song is not None


class MbidResolution(BaseModel):
    """Result of `resolve_mbid`. `song` is None when MusicBrainz doesn't know the MBID."""

    mbid: UUID
    song: Song | None = None
    method: MatchMethod | None = None
    reason: MissReason | None = None

    @property
    def playable(self) -> bool:
        return self.song is not None and self.song.apple_id is not None


# --- cache -------------------------------------------------------------------


class CacheEntry(BaseModel):
    found: bool
    value: Any
    fetched_at: datetime


class LookupCache(Protocol):
    def get(self, source: str, key: str) -> CacheEntry | None: ...

    def put(self, source: str, key: str, found: bool, value: Any) -> None: ...


class PgLookupCache:
    """The `lookup_cache` table, on the caller's connection."""

    def __init__(self, conn: psycopg.Connection) -> None:
        self._conn = conn

    def get(self, source: str, key: str) -> CacheEntry | None:
        with self._conn.cursor(row_factory=class_row(CacheEntry)) as cur:
            cur.execute(
                "select found, value, fetched_at from lookup_cache where source = %s and key = %s",
                (source, key),
            )
            return cur.fetchone()

    def put(self, source: str, key: str, found: bool, value: Any) -> None:
        self._conn.execute(
            "insert into lookup_cache (source, key, found, value) values (%s, %s, %s, %s)"
            " on conflict (source, key) do update set"
            "   found = excluded.found, value = excluded.value, fetched_at = now()",
            (source, key, found, Jsonb(value)),
        )


class MemoryLookupCache:
    """In-process cache, for scripts and tests that don't want the table."""

    def __init__(self, clock: Callable[[], datetime] = lambda: datetime.now(UTC)) -> None:
        self._clock = clock
        self.entries: dict[tuple[str, str], CacheEntry] = {}

    def get(self, source: str, key: str) -> CacheEntry | None:
        return self.entries.get((source, key))

    def put(self, source: str, key: str, found: bool, value: Any) -> None:
        self.entries[(source, key)] = CacheEntry(found=found, value=value, fetched_at=self._clock())


_MATCH = TypeAdapter(RecordingMatch | None)
_RECORDING = TypeAdapter(Recording | None)
_UUIDS = TypeAdapter(list[UUID])
_APPLE_SONGS = TypeAdapter(list[AppleSong])


# --- text matching -----------------------------------------------------------

_BRACKETED_FEAT = re.compile(r"[(\[]\s*(feat\.?|ft\.?|featuring|with)\s[^)\]]*[)\]]", re.I)
_TRAILING_FEAT = re.compile(r"\s(feat\.?|ft\.?|featuring)\s.*$", re.I)
_REMASTER = re.compile(
    r"\s*([-–]\s*|[(\[]\s*)(\d{4}\s+)?(digital(ly)?\s+)?remaster(ed)?(\s+\d{4})?(\s+version)?"
    r"\s*[)\]]?",
    re.I,
)
_NON_WORD = re.compile(r"[^\w]+")


def normalize(text: str) -> str:
    """Lowercase, no accents, punctuation or "feat." credits, "&" read as "and".

    The local song index's names.parquet hashes titles normalised by this: after a
    change, rerun `python -m kwamz_ml.item2vec names <index folder>`."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).casefold()
    text = _REMASTER.sub("", _TRAILING_FEAT.sub("", _BRACKETED_FEAT.sub("", text)))
    return " ".join(_NON_WORD.sub(" ", text.replace("&", " and ")).split())


def _title_matches(candidate: str, titles: Iterable[str]) -> bool:
    return normalize(candidate) in {normalize(t) for t in titles}


def _artist_matches(candidate: str, artists: Iterable[str]) -> bool:
    """Equal, or one credit contains the other on word boundaries ("A" vs "A & B")."""
    c = f" {normalize(candidate)} "
    for artist in artists:
        a = f" {normalize(artist)} "
        if a.strip() and c.strip() and (a in c or c in a):
            return True
    return False


def _distance(song: AppleSong, target_ms: int | None) -> int:
    if target_ms is None or song.duration_ms is None:
        return 0
    return abs(song.duration_ms - target_ms)


def pick_search_match(
    candidates: Sequence[AppleSong],
    titles: Iterable[str],
    artists: Iterable[str],
    target_ms: int | None,
    tolerance_ms: int = DURATION_TOLERANCE_MS,
) -> tuple[AppleSong | None, MissReason | None]:
    """Choose an Apple search result for an artist + title.

    Only results whose title and artist match are considered. With a target duration,
    the closest result within tolerance wins. Without one, results are treated as the
    same recording when their lengths agree within tolerance (then Apple's top result
    wins), and as ambiguous otherwise (e.g. an original and an extended mix).
    """
    titles, artists = list(titles), list(artists)
    named = [
        c
        for c in candidates
        if _title_matches(c.title, titles) and _artist_matches(c.artist, artists)
    ]
    if not named:
        return None, MissReason.NOT_FOUND
    if target_ms is not None:
        near = [
            c
            for c in named
            if c.duration_ms is not None and abs(c.duration_ms - target_ms) <= tolerance_ms
        ]
        if not near:
            return None, MissReason.DURATION_MISMATCH
        return min(near, key=lambda c: _distance(c, target_ms)), None
    lengths = [c.duration_ms for c in named if c.duration_ms is not None]
    if lengths and max(lengths) - min(lengths) > tolerance_ms:
        return None, MissReason.AMBIGUOUS
    return named[0], None


# --- songs table -------------------------------------------------------------


class ResolvedSong(BaseModel):
    mbid: UUID | None = None
    isrc: str | None = None
    apple_id: str | None = None
    title: str
    artist: str
    artist_mbid: UUID | None = None
    duration_ms: int | None = None
    genres: list[str] = []


def _song_where(
    conn: psycopg.Connection, column: Literal["mbid", "apple_id"], value: object
) -> Song | None:
    if value is None:
        return None
    with conn.cursor(row_factory=class_row(Song)) as cur:
        cur.execute(
            f"select {SONG_COLUMNS} from songs where {column} = %s for update",
            (value,),
        )
        return cur.fetchone()


def upsert_resolved_song(conn: psycopg.Connection, s: ResolvedSong) -> Song:
    """Insert a resolved song, or fill in the gaps of the row it already has.

    Merge rules (rows are never deleted or re-pointed: events and frozen radio
    tracks reference them):
      * Neither the MBID nor the apple_id has a row → insert.
      * One row has either → it is updated. Existing values win; only empty columns
        are filled. So an Apple-ID-only row (from in-app search) gains its MBID here,
        and title/artist keep Apple's spelling.
      * The apple_id row already has a *different* MBID → that row is returned
        unchanged apart from empty columns (MusicBrainz duplicates often share an
        ISRC); the resolved MBID is left unlinked.
      * The MBID and the apple_id are on two different rows → the MBID row (canonical)
        is returned and gains no apple_id; both rows stay. Consolidating them needs a
        merge job that rewrites references.
    """
    by_mbid = _song_where(conn, "mbid", s.mbid)
    by_apple = _song_where(conn, "apple_id", s.apple_id)
    mbid, apple_id = s.mbid, s.apple_id
    if by_mbid is not None:
        target = by_mbid
        if by_apple is not None and by_apple.id != by_mbid.id:
            apple_id = None
    elif by_apple is not None:
        target = by_apple
        if by_apple.mbid is not None:
            mbid = None
    else:
        target = None

    with conn.cursor(row_factory=class_row(Song)) as cur:
        if target is None:
            cur.execute(
                "insert into songs"
                " (mbid, isrc, apple_id, title, artist, artist_mbid, duration_ms, genres)"
                " values (%s, %s, %s, %s, %s, %s, %s, %s)"
                f" returning {SONG_COLUMNS}",
                (
                    mbid,
                    s.isrc,
                    apple_id,
                    s.title,
                    s.artist,
                    s.artist_mbid,
                    s.duration_ms,
                    s.genres,
                ),
            )
        else:
            cur.execute(
                "update songs set"
                "   mbid = coalesce(mbid, %s),"
                "   apple_id = coalesce(apple_id, %s),"
                "   isrc = coalesce(isrc, %s),"
                "   artist_mbid = coalesce(artist_mbid, %s),"
                "   duration_ms = coalesce(duration_ms, %s),"
                "   genres = case when genres = '{}' then %s else genres end"
                f" where id = %s returning {SONG_COLUMNS}",
                (mbid, apple_id, s.isrc, s.artist_mbid, s.duration_ms, s.genres, target.id),
            )
        row = cur.fetchone()
    assert row is not None
    return row


def record_unmatched(
    conn: psycopg.Connection,
    artist: str,
    title: str,
    duration_ms: int | None,
    reason: MissReason,
    detail: dict[str, Any],
) -> None:
    conn.execute(
        "insert into unmatched_songs (artist, title, duration_ms, reason, detail)"
        " values (%s, %s, %s, %s, %s)"
        " on conflict (artist, title) do update set"
        "   duration_ms = excluded.duration_ms, reason = excluded.reason,"
        "   detail = excluded.detail, attempts = unmatched_songs.attempts + 1,"
        "   last_seen_at = now()",
        (artist, title, duration_ms, reason.value, Jsonb(detail)),
    )


# --- resolver ----------------------------------------------------------------


class SongResolver:
    def __init__(
        self,
        conn: psycopg.Connection,
        apple: AppleCatalog,
        *,
        listenbrainz: ListenBrainzClient | None = None,
        musicbrainz: MusicBrainzClient | None = None,
        cache: LookupCache | None = None,
        tolerance_ms: int = DURATION_TOLERANCE_MS,
        negative_ttl: timedelta = NEGATIVE_TTL,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._conn = conn
        self._apple = apple
        self._lb = listenbrainz or ListenBrainzClient()
        self._mb = musicbrainz or MusicBrainzClient()
        self._cache: LookupCache = cache if cache is not None else PgLookupCache(conn)
        self._tolerance = tolerance_ms
        self._negative_ttl = negative_ttl
        self._clock = clock

    def resolve(self, artist: str, title: str, duration_ms: int | None = None) -> Resolution:
        """Resolve one artist + title and upsert it into `songs`.

        Raises `MetadataUnavailable` / `AppleMusicUnavailable` when a service is down
        (nothing is cached or logged as unmatched then; retry later).
        """
        artist, title = artist.strip(), title.strip()
        match = self._lookup(artist, title)
        recording = self._recording(match.recording_mbid) if match else None
        mbid = recording.mbid if recording else (match.recording_mbid if match else None)
        target_ms = duration_ms or (recording.length_ms if recording else None)

        apple: AppleSong | None = None
        method: MatchMethod | None = None
        reason: MissReason | None = None
        if recording and recording.isrcs:
            by_isrc = self._apple_by_isrc(recording.isrcs)
            if by_isrc:
                apple = min(by_isrc, key=lambda c: _distance(c, target_ms))
                method = MatchMethod.ISRC
        candidates: list[AppleSong] = []
        if apple is None:
            candidates = self._apple_search(f"{artist} {title}")
            titles = [title] + ([match.recording_name] if match else [])
            artists = [artist] + ([match.artist_credit_name] if match else [])
            apple, reason = pick_search_match(
                candidates, titles, artists, target_ms, self._tolerance
            )
            if apple is not None:
                method = MatchMethod.APPLE_SEARCH

        result = Resolution(
            artist=artist, title=title, duration_ms=duration_ms, mbid=mbid, reason=reason
        )
        if apple is None and mbid is None:
            assert reason is not None
            detail = {
                "candidates": [
                    c.model_dump(include={"apple_id", "title", "artist", "duration_ms"})
                    for c in candidates[:5]
                ],
            }
            record_unmatched(self._conn, artist, title, duration_ms, reason, detail)
            return result

        result.method = method or MatchMethod.MBID_ONLY
        result.song = upsert_resolved_song(
            self._conn,
            ResolvedSong(
                mbid=mbid,
                isrc=(apple.isrc if apple else None)
                or (recording.isrcs[0] if recording and recording.isrcs else None),
                apple_id=apple.apple_id if apple else None,
                title=(apple.title if apple else "")
                or (recording.title if recording else "")
                or (match.recording_name if match else title),
                artist=(apple.artist if apple else "")
                or (match.artist_credit_name if match else artist),
                artist_mbid=match.artist_mbids[0] if match and match.artist_mbids else None,
                duration_ms=(apple.duration_ms if apple else None)
                or (recording.length_ms if recording else None)
                or duration_ms,
                genres=apple.genres if apple else [],
            ),
        )
        self._conn.execute(
            "delete from unmatched_songs where artist = %s and title = %s", (artist, title)
        )
        return result

    def resolve_mbid(self, mbid: UUID) -> MbidResolution:
        """Resolve a recording MBID (MusicBrainz → ISRCs → Apple, else Apple text search
        on its artist + title, checked against its length) and upsert it into `songs`.

        Same outcomes and merge rules as `resolve`; a song not on Apple becomes an
        `mbid_only` row. An MBID MusicBrainz doesn't know only caches the miss. Raises
        `MetadataUnavailable` / `AppleMusicUnavailable` when a service is down.
        """
        recording = self._recording(mbid, need_artist=True)
        result = MbidResolution(mbid=mbid)
        if recording is None or not recording.artist_credit_name:
            result.reason = MissReason.NOT_FOUND
            return result
        artist = recording.artist_credit_name

        apple: AppleSong | None = None
        if recording.isrcs:
            by_isrc = self._apple_by_isrc(recording.isrcs)
            if by_isrc:
                apple = min(by_isrc, key=lambda c: _distance(c, recording.length_ms))
                result.method = MatchMethod.ISRC
        if apple is None:
            candidates = self._apple_search(f"{artist} {recording.title}")
            apple, result.reason = pick_search_match(
                candidates, [recording.title], [artist], recording.length_ms, self._tolerance
            )
            result.method = MatchMethod.APPLE_SEARCH if apple else MatchMethod.MBID_ONLY

        result.song = upsert_resolved_song(
            self._conn,
            ResolvedSong(
                mbid=recording.mbid,
                isrc=(apple.isrc if apple else None)
                or (recording.isrcs[0] if recording.isrcs else None),
                apple_id=apple.apple_id if apple else None,
                title=(apple.title if apple else "") or recording.title,
                artist=(apple.artist if apple else "") or artist,
                artist_mbid=recording.artist_mbids[0] if recording.artist_mbids else None,
                duration_ms=(apple.duration_ms if apple else None) or recording.length_ms,
                genres=apple.genres if apple else [],
            ),
        )
        return result

    def link_isrc(
        self, song: Song, prefer: Callable[[list[UUID]], UUID | None] | None = None
    ) -> Song | None:
        """Give an Apple-ID-only row its recording MBID via its ISRC.

        MusicBrainz may list several recordings for one ISRC; `prefer` picks one (e.g.
        the one item2vec knows best), defaulting to MusicBrainz's first. Returns the
        updated row, or None when nothing was linked (no ISRC, unknown to MusicBrainz,
        or that MBID already sits on another row: see `upsert_resolved_song`).
        """
        if song.mbid is not None or not song.isrc:
            return None
        mbids = self._recordings_by_isrc(song.isrc)
        chosen = (prefer or (lambda m: m[0] if m else None))(mbids)
        if chosen is None:
            return None
        updated = upsert_resolved_song(
            self._conn,
            ResolvedSong(
                mbid=chosen,
                isrc=song.isrc,
                apple_id=song.apple_id,
                title=song.title,
                artist=song.artist,
                duration_ms=song.duration_ms,
                genres=song.genres,
            ),
        )
        return updated if updated.id == song.id and updated.mbid == chosen else None

    def resolve_many(self, items: Iterable[tuple[str, str, int | None]]) -> list[Resolution]:
        return [self.resolve(artist, title, duration) for artist, title, duration in items]

    # --- cached lookups ---

    def _fresh(self, entry: CacheEntry | None) -> bool:
        return entry is not None and (
            entry.found or self._clock() - entry.fetched_at < self._negative_ttl
        )

    def _lookup(self, artist: str, title: str) -> RecordingMatch | None:
        key = f"{artist.casefold()}\n{title.casefold()}"
        entry = self._cache.get("listenbrainz_lookup", key)
        if entry is not None and self._fresh(entry):
            return _MATCH.validate_python(entry.value)
        found = self._lb.lookup(artist, title)
        self._cache.put(
            "listenbrainz_lookup", key, found is not None, _MATCH.dump_python(found, mode="json")
        )
        return found

    def _recording(self, mbid: UUID, need_artist: bool = False) -> Recording | None:
        """`need_artist` refetches hits cached before artist credits were requested."""
        key = str(mbid)
        entry = self._cache.get("musicbrainz_recording", key)
        if entry is not None and self._fresh(entry):
            cached = _RECORDING.validate_python(entry.value)
            if not (need_artist and cached is not None and cached.artist_credit_name is None):
                return cached
        found = self._mb.recording(mbid)
        self._cache.put(
            "musicbrainz_recording",
            key,
            found is not None,
            _RECORDING.dump_python(found, mode="json"),
        )
        return found

    def _recordings_by_isrc(self, isrc: str) -> list[UUID]:
        key = isrc.upper()
        entry = self._cache.get("musicbrainz_isrc", key)
        if entry is not None and self._fresh(entry):
            return _UUIDS.validate_python(entry.value)
        found = self._mb.recordings_by_isrc(key)
        self._cache.put(
            "musicbrainz_isrc", key, bool(found), _UUIDS.dump_python(found, mode="json")
        )
        return found

    def _apple_by_isrc(self, isrcs: Sequence[str]) -> list[AppleSong]:
        """Cached per ISRC; uncached ones go to Apple in one request."""
        storefront = self._apple.storefront
        results: dict[str, list[AppleSong]] = {}
        missing: list[str] = []
        for isrc in dict.fromkeys(i.upper() for i in isrcs):
            entry = self._cache.get("apple_isrc", f"{storefront}:{isrc}")
            if entry is not None and self._fresh(entry):
                results[isrc] = _APPLE_SONGS.validate_python(entry.value)
            else:
                missing.append(isrc)
        if missing:
            fetched: dict[str, list[AppleSong]] = {isrc: [] for isrc in missing}
            for song in self._apple.songs_by_isrc(missing):
                if song.isrc and song.isrc.upper() in fetched:
                    fetched[song.isrc.upper()].append(song)
            for isrc, songs in fetched.items():
                self._cache.put(
                    "apple_isrc",
                    f"{storefront}:{isrc}",
                    bool(songs),
                    _APPLE_SONGS.dump_python(songs, mode="json"),
                )
            results |= fetched
        return [song for isrc in dict.fromkeys(i.upper() for i in isrcs) for song in results[isrc]]

    def _apple_search(self, term: str) -> list[AppleSong]:
        key = f"{self._apple.storefront}:{term.casefold()}"
        entry = self._cache.get("apple_search", key)
        if entry is not None and self._fresh(entry):
            return _APPLE_SONGS.validate_python(entry.value)
        found = self._apple.search_songs(term, limit=SEARCH_LIMIT)
        self._cache.put(
            "apple_search", key, bool(found), _APPLE_SONGS.dump_python(found, mode="json")
        )
        return found


# --- reporting ---------------------------------------------------------------


class MatchReport(BaseModel):
    """How well a batch (e.g. one export import) resolved."""

    total: int = 0
    matched: int = 0  # has a `songs` row (incl. MBID-only songs)
    on_apple: int = 0  # matched with an apple_id
    by_method: dict[MatchMethod, int] = {}
    unmatched_by_reason: dict[MissReason, int] = {}

    @property
    def unmatched(self) -> int:
        return self.total - self.matched

    @property
    def match_rate(self) -> float:
        return self.matched / self.total if self.total else 0.0

    @property
    def playable_rate(self) -> float:
        """Share that can be played in the app (matched with an apple_id)."""
        return self.on_apple / self.total if self.total else 0.0

    def summary(self, noun: str = "plays") -> str:
        """E.g. "18,432 plays, 87% matched, 74% playable"."""
        return (
            f"{self.total:,} {noun}, {round(100 * self.match_rate)}% matched, "
            f"{round(100 * self.playable_rate)}% playable"
        )


def match_report(
    results: Iterable[Resolution], weights: Iterable[int] | None = None
) -> MatchReport:
    """Summarise resolutions. `weights` (e.g. play counts per distinct song) default to 1."""
    results = list(results)
    counts = list(weights) if weights is not None else [1] * len(results)
    if len(counts) != len(results):
        raise ValueError("weights must have one entry per result")
    methods: Counter[MatchMethod] = Counter()
    reasons: Counter[MissReason] = Counter()
    report = MatchReport()
    for result, n in zip(results, counts, strict=True):
        report.total += n
        if result.song is not None:
            report.matched += n
            if result.song.apple_id is not None:
                report.on_apple += n
            if result.method is not None:
                methods[result.method] += n
        elif result.reason is not None:
            reasons[result.reason] += n
    report.by_method = dict(methods)
    report.unmatched_by_reason = dict(reasons)
    return report
