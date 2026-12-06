"""Database lookups the neighbour sources and seed finders share: artists and genres."""

from uuid import UUID

import psycopg

from kwamz_core.songs import Song

# Apple adds "Music" to every song's genres; it says nothing about the song.
GENERIC_GENRES = frozenset({"music"})
# MusicBrainz genre tags so broad that sharing one says little about the sound (the label
# filter ignores them; narrower tags like "southern hip hop" still count, as themselves
# and, at half weight, as their parent genre).
GENERIC_TAGS = frozenset({"hip hop", "pop", "electronic", "rock", "dance"})


def parse_uuid(value: str | None) -> UUID | None:
    try:
        return UUID(value) if value else None
    except ValueError:
        return None


def artist_mbid_by_name(conn: psycopg.Connection, artist: str) -> UUID | None:
    """For seeds without an artist MBID (e.g. Apple-only songs): a unique `artists` name
    match, else the MBID most of that artist's known songs carry."""
    rows = conn.execute(
        "select mbid from artists where lower(name) = lower(%s) limit 2", (artist,)
    ).fetchall()
    if len(rows) == 1:
        return rows[0][0]
    row = conn.execute(
        "select artist_mbid from songs where lower(artist) = lower(%s) and artist_mbid is not null"
        " group by artist_mbid order by count(*) desc, artist_mbid limit 1",
        (artist,),
    ).fetchone()
    return row[0] if row else None


def similar_artists(conn: psycopg.Connection, artist_mbid: UUID, limit: int) -> list[UUID]:
    rows = conn.execute(
        "select similar_artist_mbid from similar_artists where artist_mbid = %s"
        " group by similar_artist_mbid order by min(rank), similar_artist_mbid limit %s",
        (artist_mbid, limit),
    ).fetchall()
    return [r[0] for r in rows]


def artists_sharing_tags(conn: psycopg.Connection, artist_mbid: UUID, limit: int) -> list[UUID]:
    """Artists sharing the most MusicBrainz tags with this one (ties by MBID, not size)."""
    rows = conn.execute(
        "with seed as (select mb_tags from artists where mbid = %s)"
        " select a.mbid from artists a"
        " where a.mbid <> %s and a.mb_tags && (select mb_tags from seed)"
        " order by cardinality(array("
        "   select unnest(a.mb_tags) intersect select unnest((select mb_tags from seed))"
        " )) desc, a.mbid"
        " limit %s",
        (artist_mbid, artist_mbid, limit),
    ).fetchall()
    return [r[0] for r in rows]


def apple_genres(seed: Song) -> list[str]:
    return [g for g in seed.genres if g.casefold() not in GENERIC_GENRES]
