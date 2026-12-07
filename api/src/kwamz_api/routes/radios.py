import logging
from typing import Annotated
from uuid import UUID

import psycopg
from fastapi import HTTPException, Query, Request, status
from psycopg import sql

from kwamz_api.auth import UserId
from kwamz_api.db import Conn
from kwamz_api.routes import make_router
from kwamz_api.schemas import CreateRadio, Radio, RadioTrack
from kwamz_core.radio import RADIO_LENGTH, RadioGenerator, RadioResult
from kwamz_core.songs import SongId, get_songs

log = logging.getLogger(__name__)

router = make_router("radios")

# Banned songs in a reopened radio: ask the generator for this many more songs than bans,
# in case some of its songs can't be used (see `_replace_banned`).
EXTRA_CANDIDATES = 10


@router.post("/radios", status_code=status.HTTP_201_CREATED)
def create_radio(request: Request, conn: Conn, user_id: UserId, body: CreateRadio) -> Radio:
    """Generate a frozen radio of exactly 20 tracks from one seed song. A new radio starts
    with the seed itself, then 19 new songs; a continuation is 20 new songs."""
    generator: RadioGenerator | None = request.app.state.generator
    if generator is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "No radio generator configured")

    seed = get_songs(conn, [body.seed_song_id]).get(body.seed_song_id)
    if seed is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Seed song not found")

    exclude = {seed.id} | banned_songs(conn, user_id)
    if body.parent_radio_id is not None:
        if not _owns_radio(conn, user_id, body.parent_radio_id):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Parent radio not found")
        exclude |= _tracks_in_chain(conn, body.parent_radio_id)

    starts_with_seed = body.parent_radio_id is None
    n = RADIO_LENGTH - 1 if starts_with_seed else RADIO_LENGTH
    result = generator.generate(user_id, seed, n=n, exclude=frozenset(exclude))
    _check_result(result, exclude, n)
    tracks = [seed.id, *result.tracks] if starts_with_seed else result.tracks

    row = conn.execute(
        "insert into radios (user_id, seed_song_id, parent_radio_id, model_version,"
        " seed_strategy) values (%s, %s, %s, %s, %s) returning id",
        (user_id, seed.id, body.parent_radio_id, result.model_version, result.seed_strategy),
    ).fetchone()
    assert row is not None
    radio_id: UUID = row[0]
    with conn.cursor() as cur:
        cur.executemany(
            "insert into radio_tracks (radio_id, position, song_id) values (%s, %s, %s)",
            [(radio_id, i, song_id) for i, song_id in enumerate(tracks)],
        )
    return _load_radios(conn, user_id, radio_id=radio_id)[0]


@router.get("/radios")
def list_radios(
    conn: Conn, user_id: UserId, limit: Annotated[int, Query(ge=1, le=200)] = 50
) -> list[Radio]:
    """The user's saved radios, newest first."""
    return _load_radios(conn, user_id, limit=limit)


@router.get("/radios/{radio_id}")
def get_radio(request: Request, conn: Conn, user_id: UserId, radio_id: UUID) -> Radio:
    """A saved radio. Songs the user banned are replaced first, each at its own position,
    by a new song from the generator for the same seed (saved, so the radio stays that
    way); a banned song with no replacement is dropped. The seed at the top stays."""
    if not _owns_radio(conn, user_id, radio_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Radio not found")
    _replace_banned(conn, request.app.state.generator, user_id, radio_id)
    radio = _load_radios(conn, user_id, radio_id=radio_id)[0]
    # Left only when the generator failed or there is none: saved, but not shown.
    radio.tracks = [t for t in radio.tracks if not t.banned or _is_seed(radio, t)]
    return radio


def _is_seed(radio: Radio, track: RadioTrack) -> bool:
    """The seed a new radio starts with: the user chose it, banned or not."""
    return track.position == 0 and track.song.id == radio.seed_song.id


def _check_result(result: RadioResult, exclude: set[SongId], n: int) -> None:
    """Radios always have exactly RADIO_LENGTH tracks; a generator bug must never produce
    a broken radio."""
    tracks = result.tracks
    if len(tracks) > n or len(set(tracks)) != len(tracks) or exclude & set(tracks):
        raise RuntimeError(f"generator {result.model_version} returned an invalid radio")
    if len(tracks) < n:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            f"Could not find {RADIO_LENGTH} songs for this radio",
        )


def _replace_banned(
    conn: psycopg.Connection, generator: RadioGenerator | None, user_id: UUID, radio_id: UUID
) -> None:
    """Swap this radio's banned tracks (not the seed at the top) for new songs, in place.
    A replacement is never the seed, a banned song, or a song in any radio of this
    radio's "keep going" tree. Banned positions are filled top to bottom with the
    generator's songs in its own order (the best fit for the seed first), with no artist
    spacing. Fewer replacements than bans: the rest are dropped. If the generator fails
    (or none is configured), nothing is saved.

    The generator is asked for EXTRA_CANDIDATES more songs than bans: it is told what to
    exclude, but its songs are checked again here, and the item2vec generator can return
    fewer distinct songs than asked (picks landing on one `songs` row).

    The reads are committed before the generator runs, so no transaction sits idle
    while it works; the writes then go in their own short transaction."""
    seed_id, tracks = _radio_tracks(conn, radio_id)
    banned = banned_songs(conn, user_id)
    swap = [
        (position, song)
        for position, song in sorted(tracks.items())
        if song in banned and not (position == 0 and song == seed_id)
    ]
    if not swap or generator is None:
        return
    seed = get_songs(conn, [seed_id])[seed_id]
    exclude = {seed_id} | banned | _tracks_in_tree(conn, radio_id)
    conn.commit()
    try:
        result = generator.generate(
            user_id, seed, n=len(swap) + EXTRA_CANDIDATES, exclude=frozenset(exclude)
        )
    except Exception:
        log.exception("replacing banned songs in radio %s failed", radio_id)
        return
    candidates = [t for t in dict.fromkeys(result.tracks) if t not in exclude]
    for position, song in swap:
        # A reopen racing this one may have replaced it already: then leave it.
        deleted = conn.execute(
            "delete from radio_tracks where radio_id = %s and position = %s and song_id = %s",
            (radio_id, position, song),
        ).rowcount
        if deleted and candidates:
            conn.execute(
                "insert into radio_tracks (radio_id, position, song_id) values (%s, %s, %s)",
                (radio_id, position, candidates.pop(0)),
            )


def _radio_tracks(conn: psycopg.Connection, radio_id: UUID) -> tuple[SongId, dict[int, SongId]]:
    """The radio's seed, and its songs by position."""
    seed = conn.execute("select seed_song_id from radios where id = %s", (radio_id,)).fetchone()
    assert seed is not None
    rows = conn.execute(
        "select position, song_id from radio_tracks where radio_id = %s", (radio_id,)
    ).fetchall()
    return seed[0], {r[0]: r[1] for r in rows}


def banned_songs(conn: psycopg.Connection, user_id: UUID) -> set[SongId]:
    rows = conn.execute("select song_id from bans where user_id = %s", (user_id,)).fetchall()
    return {r[0] for r in rows}


def _owns_radio(conn: psycopg.Connection, user_id: UUID, radio_id: UUID) -> bool:
    row = conn.execute(
        "select 1 from radios where id = %s and user_id = %s", (radio_id, user_id)
    ).fetchone()
    return row is not None


def _tracks_in_chain(conn: psycopg.Connection, radio_id: UUID) -> set[SongId]:
    """Every song already played in this radio and the radios it continues."""
    rows = conn.execute(
        "with recursive chain(id) as ("
        "  select id from radios where id = %s"
        "  union select r.parent_radio_id from radios r join chain c on r.id = c.id"
        "  where r.parent_radio_id is not null"
        ") select t.song_id from radio_tracks t join chain c on t.radio_id = c.id",
        (radio_id,),
    ).fetchall()
    return {r[0] for r in rows}


def _tracks_in_tree(conn: psycopg.Connection, radio_id: UUID) -> set[SongId]:
    """Every song in the radio's "keep going" tree: the radios it continues, back to the
    first one, and every radio continuing any of those (its own continuations and its
    siblings')."""
    rows = conn.execute(
        "with recursive up(id, parent) as ("
        "  select id, parent_radio_id from radios where id = %s"
        "  union select r.id, r.parent_radio_id from radios r join up u on r.id = u.parent"
        "), tree(id) as ("
        "  select id from up where parent is null"
        "  union select r.id from radios r join tree t on r.parent_radio_id = t.id"
        ") select t.song_id from radio_tracks t join tree on t.radio_id = tree.id",
        (radio_id,),
    ).fetchall()
    return {r[0] for r in rows}


def _load_radios(
    conn: psycopg.Connection,
    user_id: UUID,
    *,
    radio_id: UUID | None = None,
    limit: int = 1,
) -> list[Radio]:
    radios = conn.execute(
        "select id, seed_song_id, parent_radio_id, model_version, seed_strategy, created_at"
        " from radios where user_id = %s and (%s::uuid is null or id = %s)"
        " order by created_at desc, id limit %s",
        (user_id, radio_id, radio_id, limit),
    ).fetchall()
    if not radios:
        return []
    tracks = conn.execute(
        "select radio_id, position, song_id from radio_tracks"
        " where radio_id = any(%s) order by radio_id, position",
        ([r[0] for r in radios],),
    ).fetchall()
    songs = get_songs(conn, {r[1] for r in radios} | {t[2] for t in tracks})
    track_ids = list({t[2] for t in tracks})
    liked = _user_songs(conn, "likes", user_id, track_ids)
    banned = _user_songs(conn, "bans", user_id, track_ids)

    by_radio: dict[UUID, list[RadioTrack]] = {r[0]: [] for r in radios}
    for rid, position, song_id in tracks:
        by_radio[rid].append(
            RadioTrack(
                position=position,
                song=songs[song_id],
                liked=song_id in liked,
                banned=song_id in banned,
            )
        )
    return [
        Radio(
            id=rid,
            seed_song=songs[seed_id],
            parent_radio_id=parent_id,
            model_version=model_version,
            seed_strategy=seed_strategy,
            created_at=created_at,
            tracks=by_radio[rid],
        )
        for rid, seed_id, parent_id, model_version, seed_strategy, created_at in radios
    ]


def _user_songs(
    conn: psycopg.Connection, table: str, user_id: UUID, song_ids: list[SongId]
) -> set[SongId]:
    """Which of these songs the user has in `likes` or `bans`."""
    rows = conn.execute(
        sql.SQL("select song_id from {} where user_id = %s and song_id = any(%s)").format(
            sql.Identifier(table)
        ),
        (user_id, song_ids),
    ).fetchall()
    return {r[0] for r in rows}
