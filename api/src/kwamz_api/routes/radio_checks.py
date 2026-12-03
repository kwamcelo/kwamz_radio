"""Dev-only radio checks (DEV_TOOLS=1): blind radios per method, scored song by song.
Without DEV_TOOLS every route here answers 404."""

from uuid import UUID

from fastapi import HTTPException, Request, status

from kwamz_api.auth import UserId
from kwamz_api.db import Conn
from kwamz_api.radio_checks import Check, CheckNotFound, NotInCheck, RadioChecks
from kwamz_api.routes import make_router
from kwamz_api.routes.radios import banned_songs
from kwamz_api.schemas import CheckRadio, CreateRadioCheck, RadioCheck, Vote
from kwamz_core.songs import SongId, get_songs

router = make_router("dev")


def _checks(request: Request) -> RadioChecks:
    checks: RadioChecks | None = request.app.state.radio_checks
    if checks is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not Found")
    return checks


@router.post("/dev/radio-checks", status_code=status.HTTP_201_CREATED)
def create_radio_check(
    request: Request, conn: Conn, user_id: UserId, body: CreateRadioCheck
) -> RadioCheck:
    """One blind radio per method from this seed. Radios that can't find enough songs
    come back short (`short_by`), never topped up."""
    checks = _checks(request)
    seed = get_songs(conn, [body.seed_song_id]).get(body.seed_song_id)
    if seed is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Seed song not found")
    exclude = frozenset(banned_songs(conn, user_id))
    return _response(checks.create(conn, user_id, seed, body.songs_per_radio, exclude))


@router.get("/dev/radio-checks/{check_id}")
def get_radio_check(request: Request, conn: Conn, user_id: UserId, check_id: UUID) -> RadioCheck:
    checks = _checks(request)
    try:
        return _response(checks.get(conn, check_id))
    except CheckNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Radio check not found") from None


@router.put("/dev/radio-checks/{check_id}/votes/{song_id}")
def vote_radio_check(
    request: Request, conn: Conn, user_id: UserId, check_id: UUID, song_id: SongId, body: Vote
) -> RadioCheck:
    """Similar to the seed, yes or no. Counts for every radio the song is in."""
    checks = _checks(request)
    try:
        return _response(checks.vote(conn, check_id, song_id, body.similar))
    except CheckNotFound:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Radio check not found") from None
    except NotInCheck:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Song not in this check") from None


def _response(check: Check) -> RadioCheck:
    return RadioCheck(
        id=check.id,
        seed_song=check.seed,
        songs_per_radio=check.songs_per_radio,
        radios=[
            CheckRadio(label=r.label, tracks=r.tracks, short_by=r.short_by) for r in check.radios
        ],
        votes=check.votes,
    )
