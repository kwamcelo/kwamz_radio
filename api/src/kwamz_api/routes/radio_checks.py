"""Dev-only radio checks (DEV_TOOLS=1): blind radios per method, scored song by song.
Without DEV_TOOLS every route here answers 404."""

from collections.abc import Callable, Coroutine
from typing import Any
from uuid import UUID

from fastapi import HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute

from kwamz_api.auth import UserId
from kwamz_api.db import Conn
from kwamz_api.radio_checks import (
    Check,
    CheckNotFound,
    NotInCheck,
    RadioChecks,
    TesterChecksUnavailable,
    TesterNotFound,
)
from kwamz_api.routes import make_router
from kwamz_api.routes.radios import banned_songs
from kwamz_api.schemas import (
    CheckRadio,
    CreateRadioCheck,
    RadioCheck,
    Tester,
    TesterConsent,
    Vote,
)
from kwamz_core.songs import SongId, get_songs

router = make_router("dev")

NO_TESTER_CHECKS = (
    "Tester checks need baseline and baseline_labels: set ITEM2VEC_LABELS_PATH to the tag file."
)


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
    come back short (`short_by`), never topped up. With `tester_id`, a tester's check."""
    checks = _checks(request)
    seed = get_songs(conn, [body.seed_song_id]).get(body.seed_song_id)
    if seed is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Seed song not found")
    if body.tester_id is not None:
        try:
            return _response(checks.create_for_tester(conn, body.tester_id, seed))
        except TesterChecksUnavailable:
            raise HTTPException(status.HTTP_409_CONFLICT, NO_TESTER_CHECKS) from None
        except TesterNotFound:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Tester not found") from None
    exclude = frozenset(banned_songs(conn, user_id))
    return _response(checks.create(conn, user_id, seed, body.songs_per_radio, exclude))


class _NoEcho(APIRoute):
    """Validation errors that name the bad fields but never echo what was sent (the
    default 422 repeats the input, here a tester's name)."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def route(request: Request) -> Response:
            try:
                return await handler(request)
            except RequestValidationError as e:
                fields = sorted({str(err["loc"][-1]) for err in e.errors() if err.get("loc")})
                detail = f"Missing or invalid: {', '.join(fields) or 'request body'}."
                return JSONResponse({"detail": detail}, status.HTTP_422_UNPROCESSABLE_CONTENT)

        return route


def add_tester(request: Request, user_id: UserId, body: TesterConsent) -> Tester:
    """A tester accepted the consent text: their name is saved with it, only in the
    consent file, and they get a random ID for their checks. Refused (409) when tester
    checks can't be made here, before anything is saved."""
    checks = _checks(request)
    try:
        return Tester(id=checks.add_tester(body.first_name, body.last_name, body.consent_text))
    except TesterChecksUnavailable:
        raise HTTPException(status.HTTP_409_CONFLICT, NO_TESTER_CHECKS) from None


router.add_api_route(
    "/dev/radio-checks/testers",
    add_tester,
    methods=["POST"],
    status_code=status.HTTP_201_CREATED,
    route_class_override=_NoEcho,
)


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
