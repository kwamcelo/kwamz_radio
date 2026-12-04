"""The `stand_in` radio with the owner's playlists first: the songs sharing the most
playlists with the seed, then the same fallbacks. Only for the owner's checks, and only
when the playlists are configured (ITEM2VEC_PERSONAL_*)."""

from kwamz_api.generators.methods import (
    baseline,
    forced_stand_in,
    has_personal,
    is_personal_owner,
    stand_in,
)
from kwamz_api.generators.seeds import personal

FINDERS = (personal.playlist_stand_in, *stand_in.FINDERS)

METHOD = forced_stand_in(
    "stand_in_personal",
    "baseline, seed forced through the stand-in, owner's playlists first",
    baseline.build,
    FINDERS,
    available=has_personal,
    for_user=is_personal_owner,
)
