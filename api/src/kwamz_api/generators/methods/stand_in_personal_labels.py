"""The `stand_in_personal` radio with the label filter on. Only for the owner's checks,
and only with the owner's playlists and the tag file configured."""

from kwamz_api.generators.methods import (
    baseline_labels,
    forced_stand_in,
    has_personal,
    is_personal_owner,
    stand_in_personal,
)


def available() -> bool:
    return has_personal() and baseline_labels.has_labels()


METHOD = forced_stand_in(
    "stand_in_personal_labels",
    "baseline, seed forced through the stand-in, owner's playlists first, label filter on",
    baseline_labels.build,
    stand_in_personal.FINDERS,
    available=available,
    for_user=is_personal_owner,
)
