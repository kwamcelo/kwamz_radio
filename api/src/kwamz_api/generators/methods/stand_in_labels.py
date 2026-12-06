"""The `stand_in` radio with the label filter on: every seed treated as unknown, and
neighbours whose artist's genre tags don't fit the seed artist's dropped. Needs the local
index and the tag file."""

from kwamz_api.generators.methods import baseline_labels, forced_stand_in, has_local_index, stand_in


def available() -> bool:
    return has_local_index() and baseline_labels.has_labels()


METHOD = forced_stand_in(
    "stand_in_labels",
    "baseline, seed forced through the stand-in, label filter on",
    baseline_labels.build,
    stand_in.FINDERS,
    available=available,
)
