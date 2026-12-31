"""The `stand_in` radio with the label filter on: every seed treated as unknown, and
neighbours whose artist's genre tags don't fit the seed artist's dropped. Needs the local
index and the tag file.

Also how normal radios are made with RADIO_GENERATOR=stand_in_labels (`radio`)."""

from kwamz_api.generators.item2vec import Item2VecGenerator, Item2VecSettings, neighbours_from
from kwamz_api.generators.methods import baseline_labels, forced_stand_in, has_local_index, stand_in
from kwamz_core.radio import GeneratorDeps, RadioGenerator


def available() -> bool:
    return has_local_index() and baseline_labels.has_labels()


def radio(deps: GeneratorDeps) -> RadioGenerator:
    """Normal radios made like this method: the seed through the stand-in finders, label
    filter on. Other settings (replays, version match, ...) come from the environment as
    usual. Unlike the check method it keeps the usual fill, which only runs when no
    stand-in is found at all (a filtered radio stays short). Needs ITEM2VEC_INDEX_DIR."""
    settings = Item2VecSettings().model_copy(update={"labels": True})
    neighbours = neighbours_from(settings, deps.catalog, stand_in.FINDERS)
    return Item2VecGenerator(deps, settings, neighbours=neighbours)


METHOD = forced_stand_in(
    "stand_in_labels",
    "baseline, seed forced through the stand-in, label filter on",
    baseline_labels.build,
    stand_in.FINDERS,
    available=available,
)
