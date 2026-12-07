"""The baseline with the label filter on: neighbours whose artist's labels don't fit the
seed artist's are dropped. Labels are MusicBrainz genre tags, with Discogs styles as the
fallback for untagged artists when ITEM2VEC_LABELS_DISCOGS_PATH is set (see
`kwamz_api.generators.labels`). On here whatever ITEM2VEC_LABELS says; left out of checks
without the MusicBrainz tag file."""

from collections.abc import Sequence

from kwamz_api.generators.item2vec import Item2VecGenerator, Item2VecSettings, neighbours_from
from kwamz_api.generators.methods import NoFill, RadioMethod
from kwamz_api.generators.seeds import SeedFinder
from kwamz_core.radio import GeneratorDeps, RadioGenerator


def has_labels() -> bool:
    """The tag file is there (ITEM2VEC_LABELS_PATH). ITEM2VEC_LABELS doesn't matter."""
    path = Item2VecSettings().labels_path
    return path is not None and path.is_file()


def build(deps: GeneratorDeps, finders: Sequence[SeedFinder] | None = None) -> RadioGenerator:
    """Like `baseline.build`, with the label filter on."""
    settings = Item2VecSettings().model_copy(update={"labels": True})
    neighbours = neighbours_from(settings, deps.catalog, finders)
    return Item2VecGenerator(deps, settings, fill=NoFill(), neighbours=neighbours)


METHOD = RadioMethod(
    "baseline_labels",
    "item2vec neighbours, label filter on, re-ranked, no fill",
    build,
    available=has_labels,
)
