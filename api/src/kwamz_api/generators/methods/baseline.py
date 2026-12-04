"""The radio as it is: item2vec neighbours of the seed, re-ranked, no labels."""

from collections.abc import Sequence

from kwamz_api.generators.item2vec import Item2VecGenerator, Item2VecSettings, neighbours_from
from kwamz_api.generators.methods import NoFill, RadioMethod
from kwamz_api.generators.seeds import SeedFinder
from kwamz_core.radio import GeneratorDeps, RadioGenerator


def build(deps: GeneratorDeps, finders: Sequence[SeedFinder] | None = None) -> RadioGenerator:
    """With `finders`, the seed's query vector comes only from those (local index only)."""
    settings = Item2VecSettings()
    return Item2VecGenerator(
        deps, settings, fill=NoFill(), neighbours=neighbours_from(settings, finders)
    )


METHOD = RadioMethod("baseline", "item2vec neighbours, re-ranked, no fill", build)
