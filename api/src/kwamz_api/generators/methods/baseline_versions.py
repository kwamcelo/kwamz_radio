"""The baseline with the version match on, by title: an instrumental seed (e.g. "nike air
dunks - inst") gets only instrumentals and any other seed none; live versions only when
the seed is one. The title is the only signal: the model learns from what's played
together, not from sound. A radio it makes short stays short."""

from collections.abc import Sequence

from kwamz_api.generators.item2vec import Item2VecGenerator, Item2VecSettings, neighbours_from
from kwamz_api.generators.methods import NoFill, RadioMethod
from kwamz_api.generators.seeds import SeedFinder
from kwamz_core.radio import GeneratorDeps, RadioGenerator


def build(deps: GeneratorDeps, finders: Sequence[SeedFinder] | None = None) -> RadioGenerator:
    """Like `baseline.build`, with the version match on."""
    settings = Item2VecSettings().model_copy(update={"versions": True})
    neighbours = neighbours_from(settings, deps.catalog, finders)
    return Item2VecGenerator(deps, settings, fill=NoFill(), neighbours=neighbours)


METHOD = RadioMethod(
    "baseline_versions",
    "item2vec neighbours, instrumentals and live versions only for seeds that are, no fill",
    build,
)
