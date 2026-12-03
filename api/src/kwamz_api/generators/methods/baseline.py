"""The radio as it is: item2vec neighbours of the seed, re-ranked, no labels."""

from kwamz_api.generators.item2vec import Item2VecGenerator
from kwamz_api.generators.methods import NoFill, RadioMethod
from kwamz_core.radio import GeneratorDeps, RadioGenerator


def build(deps: GeneratorDeps) -> RadioGenerator:
    return Item2VecGenerator(deps, fill=NoFill())


METHOD = RadioMethod("baseline", "item2vec neighbours, re-ranked, no fill", build)
