"""The radio as it was before item2vec (`dummy-v1`, e.g. the owner's radios of
2026-11-28): the seed artist's songs, then similar artists' Apple top songs, then the
seed's genre chart and the overall chart. No similarity model. Here only to compare
against, blind; it is not a discovery radio (its charts are what everyone plays)."""

from kwamz_api.generators.dummy import DummyGenerator
from kwamz_api.generators.methods import RadioMethod
from kwamz_core.radio import GeneratorDeps, RadioGenerator


def build(deps: GeneratorDeps) -> RadioGenerator:
    return DummyGenerator(deps)


METHOD = RadioMethod(
    "old_dummy", "the pre-item2vec radio: seed artist, similar artists, charts", build
)
