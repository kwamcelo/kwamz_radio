"""Radio methods: the ways of making a radio that a radio check compares, blind.

Each method lives in its own module and is listed in `_all()`. A new method (labels on,
the discovery bonus, the personal layer, ...) is a new module plus one line there.

Unlike the live generator, a method never tops a radio up from elsewhere: a radio that
comes up short is shown short, because that is itself a result.

A forced stand-in method (`forced_stand_in`) treats every seed as unknown: it skips the
finders that find the seed itself, so even a seed the model knows gets a stand-in. For
those seeds a check also saves how close the stand-in is to the real seed.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from uuid import UUID

import psycopg

from kwamz_api.generators.seeds import (
    STAND_IN_FINDERS,
    Fallbacks,
    SeedContext,
    SeedFinder,
    StandIn,
    measure_stand_in,
)
from kwamz_core.radio import RADIO_LENGTH, GeneratorDeps, RadioGenerator, RadioResult
from kwamz_core.songs import Song, SongId

type MeasureStandIn = Callable[[psycopg.Connection, Song, Sequence[SeedFinder]], StandIn]


@dataclass(frozen=True)
class RadioMethod:
    name: str  # stored in check results; never shown to the person scoring
    description: str
    build: Callable[[GeneratorDeps], RadioGenerator]
    # Set for a forced stand-in method: the finders that make its query vector.
    stand_in: Sequence[SeedFinder] | None = None


def forced_stand_in(
    name: str,
    description: str,
    build: Callable[[GeneratorDeps, Sequence[SeedFinder]], RadioGenerator],
    finders: Sequence[SeedFinder] = STAND_IN_FINDERS,
) -> RadioMethod:
    """A method built with these finders only (never the seed itself)."""
    return RadioMethod(name, description, lambda deps: build(deps, finders), stand_in=finders)


def has_local_index() -> bool:
    """Forced stand-ins need the local song index (ITEM2VEC_INDEX_DIR)."""
    from kwamz_api.generators.item2vec import Item2VecSettings

    return Item2VecSettings().index_dir is not None


def measure_on_local_index(
    conn: psycopg.Connection, seed: Song, finders: Sequence[SeedFinder]
) -> StandIn:
    """`measure_stand_in` with the API's local index (nothing found without one)."""
    from kwamz_api.generators.item2vec import Item2VecSettings, local_index

    settings = Item2VecSettings()
    if (index := local_index(settings)) is None:
        return StandIn(None, None)
    fallbacks = Fallbacks(settings.fallback_artists, settings.fallback_songs)
    return measure_stand_in(SeedContext(conn, seed, index, fallbacks), finders)


class NoFill:
    """A fill that adds nothing, so a short radio stays short."""

    version = "no-fill"

    def generate(
        self,
        user_id: UUID,
        seed: Song,
        n: int = RADIO_LENGTH,
        exclude: frozenset[SongId] = frozenset(),
    ) -> RadioResult:
        return RadioResult(tracks=[], seed_strategy="direct", model_version=self.version)


def _all() -> tuple[RadioMethod, ...]:
    from kwamz_api.generators.methods import baseline, stand_in

    return (baseline.METHOD, stand_in.METHOD)


METHODS: dict[str, RadioMethod] = {m.name: m for m in _all()}
