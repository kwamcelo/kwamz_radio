"""Radio methods: the ways of making a radio that a radio check compares, blind.

Each method lives in its own module and is listed in `_all()`. A new method (labels on,
the discovery bonus, the personal layer, ...) is a new module plus one line there.

Unlike the live generator, a method never tops a radio up from elsewhere: a radio that
comes up short is shown short, because that is itself a result.

A forced stand-in method (`forced_stand_in`) treats every seed as unknown: it skips the
finders that find the seed itself, so even a seed the model knows gets a stand-in. For
those seeds a check also saves how close the stand-in is to the real seed. A method a
check can't build here (`available`, e.g. no local index) is left out of the check.

Every method sets its own switches (`check_settings`): what .env turns on for normal
radios (ITEM2VEC_LABELS, ...) never leaks into a check, so `baseline` stays the radio
without them.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import UUID

import psycopg

from kwamz_api.generators.seeds import STAND_IN_FINDERS, SeedFinder, StandIn
from kwamz_core.radio import RADIO_LENGTH, GeneratorDeps, RadioGenerator, RadioResult
from kwamz_core.songs import Song, SongId

if TYPE_CHECKING:
    from kwamz_api.generators.item2vec import Item2VecSettings

type RunForced = Callable[
    [psycopg.Connection, RadioGenerator, UUID, Song, int, frozenset[SongId]],
    tuple[RadioResult, StandIn | None],
]


def _always() -> bool:
    return True


def _anyone(_user_id: UUID) -> bool:
    return True


@dataclass(frozen=True)
class RadioMethod:
    name: str  # stored in check results; never shown to the person scoring
    description: str
    build: Callable[[GeneratorDeps], RadioGenerator]
    # Set for a forced stand-in method: the finders that make its query vector.
    stand_in: Sequence[SeedFinder] | None = None
    # Whether the method can be built here; checks leave it out otherwise.
    available: Callable[[], bool] = _always
    # Whether it applies to this user's checks (e.g. only the owner's playlists).
    for_user: Callable[[UUID], bool] = _anyone


# The switches a check compares, all off unless a method turns them on.
SWITCHES_OFF: dict[str, Any] = {
    "labels": False,
    "replays": False,
    "versions": False,
    "discovery_min_listeners": 0,
}


def check_settings(**on: Any) -> "Item2VecSettings":
    """The settings from .env with every switch off, then the ones a method turns on."""
    from kwamz_api.generators.item2vec import Item2VecSettings

    return Item2VecSettings().model_copy(update=SWITCHES_OFF | on)


def has_local_index() -> bool:
    """Forced stand-ins need the local song index (ITEM2VEC_INDEX_DIR)."""
    from kwamz_api.generators.item2vec import Item2VecSettings

    return Item2VecSettings().index_dir is not None


def has_personal() -> bool:
    """The local index and the owner's playlists (ITEM2VEC_PERSONAL_*)."""
    from kwamz_api.generators.item2vec import Item2VecSettings, personal_from

    settings = Item2VecSettings()
    return settings.index_dir is not None and personal_from(settings) is not None


def is_personal_owner(user_id: UUID) -> bool:
    """Whether these are the owner's checks (ITEM2VEC_PERSONAL_OWNER)."""
    from kwamz_api.generators.item2vec import Item2VecSettings

    return Item2VecSettings().personal_owner == user_id


def forced_stand_in(
    name: str,
    description: str,
    build: Callable[[GeneratorDeps, Sequence[SeedFinder]], RadioGenerator],
    finders: Sequence[SeedFinder] = STAND_IN_FINDERS,
    available: Callable[[], bool] = has_local_index,
    for_user: Callable[[UUID], bool] = _anyone,
) -> RadioMethod:
    """A method built with these finders only (never the seed itself)."""
    return RadioMethod(
        name,
        description,
        lambda deps: build(deps, finders),
        stand_in=finders,
        available=available,
        for_user=for_user,
    )


def run_and_measure(
    conn: psycopg.Connection,
    generator: RadioGenerator,
    user_id: UUID,
    seed: Song,
    n: int,
    exclude: frozenset[SongId],
) -> tuple[RadioResult, StandIn | None]:
    """A forced radio, and the stand-in it actually started from with its closeness to
    the seed's own vector. The stand-in is None when it couldn't be measured (not an
    item2vec generator on the local index)."""
    from kwamz_api.generators.item2vec import Item2VecGenerator
    from kwamz_api.generators.neighbours import LocalNeighbours

    if not (
        isinstance(generator, Item2VecGenerator)
        and isinstance(neighbours := generator.neighbours, LocalNeighbours)
    ):
        return generator.generate(user_id, seed, n=n, exclude=exclude), None
    result, query = generator.generate_traced(user_id, seed, n=n, exclude=exclude)
    if query is None:
        return result, StandIn(None, None)
    closeness = neighbours.closeness(conn, seed, query.vector, generator.fallbacks)
    return result, StandIn(query.strategy, closeness)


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
    from kwamz_api.generators.methods import (
        baseline,
        baseline_floor10,
        baseline_labels,
        baseline_replays,
        baseline_versions,
        old_dummy,
        similar_artists,
        stand_in,
        stand_in_labels,
        stand_in_personal,
        stand_in_personal_labels,
    )

    return (
        baseline.METHOD,
        stand_in.METHOD,
        stand_in_personal.METHOD,
        baseline_labels.METHOD,
        stand_in_labels.METHOD,
        stand_in_personal_labels.METHOD,
        baseline_floor10.METHOD,
        baseline_replays.METHOD,
        old_dummy.METHOD,
        similar_artists.METHOD,
        baseline_versions.METHOD,
    )


METHODS: dict[str, RadioMethod] = {m.name: m for m in _all()}
