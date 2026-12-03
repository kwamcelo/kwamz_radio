"""Radio methods: the ways of making a radio that a radio check compares, blind.

Each method lives in its own module and is listed in `_all()`. A new method (labels on,
the discovery bonus, the personal layer, ...) is a new module plus one line there.

Unlike the live generator, a method never tops a radio up from elsewhere: a radio that
comes up short is shown short, because that is itself a result.
"""

from collections.abc import Callable
from dataclasses import dataclass
from uuid import UUID

from kwamz_core.radio import RADIO_LENGTH, GeneratorDeps, RadioGenerator, RadioResult
from kwamz_core.songs import Song, SongId


@dataclass(frozen=True)
class RadioMethod:
    name: str  # stored in check results; never shown to the person scoring
    description: str
    build: Callable[[GeneratorDeps], RadioGenerator]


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
    from kwamz_api.generators.methods import baseline

    return (baseline.METHOD,)


METHODS: dict[str, RadioMethod] = {m.name: m for m in _all()}
