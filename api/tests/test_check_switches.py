"""Radio-check methods set their own switches, whatever the environment turns on for
normal radios; RADIO_GENERATOR=stand_in_labels makes normal radios like that method."""

from pathlib import Path

import pytest
from psycopg_pool import ConnectionPool

from kwamz_api.generators import load_generator
from kwamz_api.generators.item2vec import Item2VecGenerator, Item2VecSettings
from kwamz_api.generators.methods import METHODS, NoFill, stand_in
from kwamz_api.generators.neighbours import LocalNeighbours
from kwamz_core.radio import GeneratorDeps
from kwamz_core.testing.song_index import write_index
from tests.test_item2vec_local import World, db, direction, pool, world

__all__ = ["db", "pool", "world"]  # fixtures, imported for pytest

SWITCHES = ("labels", "replays", "versions", "discovery_min_listeners")
# What each method turns on; every other switch is off.
TURNS_ON = {
    "baseline_labels": {"labels": True},
    "stand_in_labels": {"labels": True},
    "stand_in_personal_labels": {"labels": True},
    "baseline_replays": {"replays": True},
    "baseline_versions": {"versions": True},
    "baseline_floor10": {"discovery_min_listeners": 10},
}


def _switches(settings: Item2VecSettings) -> dict[str, object]:
    return {name: getattr(settings, name) for name in SWITCHES}


@pytest.fixture
def everything_on(world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every switch on in the environment, and a local index for the stand-in methods."""
    world.cluster("Near", direction(world.rng), 3)
    folder = write_index(tmp_path / "index", world.items, world.vectors)
    monkeypatch.setenv("ITEM2VEC_INDEX_DIR", str(folder))
    for name in ("LABELS", "REPLAYS", "VERSIONS"):
        monkeypatch.setenv(f"ITEM2VEC_{name}", "true")
    monkeypatch.setenv("ITEM2VEC_DISCOVERY_MIN_LISTENERS", "50")


@pytest.mark.usefixtures("everything_on")
def test_check_methods_ignore_switches_turned_on_for_normal_radios(
    pool: ConnectionPool,
) -> None:
    off = {"labels": False, "replays": False, "versions": False, "discovery_min_listeners": 0}
    deps = GeneratorDeps(pool=pool, catalog=None)
    checked = 0
    for name, method in METHODS.items():
        gen = method.build(deps)
        if not isinstance(gen, Item2VecGenerator):
            continue  # old_dummy
        settings = gen._settings  # pyright: ignore[reportPrivateUsage]
        assert _switches(settings) == off | TURNS_ON.get(name, {}), name
        checked += 1
    assert checked == len(METHODS) - 1


@pytest.mark.usefixtures("everything_on")
def test_normal_radios_like_stand_in_labels(pool: ConnectionPool) -> None:
    gen = load_generator("stand_in_labels", GeneratorDeps(pool=pool, catalog=None))

    assert isinstance(gen, Item2VecGenerator)
    assert isinstance(gen.neighbours, LocalNeighbours)
    assert gen.neighbours.finders == stand_in.FINDERS
    settings = gen._settings  # pyright: ignore[reportPrivateUsage]
    # Labels always; the rest as the environment says, unlike a check.
    assert _switches(settings) == {
        "labels": True,
        "replays": True,
        "versions": True,
        "discovery_min_listeners": 50,
    }
    assert not isinstance(gen._fill, NoFill)  # pyright: ignore[reportPrivateUsage]


def test_normal_stand_in_labels_radios_need_the_local_index(
    pool: ConnectionPool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ITEM2VEC_INDEX_DIR", raising=False)
    with pytest.raises(ValueError, match="ITEM2VEC_INDEX_DIR"):
        load_generator("stand_in_labels", GeneratorDeps(pool=pool, catalog=None))


def test_unknown_generators_list_stand_in_labels() -> None:
    with pytest.raises(ValueError, match="stand_in_labels"):
        load_generator("nope", GeneratorDeps(pool=None, catalog=None))  # type: ignore[arg-type]
