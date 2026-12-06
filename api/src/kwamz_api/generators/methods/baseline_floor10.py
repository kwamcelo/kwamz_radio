"""The baseline with the trust floor on: only songs at least 10 ListenBrainz users
played get the discovery bonus. Compared blind with `baseline` (floor as configured,
off by default). Left out of checks without listener data for the local index, rather
than run as a radio where no song gets the bonus."""

from kwamz_api.generators.item2vec import Item2VecGenerator, Item2VecSettings, neighbours_from
from kwamz_api.generators.methods import NoFill, RadioMethod
from kwamz_core.radio import GeneratorDeps, RadioGenerator
from kwamz_core.song_index import has_current_listeners

MIN_LISTENERS = 10


def build(deps: GeneratorDeps) -> RadioGenerator:
    settings = Item2VecSettings().model_copy(update={"discovery_min_listeners": MIN_LISTENERS})
    neighbours = neighbours_from(settings, deps.catalog)
    return Item2VecGenerator(deps, settings, fill=NoFill(), neighbours=neighbours)


def has_listener_data() -> bool:
    """The local index (ITEM2VEC_INDEX_DIR) with a current listeners.parquet."""
    folder = Item2VecSettings().index_dir
    return folder is not None and has_current_listeners(folder.resolve())


METHOD = RadioMethod(
    "baseline_floor10",
    f"baseline, discovery bonus only for songs with {MIN_LISTENERS}+ listeners, no fill",
    build,
    available=has_listener_data,
)
