"""The baseline with replays on: each song the owner played to the end on at least 5
days counts as half a like for its artist (see `kwamz_api.generators.replays`). Compared
blind with `baseline`. Only for the owner's checks, and only with the local index and the
replays file (ITEM2VEC_PERSONAL_DIR/replays.json)."""

from kwamz_api.generators.item2vec import Item2VecGenerator, Item2VecSettings, neighbours_from
from kwamz_api.generators.methods import NoFill, RadioMethod, is_personal_owner
from kwamz_core.radio import GeneratorDeps, RadioGenerator
from kwamz_core.replays import Replays


def build(deps: GeneratorDeps) -> RadioGenerator:
    settings = Item2VecSettings().model_copy(update={"replays": True})
    neighbours = neighbours_from(settings, deps.catalog)
    return Item2VecGenerator(deps, settings, fill=NoFill(), neighbours=neighbours)


def has_replays() -> bool:
    """The local index, the owner and a readable replays file (ITEM2VEC_PERSONAL_*)."""
    s = Item2VecSettings()
    if s.index_dir is None or s.personal_owner is None or s.personal_dir is None:
        return False
    try:
        Replays.load(s.personal_dir)
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return True


METHOD = RadioMethod(
    "baseline_replays",
    "baseline, owner's songs played on many days count as half a like for their artist, no fill",
    build,
    available=has_replays,
    for_user=is_personal_owner,
)
