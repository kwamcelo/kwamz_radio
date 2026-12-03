"""Last resort: the songs sharing the most Apple genres with the seed ("fallback_genre")."""

from kwamz_api.generators.lookups import apple_genres as genres_of
from kwamz_api.generators.seeds import FoundSeed, SeedContext


def apple_genres(ctx: SeedContext) -> FoundSeed | None:
    if not (genres := genres_of(ctx.seed)):
        return None
    mean = ctx.index.mean_vector(ctx.index.genre_rows(genres))
    return FoundSeed("fallback_genre", mean) if mean is not None else None
