"""The seed is in the model under another recording ID: found by title + artist ("direct").

For seeds the MBID, Apple ID and ISRC lookups miss, e.g. a recording without an ISRC in
MusicBrainz, or an Apple song other than the one the index matched. Of the songs with
the seed's title and artist (`SongIndex.rows_named`):
1. copies more than 10 s from the seed's length are dropped (when both are known);
2. the same artists beat a credit only containing them ("A & B" over "B" for "A & B");
3. then the most-listened copy wins: its vector is the best trained.
"""

from kwamz_api.generators.seeds import FoundSeed, SeedContext
from kwamz_core.song_index import IndexItem, credited_names
from kwamz_core.songs import Song

LENGTH_TOLERANCE_MS = 10_000


def in_index(ctx: SeedContext) -> FoundSeed | None:
    rows = ctx.index.rows_named(ctx.seed.title, ctx.seed.artist)
    if (best := best_copy(ctx.seed, ctx.index.items(rows))) is None:
        return None
    return FoundSeed("direct", ctx.index.vector(best.row))


def best_copy(seed: Song, items: list[IndexItem]) -> IndexItem | None:
    near = [i for i in items if _length_fits(seed.duration_ms, i.duration_ms)]
    if not near:
        return None
    artists = credited_names(seed.artist)
    return max(near, key=lambda i: (credited_names(i.artist) == artists, i.listens))


def _length_fits(seed_ms: int | None, item_ms: int | None) -> bool:
    return seed_ms is None or item_ms is None or abs(seed_ms - item_ms) <= LENGTH_TOLERANCE_MS
