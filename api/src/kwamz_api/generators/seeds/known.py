"""The seed itself is in the model: found by MBID, Apple ID or ISRC ("direct")."""

from kwamz_api.generators.lookups import parse_uuid
from kwamz_api.generators.seeds import FoundSeed, SeedContext, finds_seed_itself
from kwamz_core.resolver import ResolvedSong, upsert_resolved_song


@finds_seed_itself
def in_index(ctx: SeedContext) -> FoundSeed | None:
    seed, index = ctx.seed, ctx.index
    row = index.row_for(
        mbid=str(seed.mbid) if seed.mbid else None, apple_id=seed.apple_id, isrc=seed.isrc
    )
    if row is None:
        return None
    _link(ctx, row)
    return FoundSeed("direct", index.vector(row))


def _link(ctx: SeedContext, row: int) -> None:
    """Give a seed found by Apple ID or ISRC the MBID the model knows it by, so its next
    radio (and B3's evaluation) sees it as the same song."""
    seed = ctx.seed
    if seed.mbid is not None or not seed.apple_id:
        return
    [item] = ctx.index.items([row])
    if (mbid := parse_uuid(item.mbid)) is None:
        return
    upsert_resolved_song(
        ctx.conn,
        ResolvedSong(
            mbid=mbid, apple_id=seed.apple_id, title=seed.title, artist=seed.artist,
            artist_mbid=parse_uuid(item.artist_mbid),
        ),
    )  # fmt: skip
