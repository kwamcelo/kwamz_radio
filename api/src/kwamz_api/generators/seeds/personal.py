"""The seed isn't in the model, but it is in the owner's playlists ("fallback_personal").

Its stand-in is the weighted mean of the model songs it shares the most playlists with
(the tight group, not every song in those playlists; weights from
`PersonalPlaylists.co_occurring`). If the seed artist has at least MIN_ARTIST_SONGS in
the model and the stand-in is far from them, the playlists say little about how the seed
sounds, so the next finder takes over. Only the owner's radios use the owner's playlists.
"""

import numpy as np

from kwamz_api.generators.seeds import FoundSeed, SeedContext
from kwamz_core.song_index import IndexItem, Vector

# Fewer songs in common with the seed than this say too little to stand in for it.
MIN_GROUP = 3
# The artist check needs this many of the artist's songs; with fewer it is skipped.
MIN_ARTIST_SONGS = 3


def playlist_stand_in(ctx: SeedContext) -> FoundSeed | None:
    personal, seed = ctx.personal, ctx.seed
    if personal is None or ctx.user_id != personal.owner or not seed.apple_id:
        return None
    group = tight_group(ctx)
    if len(group) < MIN_GROUP:
        return None
    vector = _weighted_mean(ctx, group)
    artist = _artist_mean(ctx)
    if artist is not None and _cosine(vector, artist) < personal.min_artist_similarity:
        return None
    return FoundSeed("fallback_personal", vector)


def tight_group(ctx: SeedContext) -> list[tuple[IndexItem, float]]:
    """The model songs sharing the most playlists with the seed, with their weights,
    strongest first (one row per Apple song). At most `group` of them, but songs tied at
    the cut (e.g. the rest of one playlist) are never picked between by ID: they are
    left out together, or, if that leaves fewer than MIN_GROUP, all taken (no ranking to
    go on, e.g. the seed is in one playlist)."""
    assert ctx.personal is not None and ctx.seed.apple_id
    weights = ctx.personal.playlists.co_occurring(ctx.seed.apple_id)
    if not weights:
        return []
    same = ctx.personal.playlists.same
    found: dict[str, IndexItem] = {}
    rows = ctx.index.rows_matching(apple_ids=weights)
    # Never the seed itself (a forced stand-in for a seed the model knows).
    rows = np.setdiff1d(rows, ctx.own_rows())
    for item in ctx.index.items(rows):
        a = item.apple_id
        # one row per song, whichever of its Apple IDs the model has
        if a is not None and a not in found and not any(b in found for b in same.get(a, ())):
            found[a] = item
    ranked = [
        (i, weights[i.apple_id or ""])
        for i in sorted(found.values(), key=lambda i: (-weights[i.apple_id or ""], i.apple_id))
    ]
    size = ctx.personal.group
    if size < len(ranked) and ranked[size][1] == ranked[size - 1][1]:
        tied = ranked[size][1]
        above = [r for r in ranked if r[1] > tied]
        return above if len(above) >= MIN_GROUP else [r for r in ranked if r[1] >= tied]
    return ranked[:size]


def _unit(v: Vector) -> Vector:
    norm = float(np.linalg.norm(v))
    return v / norm if norm else v


def _weighted_mean(ctx: SeedContext, group: list[tuple[IndexItem, float]]) -> Vector:
    vectors = np.stack([_unit(ctx.index.vector(item.row)) for item, _ in group])
    weights = np.asarray([w for _, w in group], dtype=np.float32)
    return (weights @ vectors / weights.sum()).astype(np.float32)


def _artist_mean(ctx: SeedContext) -> Vector | None:
    index, artist_mbid = ctx.index, ctx.artist_mbid()
    rows = index.artist_rows(artist_mbid=str(artist_mbid)) if artist_mbid else None
    if rows is None or len(rows) == 0:
        rows = index.artist_rows(artist=ctx.seed.artist)
    rows = np.setdiff1d(rows, ctx.own_rows())  # never the seed itself
    return index.mean_vector(rows) if len(rows) >= MIN_ARTIST_SONGS else None


def _cosine(a: Vector, b: Vector) -> float:
    return float(_unit(a) @ _unit(b))
