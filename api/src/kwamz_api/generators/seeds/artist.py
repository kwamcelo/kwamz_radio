"""The seed isn't in the model: start from its artist, or artists like it."""

from uuid import UUID

import numpy as np

from kwamz_api.generators import lookups
from kwamz_api.generators.seeds import FoundSeed, SeedContext
from kwamz_core.song_index import Vector


def same_artist(ctx: SeedContext) -> FoundSeed | None:
    """The mean of the seed artist's songs ("fallback_artist")."""
    index = ctx.index
    artist_mbid = ctx.artist_mbid()
    rows = index.artist_rows(artist_mbid=str(artist_mbid)) if artist_mbid else None
    if rows is None or len(rows) == 0:
        rows = index.artist_rows(artist=ctx.seed.artist)
    mean = index.mean_vector(rows)
    return FoundSeed("fallback_artist", mean) if mean is not None else None


def similar_artists(ctx: SeedContext) -> FoundSeed | None:
    """The seed artist's most similar artists ("fallback_similar_artist")."""
    if (artist_mbid := ctx.artist_mbid()) is None:
        return None
    artists = lookups.similar_artists(ctx.conn, artist_mbid, ctx.fallbacks.artists)
    mean = _artists_mean(ctx, artists)
    return FoundSeed("fallback_similar_artist", mean) if mean is not None else None


def artists_sharing_tags(ctx: SeedContext) -> FoundSeed | None:
    """Artists sharing the most MusicBrainz tags with the seed's ("fallback_genre")."""
    if (artist_mbid := ctx.artist_mbid()) is None:
        return None
    artists = lookups.artists_sharing_tags(ctx.conn, artist_mbid, ctx.fallbacks.artists)
    mean = _artists_mean(ctx, artists)
    return FoundSeed("fallback_genre", mean) if mean is not None else None


def _artists_mean(ctx: SeedContext, artists: list[UUID]) -> Vector | None:
    """The mean over these artists of each artist's mean song."""
    index = ctx.index
    means = [
        m
        for a in artists
        if (m := index.mean_vector(index.artist_rows(artist_mbid=str(a)))) is not None
    ]
    return np.mean(means, axis=0).astype(np.float32) if means else None
