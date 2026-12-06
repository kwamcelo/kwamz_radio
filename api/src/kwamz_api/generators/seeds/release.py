"""The seed isn't in the model, but songs on its release are ("fallback_release").

The release (album, EP or single) comes from Apple Music (`apple_release`, within a
short budget). Its songs are found in the model by Apple ID, ISRC or title + artist (as
`by_name` does). The seed and every version of it are left out: the same Apple ID or
ISRC, a model song the seed's title + artist name, and any track whose title differs
only after " (", " [" or " - " (`dummy.title_key`: vocal and instrumental, remixes,
sped up, edits sound too different to stand in). The stand-in is the mean of the songs
found, if at least MIN_KNOWN. Compilations are skipped: their songs say little
about the seed. A stand-in, not the seed itself: for everyone's radios, and in
STAND_IN_FINDERS (forced stand-ins), where the seed's own rows (`own_rows`) and model
songs titled as a version of it are left out too.
"""

import numpy as np

from kwamz_api.generators.dummy import title_key
from kwamz_api.generators.seeds import FoundSeed, SeedContext
from kwamz_api.generators.seeds.by_name import best_copy
from kwamz_core.song_index import Rows
from kwamz_core.songs import AppleRelease

# Fewer of the release's songs in the model than this say too little about the seed.
MIN_KNOWN = 2


def same_release(ctx: SeedContext) -> FoundSeed | None:
    if ctx.releases is None or not ctx.seed.apple_id:
        return None
    release = ctx.releases.release(ctx.seed.apple_id)
    if release is None or release.compilation:
        return None
    rows = known_rows(ctx, release)
    if len(rows) < MIN_KNOWN:
        return None
    vector = ctx.mean(rows)
    return FoundSeed("fallback_release", vector) if vector is not None else None


def known_rows(ctx: SeedContext, release: AppleRelease) -> Rows:
    """The model songs on the release, the seed's versions left out (one row each)."""
    seed, index = ctx.seed, ctx.index
    title = title_key(seed.title)
    isrc = (seed.isrc or "").upper()
    own = set(index.rows_named(seed.title, seed.artist).tolist())
    rows: set[int] = set()
    for track in release.tracks:
        if (
            track.apple_id == seed.apple_id
            or (isrc and (track.isrc or "").upper() == isrc)
            or title_key(track.title) == title
        ):
            continue
        row = index.row_for(apple_id=track.apple_id, isrc=track.isrc)
        if row is None:
            copy = best_copy(track, index.items(index.rows_named(track.title, track.artist)))
            row = copy.row if copy is not None else None
        if row is not None and row not in own and not ctx.is_own(row):
            rows.add(row)
    # A track found under another title (by ISRC) can still be a version in the model.
    kept = [i.row for i in index.items(sorted(rows)) if title_key(i.title or "") != title]
    return np.asarray(kept, dtype=np.int64)
