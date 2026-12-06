"""Replays count as likes: the songs the owner plays to the end on many days
(`kwamz_core.replays`) each count as `replays_weight` of a like for their artist, in the
owner's radios only. Only the artist's affinity changes: the songs themselves get no
boost of their own (a radio is for finding new songs, not replaying these).

A song is found in the model as the playlist songs are, by Apple ID, else by title and
artist (`SongIndex.rows_named`); its artist is the model's name for it (most-listened
copy), so it matches the candidates' artists. Songs the model doesn't know are left out.
"""

from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from uuid import UUID

import numpy as np

from kwamz_core.replays import Replays
from kwamz_core.song_index import IndexItem, SongIndex


@dataclass(frozen=True)
class OwnerReplays:
    """The owner and their replayed songs' artists: the model's artist name -> how many
    replayed songs. Finding them in the index takes seconds, so `load` runs on the
    owner's first radio, not when the generator is built."""

    owner: UUID
    load: Callable[[], Counter[str]]

    @classmethod
    def of(cls, owner: UUID, artists: Counter[str]) -> "OwnerReplays":
        return cls(owner, lambda: artists)


def replayed_artists(replays: Replays, index: SongIndex) -> Counter[str]:
    """Per artist (as the model names it), how many of the replayed songs are theirs."""
    # Thousands of songs: one lookup by Apple ID and one `items` call for them all.
    wanted = {a for song in replays.songs for a in song.apple_ids}
    by_id = index.rows_matching(apple_ids=wanted) if wanted else np.empty(0, np.int64)
    rows_of: dict[str, list[int]] = defaultdict(list)
    for item in index.items(by_id):
        rows_of[item.apple_id or ""].append(item.row)
    found: list[list[int]] = []
    for song in replays.songs:
        rows = [r for a in song.apple_ids for r in rows_of.get(a, [])]
        found.append(rows or index.rows_named(song.title, song.artist).tolist())
    every = sorted({r for rows in found for r in rows})
    by_row: dict[int, IndexItem] = {i.row: i for i in index.items(every)}
    artists: Counter[str] = Counter()
    for rows in found:
        items = [i for r in rows if (i := by_row[r]).artist]
        if items:
            best = max(items, key=lambda i: (i.listens, -i.row))
            artists[best.artist or ""] += 1
    return artists
