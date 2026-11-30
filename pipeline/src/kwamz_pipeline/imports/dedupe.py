"""Drop plays that two exports both recorded.

Someone who used Spotify and Apple Music in the same period (or scrobbled one into the
other) can have the same play in both exports. Rules:

* Exact duplicates within one source (same song, same start time) are dropped.
* An Apple play is a duplicate of a Spotify play when it is the same song and the two
  start within `WINDOW_MS` (±2 min) of each other. The Spotify copy is kept: it has
  richer start/end reasons. Each Spotify play absorbs at most one Apple play, the
  nearest in time.
* "Same song" means the same resolved song (when both were resolved) **or** the same
  normalised artist + title (`kwamz_core.resolver.normalize`), so a song that only one
  side resolved, or that the two exports spell slightly differently, still matches.
"""

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from kwamz_core.resolver import normalize
from kwamz_pipeline.imports.plays import Source

WINDOW_MS = 2 * 60 * 1000


class Dedupable(Protocol):
    @property
    def artist(self) -> str: ...
    @property
    def title(self) -> str: ...
    @property
    def ts(self) -> int: ...
    @property
    def source(self) -> Source: ...


@dataclass(slots=True)
class DedupeStats:
    exact_duplicates: int = 0
    cross_source_duplicates: int = 0


def text_key(play: Dedupable) -> str:
    return f"text:{normalize(play.artist)}\x1f{normalize(play.title)}"


def dedupe[P: Dedupable](
    plays: Sequence[P],
    song_key: Callable[[P], str | None] = lambda _p: None,
    window_ms: int = WINDOW_MS,
    stats: DedupeStats | None = None,
) -> list[P]:
    """`plays` without duplicates, sorted by start time. `song_key` gives a play's
    resolved song (or None); text keys are always used as well."""
    stats = stats if stats is not None else DedupeStats()

    def keys(p: P) -> list[str]:
        song = song_key(p)
        return [text_key(p)] + ([f"song:{song}"] if song else [])

    ordered = sorted(plays, key=lambda p: (p.ts, p.source, p.artist, p.title))
    seen: set[tuple[Source, str, int]] = set()
    unique: list[P] = []
    for p in ordered:
        ks = keys(p)
        if any((p.source, k, p.ts) in seen for k in ks):
            stats.exact_duplicates += 1
            continue
        seen.update((p.source, k, p.ts) for k in ks)
        unique.append(p)

    # Spotify plays indexed by every key, as sorted start times.
    spotify_ts: dict[str, list[int]] = defaultdict(list)
    spotify_ids: dict[str, list[int]] = defaultdict(list)
    for i, p in enumerate(unique):
        if p.source == Source.SPOTIFY:
            for k in keys(p):
                spotify_ts[k].append(p.ts)  # `unique` is sorted by ts
                spotify_ids[k].append(i)

    used: set[int] = set()
    dropped: set[int] = set()
    for i, p in enumerate(unique):
        if p.source != Source.APPLE:
            continue
        best: tuple[int, int] | None = None  # (distance, spotify index)
        for k in keys(p):
            times, ids = spotify_ts.get(k, []), spotify_ids.get(k, [])
            j = bisect_left(times, p.ts - window_ms)
            while j < len(times) and times[j] <= p.ts + window_ms:
                if ids[j] not in used:
                    candidate = (abs(times[j] - p.ts), ids[j])
                    best = candidate if best is None else min(best, candidate)
                j += 1
        if best is not None:
            used.add(best[1])
            dropped.add(i)
    stats.cross_source_duplicates += len(dropped)
    return [p for i, p in enumerate(unique) if i not in dropped]
