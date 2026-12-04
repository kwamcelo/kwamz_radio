"""Apple search at radio time: C1's match rule, the time budget, the cache (matches
kept, misses for 30 days, errors never) and backing off. A fake catalog stands in for
Apple."""

import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from kwamz_api.generators.apple_search import (
    AppleSearch,
    SearchCache,
    SearchQuery,
    SongSearch,
    cache_path,
    first_artist,
    longer_wait,
    wait_for,
)
from kwamz_core.apple import AppleMusicUnavailable
from kwamz_core.songs import AppleSong


def apple(apple_id: str, title: str, artist: str, duration_ms: int | None) -> AppleSong:
    return AppleSong(apple_id=apple_id, title=title, artist=artist, duration_ms=duration_ms)


class FakeApple:
    """Answers searches from a dict of term -> songs. `fail` maps a term to the error it
    raises; while `gate` is clear, every search blocks on it."""

    storefront = "ca"

    def __init__(self, results: dict[str, list[AppleSong]]) -> None:
        self.results = results
        self.fail: dict[str, Exception] = {}
        self.gate = threading.Event()
        self.gate.set()
        self.asked: list[str] = []
        self._lock = threading.Lock()

    def search_songs(self, term: str, limit: int = 25, offset: int = 0) -> list[AppleSong]:
        with self._lock:
            self.asked.append(term)
        self.gate.wait(5)
        if term in self.fail:
            raise self.fail[term]
        return self.results.get(term, [])


DUNKS = SearchQuery("oakland", "nike air dunks", 151_000)
OTHER = SearchQuery("Someone", "Unknown Song", 200_000)
BUDGET = 1.0


class Clock:
    def __init__(self) -> None:
        self.now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def fake() -> FakeApple:
    return FakeApple(
        {
            # the right song, plus a remix of another length and a different artist
            "oakland nike air dunks": [
                apple("remix", "Nike Air Dunks (Remix)", "oakland", 180_000),
                apple("other", "nike air dunks", "Someone Else", 151_000),
                apple("dunks", "Nike Air Dunks", "Oakland", 152_500),
            ],
        }
    )


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def cache(tmp_path: Path, clock: Clock) -> Iterator[SearchCache]:
    c = SearchCache(tmp_path / "apple-search-ca.sqlite", clock=clock)
    yield c
    c.close()


@pytest.fixture
def search(fake: FakeApple, cache: SearchCache, clock: Clock) -> Iterator[AppleSearch]:
    s = AppleSearch(fake, cache, clock=clock)
    yield s
    fake.gate.set()
    s.close()


def ids(found: list[AppleSong | None]) -> list[str | None]:
    return [s.apple_id if s else None for s in found]


def test_a_neighbour_is_matched_by_title_artist_and_length(
    search: AppleSearch, fake: FakeApple
) -> None:
    assert ids(search.find([DUNKS, OTHER], BUDGET)) == ["dunks", None]
    assert isinstance(fake, SongSearch)


def test_a_song_of_another_length_is_not_a_match(search: AppleSearch) -> None:
    assert search.find([SearchQuery("oakland", "nike air dunks", 170_000)], BUDGET) == [None]


def test_without_a_length_differently_long_matches_are_ambiguous(
    search: AppleSearch, fake: FakeApple
) -> None:
    fake.results["X Song"] = [apple("a", "Song", "X", 150_000), apple("b", "Song", "X", 400_000)]
    assert search.find([SearchQuery("X", "Song", None)], BUDGET) == [None]


def test_a_multi_artist_credit_falls_back_to_its_first_artist(
    search: AppleSearch, fake: FakeApple
) -> None:
    credit = SearchQuery("oakland; Bossman Birdie; Jme; Big H", "nike air dunks", 151_000)
    fake.results["oakland nike air dunks"].append(
        apple("collab", "nike air dunks", "oakland, Bossman Birdie, JME & Big H", 151_000)
    )

    assert ids(search.find([credit], BUDGET)) == ["collab"]
    assert fake.asked == [
        "oakland; Bossman Birdie; Jme; Big H nike air dunks",
        "oakland nike air dunks",
    ]
    assert first_artist("Dave feat. Burna Boy") == "Dave"
    assert first_artist("A x B") == "A"


def test_answers_are_cached_so_apple_is_asked_once(search: AppleSearch, fake: FakeApple) -> None:
    search.find([DUNKS, OTHER], BUDGET)
    assert ids(search.find([DUNKS, OTHER], BUDGET)) == ["dunks", None]
    assert fake.asked == ["oakland nike air dunks", "Someone Unknown Song"]


def test_misses_are_asked_again_after_30_days_matches_never(
    search: AppleSearch, fake: FakeApple, clock: Clock
) -> None:
    search.find([DUNKS, OTHER], BUDGET)
    clock.now += 29 * 86400
    search.find([DUNKS, OTHER], BUDGET)
    assert len(fake.asked) == 2

    clock.now += 2 * 86400
    search.find([DUNKS, OTHER], BUDGET)
    assert fake.asked[2:] == ["Someone Unknown Song"]


def test_errors_are_not_cached(search: AppleSearch, fake: FakeApple) -> None:
    fake.fail["oakland nike air dunks"] = RuntimeError("Apple is down")
    assert search.find([DUNKS], BUDGET) == [None]

    del fake.fail["oakland nike air dunks"]
    assert ids(search.find([DUNKS], BUDGET)) == ["dunks"]
    assert fake.asked == ["oakland nike air dunks"] * 2


def test_a_429_is_not_cached_and_pauses_searches(
    search: AppleSearch, fake: FakeApple, clock: Clock
) -> None:
    fake.fail["oakland nike air dunks"] = AppleMusicUnavailable("slow down", 429)
    assert search.find([DUNKS], BUDGET) == [None]

    del fake.fail["oakland nike air dunks"]
    assert search.find([DUNKS, OTHER], BUDGET) == [None, None]  # paused: nothing asked
    assert fake.asked == ["oakland nike air dunks"]

    clock.now += 31
    assert ids(search.find([DUNKS], BUDGET)) == ["dunks"]


def test_a_radio_waits_at_most_its_budget_and_late_answers_are_cached(
    search: AppleSearch, fake: FakeApple, cache: SearchCache
) -> None:
    fake.gate.clear()  # Apple is slow
    start = time.monotonic()
    assert search.find([DUNKS], 0.5) == [None]
    assert 0.4 <= time.monotonic() - start < 1.5

    fake.gate.set()  # the answer arrives after the radio has moved on
    for _ in range(100):
        if cache.get(DUNKS.key) is not None:
            break
        time.sleep(0.02)
    assert ids(search.find([DUNKS], BUDGET)) == ["dunks"]
    assert fake.asked == ["oakland nike air dunks"]  # answered from the cache


def test_a_lookup_in_flight_is_not_asked_twice(search: AppleSearch, fake: FakeApple) -> None:
    fake.gate.clear()
    search.find([DUNKS], 0.1)
    search.find([DUNKS], 0.1)
    assert fake.asked == ["oakland nike air dunks"]


def test_lookups_beyond_the_queue_limit_are_skipped_not_queued(
    fake: FakeApple, cache: SearchCache
) -> None:
    s = AppleSearch(fake, cache, workers=1, max_pending=1)
    fake.gate.clear()
    try:
        assert s.find([DUNKS, OTHER], 0.1) == [None, None]
    finally:
        fake.gate.set()
        s.close()
    assert fake.asked == ["oakland nike air dunks"]


def test_close_drops_queued_lookups(fake: FakeApple, cache: SearchCache) -> None:
    s = AppleSearch(fake, cache, workers=1)
    fake.gate.clear()
    s.find([DUNKS, OTHER], 0.1)  # DUNKS running, OTHER queued
    s.close()
    fake.gate.set()
    time.sleep(0.1)
    assert fake.asked == ["oakland nike air dunks"]


def test_a_broken_cache_never_fails_a_radio(fake: FakeApple, tmp_path: Path, clock: Clock) -> None:
    cache = SearchCache(tmp_path / "broken.sqlite")
    cache.close()  # every read and write now raises inside the cache
    s = AppleSearch(fake, cache)
    try:
        assert ids(s.find([DUNKS], BUDGET)) == ["dunks"]
    finally:
        s.close()


def test_radio_checks_wait_longer() -> None:
    assert wait_for(3.0) == 3.0
    with longer_wait(15.0):
        assert wait_for(3.0) == 15.0
    assert wait_for(3.0) == 3.0


def test_the_cache_sits_next_to_the_isrc_cache(tmp_path: Path) -> None:
    index = tmp_path / "item2vec-index" / "item2vec-2026-12-02"
    assert cache_path(index, "ca") == tmp_path / "item2vec-index" / "apple-search-ca.sqlite"
