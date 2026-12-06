"""The same-release stand-in ("fallback_release"): a seed outside the model starts from
the songs on its own release that the model knows. Synthetic index (see
test_item2vec_local) and a fake Apple Music; never the network."""

import threading
import time
import uuid
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path

import psycopg
import pytest
from psycopg_pool import ConnectionPool

from kwamz_api.generators.apple_release import CHECK_WAIT_S, AppleReleases, ReleaseCache
from kwamz_api.generators.apple_search import (
    ApplePause,
    AppleSearch,
    SearchCache,
    SearchQuery,
    longer_wait,
)
from kwamz_api.generators.item2vec import (
    Item2VecGenerator,
    Item2VecSettings,
    close_searches,
    neighbours_from,
)
from kwamz_api.generators.methods import (
    stand_in,
    stand_in_labels,
    stand_in_personal,
    stand_in_personal_labels,
)
from kwamz_api.generators.neighbours import LocalNeighbours
from kwamz_api.generators.seeds import (
    STAND_IN_FINDERS,
    Fallbacks,
    SeedContext,
    SeedFinder,
    release,
)
from kwamz_api.generators.seeds.release import known_rows
from kwamz_core.apple import AppleMusicUnavailable
from kwamz_core.radio import GeneratorDeps
from kwamz_core.song_index import SongIndex
from kwamz_core.songs import AppleRelease, AppleSong
from kwamz_core.testing.song_index import write_index

from .test_item2vec_local import FakeApple, World, direction, stored


@pytest.fixture
def pool(db_url: str) -> Iterator[ConnectionPool]:
    with ConnectionPool[psycopg.Connection](db_url, min_size=1, max_size=4) as p:
        yield p


@pytest.fixture
def world(tmp_path: Path, db: psycopg.Connection) -> World:
    return World(tmp_path, db)


class FakeReleases:
    """Apple's releases from a dict of Apple song ID -> release. While `gate` is clear,
    every lookup blocks on it (a slow Apple); `fail` makes lookups fail."""

    storefront = "ca"

    def __init__(self, releases: dict[str, AppleRelease]) -> None:
        self.releases = releases
        self.asked: list[str] = []
        self.gate = threading.Event()
        self.gate.set()
        self.fail = False
        self.fail_status = 503

    def song_release(self, apple_id: str) -> AppleRelease | None:
        self.asked.append(apple_id)
        self.gate.wait(5)
        if self.fail or self.fail_status == 429:
            raise AppleMusicUnavailable("down", self.fail_status)
        return self.releases.get(apple_id)


class Release:
    """A seed outside the model ("Repercussions") whose EP has songs the model knows,
    found by Apple ID, ISRC and name. The seed artist's own model songs sound
    elsewhere, so the artist fallback is told apart from the release."""

    def __init__(self, world: World, known: int = 3, compilation: bool = False) -> None:
        a, b = direction(world.rng), direction(world.rng)
        world.cluster("Near", a, 30)
        world.cluster("Odeal", b, 30, artists=1)  # "Odeal Artist 0"
        ep = world.cluster("EP", a, 3, artists=1, noise=0.01)
        world.items[ep[1]] |= {"apple_id": None, "isrc": f"QZEP{world.tag}1".upper()}
        world.items[ep[2]] |= {"apple_id": None, "duration_ms": 200_000}
        self.world = world
        self.ep = ep
        self.seed_apple_id = f"rep-{world.tag}"
        self.seed = world.app_song("Repercussions", "Odeal Artist 0", apple_id=self.seed_apple_id)

        def on_apple(row: int, apple_id: str) -> AppleSong:
            item = world.items[row]
            return AppleSong(
                apple_id=apple_id,
                title=item["title"],
                artist=item["artist"].upper(),
                isrc=item.get("isrc"),
                duration_ms=201_000,
            )

        tracks = [
            AppleSong(apple_id=self.seed_apple_id, title=self.seed.title, artist=self.seed.artist),
            on_apple(ep[0], world.items[ep[0]]["apple_id"]),  # by Apple ID
            on_apple(ep[1], f"ep1-{world.tag}"),  # by ISRC
            on_apple(ep[2], f"ep2-{world.tag}"),  # by name
            AppleSong(apple_id=f"new-{world.tag}", title="Brand New", artist="Odeal"),
        ]
        self.tracks = tracks
        keep = [tracks[0], *tracks[1 : 1 + known], tracks[4]]
        self.release = AppleRelease(
            album_id=f"ep-{world.tag}",
            name="EP",
            artist="Odeal",
            compilation=compilation,
            tracks=keep,
        )
        self.apple = FakeReleases({self.seed_apple_id: self.release})


@pytest.fixture
def releases() -> Iterator[list[AppleReleases]]:
    made: list[AppleReleases] = []
    yield made
    for r in made:
        r.close()


def generator(
    r: Release,
    pool: ConnectionPool,
    made: list[AppleReleases],
    budget_s: float = 2.0,
    cache: ReleaseCache | None = None,
) -> Item2VecGenerator:
    world = r.world
    folder = write_index(world.tmp_path / "index", world.items, world.vectors)
    cache = cache or ReleaseCache(world.tmp_path / "apple-release.sqlite")
    made.append(AppleReleases(r.apple, cache, budget_s))
    neighbours = LocalNeighbours(SongIndex.load(folder), releases=made[-1])
    return Item2VecGenerator(GeneratorDeps(pool=pool, catalog=None), neighbours=neighbours)


def near_share(db: psycopg.Connection, tracks: list[uuid.UUID]) -> int:
    return sum(s.title.startswith(("Near ", "EP ")) for s in stored(db, tracks))


def test_anyones_seed_stands_in_with_the_songs_on_its_release(
    world: World, pool: ConnectionPool, db: psycopg.Connection, releases: list[AppleReleases]
) -> None:
    r = Release(world)

    result = generator(r, pool, releases).generate(uuid.uuid4(), r.seed)

    assert result.seed_strategy == "fallback_release"
    assert near_share(db, result.tracks) == 20


def test_two_known_songs_are_enough(
    world: World, pool: ConnectionPool, db: psycopg.Connection, releases: list[AppleReleases]
) -> None:
    r = Release(world, known=2)
    result = generator(r, pool, releases).generate(uuid.uuid4(), r.seed)
    assert result.seed_strategy == "fallback_release"


def test_one_known_song_falls_through_to_the_artist(
    world: World, pool: ConnectionPool, releases: list[AppleReleases]
) -> None:
    r = Release(world, known=1)
    result = generator(r, pool, releases).generate(uuid.uuid4(), r.seed)
    assert result.seed_strategy == "fallback_artist"


def test_the_seeds_own_copies_on_the_release_dont_count(
    world: World, pool: ConnectionPool, releases: list[AppleReleases]
) -> None:
    r = Release(world, known=1)
    # A copy of the seed the model knows under another length (by-name missed it), and
    # one on Apple with the seed's title: neither stands in for the seed.
    copy = world.item("Repercussions", "Odeal Artist 0", direction(world.rng), duration_ms=400_000)
    seed = r.seed.model_copy(update={"duration_ms": 180_000})
    tracks = [
        *r.release.tracks,
        AppleSong(  # found by Apple ID, under another title
            apple_id=world.items[copy]["apple_id"],
            title=f"Repercussions (Edit) {world.tag}",
            artist=world.items[copy]["artist"],
        ),
        AppleSong(apple_id="other", title=r.seed.title.upper(), artist=r.seed.artist),
    ]
    r.apple.releases[r.seed_apple_id] = r.release.model_copy(update={"tracks": tracks})

    result = generator(r, pool, releases).generate(uuid.uuid4(), seed)

    assert result.seed_strategy == "fallback_artist"


def test_a_compilation_is_not_the_seeds_release(
    world: World, pool: ConnectionPool, releases: list[AppleReleases]
) -> None:
    r = Release(world, compilation=True)
    result = generator(r, pool, releases).generate(uuid.uuid4(), r.seed)
    assert result.seed_strategy == "fallback_artist"


def test_a_seed_without_an_apple_id_asks_nothing(
    world: World, pool: ConnectionPool, releases: list[AppleReleases]
) -> None:
    r = Release(world)
    seed = world.app_song("Repercussions", "Odeal Artist 0")

    result = generator(r, pool, releases).generate(uuid.uuid4(), seed)

    assert result.seed_strategy == "fallback_artist"
    assert r.apple.asked == []


def test_errors_fall_through_and_are_asked_again(
    world: World, pool: ConnectionPool, releases: list[AppleReleases]
) -> None:
    r = Release(world)
    r.apple.fail = True
    gen = generator(r, pool, releases)

    assert gen.generate(uuid.uuid4(), r.seed).seed_strategy == "fallback_artist"
    r.apple.fail = False
    assert gen.generate(uuid.uuid4(), r.seed).seed_strategy == "fallback_release"
    assert len(r.apple.asked) == 2


def test_a_slow_answer_waits_the_budget_and_serves_the_next_radio(
    world: World, pool: ConnectionPool, releases: list[AppleReleases]
) -> None:
    r = Release(world)
    r.apple.gate.clear()
    gen = generator(r, pool, releases, budget_s=0.3)

    start = time.monotonic()
    first = gen.generate(uuid.uuid4(), r.seed)
    elapsed = time.monotonic() - start
    r.apple.gate.set()
    deadline = time.monotonic() + 5
    while releases[-1]._cache.get(r.seed_apple_id) is None and time.monotonic() < deadline:
        time.sleep(0.02)

    assert first.seed_strategy == "fallback_artist"
    assert 0.3 <= elapsed < 2.0
    assert gen.generate(uuid.uuid4(), r.seed).seed_strategy == "fallback_release"
    assert r.apple.asked == [r.seed_apple_id]  # the second radio used the cache


def test_radio_checks_wait_longer(
    world: World, pool: ConnectionPool, releases: list[AppleReleases]
) -> None:
    r = Release(world)
    r.apple.gate.clear()
    gen = generator(r, pool, releases, budget_s=0.05)
    threading.Timer(0.3, r.apple.gate.set).start()

    with longer_wait(5):
        result = gen.generate(uuid.uuid4(), r.seed)

    assert result.seed_strategy == "fallback_release"


def test_no_release_is_remembered_for_a_while(tmp_path: Path) -> None:
    now = [1000.0]
    cache = ReleaseCache(tmp_path / "c.sqlite", timedelta(days=30), clock=lambda: now[0])
    release = AppleRelease(album_id="1", name="EP", artist="A", tracks=[])
    cache.put("found", release)
    cache.put("none", None)

    hit, miss = cache.get("found"), cache.get("none")
    assert hit is not None and hit.release == release
    assert miss is not None and miss.release is None
    assert cache.get("never asked") is None
    now[0] += timedelta(days=31).total_seconds()
    assert cache.get("none") is None
    assert cache.get("found") is not None


@pytest.mark.usefixtures("no_local_config")
def test_releases_are_on_when_apple_music_is_set_up(world: World, pool: ConnectionPool) -> None:
    world.cluster("Near", direction(world.rng), 3)
    folder = write_index(world.tmp_path / "index", world.items, world.vectors)

    on = neighbours_from(Item2VecSettings(index_dir=folder), FakeReleases({}))
    assert isinstance(on, LocalNeighbours) and on.releases is not None
    off = neighbours_from(
        Item2VecSettings(index_dir=folder, apple_release_budget_s=0), FakeReleases({})
    )
    assert isinstance(off, LocalNeighbours) and off.releases is None
    assert (world.tmp_path / "apple-release-ca.sqlite").exists()
    close_searches()


def test_a_known_seed_never_asks_for_its_release(
    world: World, pool: ConnectionPool, releases: list[AppleReleases]
) -> None:
    r = Release(world)
    gen = generator(r, pool, releases)
    by_id = world.app_song("EP 0", "EP Artist 0", apple_id=world.items[r.ep[0]]["apple_id"])
    by_name = world.app_song("EP 2", "EP Artist 0", apple_id=f"other-{world.tag}")

    assert gen.generate(uuid.uuid4(), by_id).seed_strategy == "direct"
    assert gen.generate(uuid.uuid4(), by_name).seed_strategy == "direct"
    assert r.apple.asked == []


def test_release_songs_are_found_by_apple_id_isrc_and_name(
    world: World, db: psycopg.Connection
) -> None:
    r = Release(world)
    folder = write_index(world.tmp_path / "index", world.items, world.vectors)
    ctx = SeedContext(db, r.seed, SongIndex.load(folder), Fallbacks(10, 50))

    def found(*tracks: AppleSong) -> list[int]:
        release = r.release.model_copy(update={"tracks": list(tracks)})
        return known_rows(ctx, release).tolist()

    seed, by_id, by_isrc, by_name, unknown = r.tracks
    assert found(by_id) == [r.ep[0]]
    assert found(by_isrc) == [r.ep[1]]
    assert found(by_name) == [r.ep[2]]
    assert found(seed, unknown) == []
    assert found(*r.tracks) == r.ep


def test_isrc_and_name_matches_alone_make_a_stand_in(
    world: World, pool: ConnectionPool, releases: list[AppleReleases]
) -> None:
    r = Release(world)
    seed, _, by_isrc, by_name, _ = r.tracks
    r.apple.releases[r.seed_apple_id] = r.release.model_copy(
        update={"tracks": [seed, by_isrc, by_name]}
    )
    result = generator(r, pool, releases).generate(uuid.uuid4(), r.seed)
    assert result.seed_strategy == "fallback_release"


def test_radio_checks_wait_longer_but_not_the_whole_longer_wait() -> None:
    lookups = AppleReleases(FakeReleases({}), ReleaseCache(":memory:"), 2.0)
    assert lookups.wait_s() == 2.0
    with longer_wait(15):
        assert lookups.wait_s() == CHECK_WAIT_S
    with longer_wait(3):
        assert lookups.wait_s() == 3
    lookups.close()


def test_a_429_from_either_lookup_pauses_both(tmp_path: Path) -> None:
    def pair() -> tuple[FakeReleases, FakeApple, AppleReleases, AppleSearch]:
        pause = ApplePause(pause_s=60)
        apple_r, apple_s = FakeReleases({}), FakeApple({})
        return (
            apple_r,
            apple_s,
            AppleReleases(apple_r, ReleaseCache(":memory:"), 1.0, pause=pause),
            AppleSearch(apple_s, SearchCache(":memory:"), pause=pause),
        )

    query = SearchQuery("Odeal", "Repercussions")

    # A 429 on a release lookup: Apple search asks nothing.
    apple_r, apple_s, lookups, search = pair()
    apple_r.fail_status = 429
    assert lookups.release("a") is None
    assert search.find([query], 1.0) == [None]
    assert lookups.release("b") is None
    assert (apple_r.asked, apple_s.asked) == (["a"], [])
    lookups.close()
    search.close()

    # A 429 on a search: release lookups ask nothing.
    apple_r, apple_s, lookups, search = pair()
    apple_s.search_songs = _raise_429  # type: ignore[method-assign]
    assert search.find([query], 1.0) == [None]
    assert lookups.release("a") is None
    assert apple_r.asked == []
    lookups.close()
    search.close()


def _raise_429(term: str, limit: int = 25, offset: int = 0) -> list[AppleSong]:
    raise AppleMusicUnavailable("slow down", 429)


def test_after_shutdown_a_radio_goes_without_the_lookups() -> None:
    apple_r, apple_s = FakeReleases({}), FakeApple({})
    lookups = AppleReleases(apple_r, ReleaseCache(":memory:"), 1.0)
    search = AppleSearch(apple_s, SearchCache(":memory:"))
    lookups.close()
    search.close()

    assert lookups.release("a") is None
    assert search.find([SearchQuery("Odeal", "Repercussions")], 1.0) == [None]
    assert (apple_r.asked, apple_s.asked) == ([], [])


class Versions:
    """The instrumental "nike air dunks (Inst.)" is outside the model; its EP has the
    vocal (in the model, sounding elsewhere) and other songs. Apple's titles carry no
    test tag: the EP's songs are found by Apple ID."""

    def __init__(self, world: World, others: int) -> None:
        a, b = direction(world.rng), direction(world.rng)
        world.cluster("Near", a, 30)
        world.cluster("Far", b, 30)
        self.world = world
        self.vocal = world.item("nike air dunks", "oakland", b)
        self.other = [world.item(f"song {i}", "oakland", a) for i in range(others)]
        self.seed_apple_id = f"inst-{world.tag}"
        self.seed = world.app_song("nike air dunks (Inst.)", "oakland", apple_id=self.seed_apple_id)

    def track(self, row: int, title: str | None = None) -> AppleSong:
        item = self.world.items[row]
        return AppleSong(
            apple_id=item["apple_id"], title=title or item["title"], artist=item["artist"]
        )

    def releases(self, *versions: str) -> FakeReleases:
        tag = self.world.tag
        tracks = [
            AppleSong(apple_id=self.seed_apple_id, title="nike air dunks - inst",
                      artist=self.seed.artist),
            self.track(self.vocal, "nike air dunks"),
            *(AppleSong(apple_id=f"v{i}-{tag}", title=v, artist=self.seed.artist)
              for i, v in enumerate(versions)),
            *(self.track(r) for r in self.other),
        ]  # fmt: skip
        release = AppleRelease(album_id=f"dubs-{tag}", name="dubs", artist="oakland", tracks=tracks)
        return FakeReleases({self.seed_apple_id: release})


def test_no_version_of_the_seed_stands_in_for_it(
    world: World, pool: ConnectionPool, db: psycopg.Connection, releases: list[AppleReleases]
) -> None:
    v = Versions(world, others=2)
    folder = write_index(world.tmp_path / "index", world.items, world.vectors)
    ctx = SeedContext(db, v.seed, SongIndex.load(folder), Fallbacks(10, 50))
    apple = v.releases()

    assert known_rows(ctx, apple.releases[v.seed_apple_id]).tolist() == v.other

    made = AppleReleases(apple, ReleaseCache(":memory:"), 2.0)
    releases.append(made)
    neighbours = LocalNeighbours(SongIndex.load(folder), releases=made)
    gen = Item2VecGenerator(GeneratorDeps(pool=pool, catalog=None), neighbours=neighbours)
    result = gen.generate(uuid.uuid4(), v.seed)

    assert result.seed_strategy == "fallback_release"
    assert all(s.title.startswith(("Near ", "song ")) for s in stored(db, result.tracks))


def test_a_release_of_only_versions_falls_through(
    world: World, pool: ConnectionPool, db: psycopg.Connection, releases: list[AppleReleases]
) -> None:
    v = Versions(world, others=0)
    remix = world.item("nike air dunks (Remix)", "oakland", direction(world.rng))
    sped = world.item("nike air dunks - sped up", "oakland", direction(world.rng))
    folder = write_index(world.tmp_path / "index", world.items, world.vectors)
    apple = v.releases("nike air dunks [Edit]")
    release = apple.releases[v.seed_apple_id]
    release.tracks += [
        v.track(remix, "nike air dunks (Remix)"),
        v.track(sped, "nike air dunks - Sped Up"),
    ]
    made = AppleReleases(apple, ReleaseCache(":memory:"), 2.0)
    releases.append(made)
    neighbours = LocalNeighbours(SongIndex.load(folder), releases=made)
    gen = Item2VecGenerator(GeneratorDeps(pool=pool, catalog=None), neighbours=neighbours)

    result = gen.generate(uuid.uuid4(), v.seed)

    assert result.seed_strategy == "fallback_artist"
    assert apple.asked == [v.seed_apple_id]


def test_forced_stand_ins_try_the_release_but_never_the_seed_or_its_versions(
    world: World, pool: ConnectionPool, db: psycopg.Connection, releases: list[AppleReleases]
) -> None:
    assert release.same_release in STAND_IN_FINDERS
    for method in (stand_in, stand_in_labels, stand_in_personal, stand_in_personal_labels):
        assert release.same_release in (method.METHOD.stand_in or ()), method.__name__
    a, b = direction(world.rng), direction(world.rng)
    world.cluster("Near", a, 30)
    world.cluster("Far", b, 30)
    name = f"Seed {world.tag}"
    # The model knows the seed under another title (linked by MBID), and has a remix.
    seed_row = world.item("Other Title", "Seed Artist", b, isrc=f"QZSEED{world.tag}".upper())
    remix = world.item(
        "", "Seed Artist", b, title=f"{name} (Remix)", isrc=f"QZRMX{world.tag}".upper()
    )
    others = [world.item(f"song {i}", "Seed Artist", a) for i in range(2)]
    seed = world.app_song(
        "Seed", "Seed Artist", apple_id=f"seed-{world.tag}", mbid=world.items[seed_row]["mbid"]
    )
    folder = write_index(world.tmp_path / "index", world.items, world.vectors)
    index = SongIndex.load(folder)

    def track(row: int, apple_id: str | None = None, title: str | None = None) -> AppleSong:
        item = world.items[row]
        return AppleSong(
            apple_id=apple_id or item["apple_id"],
            title=title or item["title"],
            artist=item["artist"],
            isrc=item.get("isrc"),
        )

    tracks = [
        AppleSong(apple_id=seed.apple_id or "", title=name, artist=seed.artist),
        # Found by ISRC under titles that don't give them away:
        track(seed_row, "elsewhere", "Another Title"),  # the seed itself
        track(remix, "bonus", "Bonus"),  # a version of the seed
        *(track(r) for r in others),
    ]
    album = AppleRelease(album_id="1", name="EP", artist="Seed Artist", tracks=tracks)
    apple = FakeReleases({seed.apple_id or "": album})
    made = AppleReleases(apple, ReleaseCache(":memory:"), 2.0)
    releases.append(made)

    def radio(finders: tuple[SeedFinder, ...]) -> str:
        neighbours = LocalNeighbours(index, finders=finders, releases=made)
        gen = Item2VecGenerator(GeneratorDeps(pool=pool, catalog=None), neighbours=neighbours)
        result = gen.generate(uuid.uuid4(), seed)
        assert all(s.title.startswith(("Near ", "song ")) for s in stored(db, result.tracks))
        return result.seed_strategy

    ctx = SeedContext(db, seed, index, Fallbacks(10, 50))
    assert ctx.own_row() == seed_row
    assert known_rows(ctx, album).tolist() == others
    assert radio(STAND_IN_FINDERS) == "fallback_release"

    # With one other song left (too few), the forced stand-in moves on to the artist.
    album.tracks.pop()
    made.close()
    made = AppleReleases(apple, ReleaseCache(":memory:"), 2.0)
    releases.append(made)
    assert radio(STAND_IN_FINDERS) == "fallback_artist"
