"""The label filter: MusicBrainz artist genre tags keep a radio in the seed's genres."""

import math
import random
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import psycopg
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from psycopg_pool import ConnectionPool

from kwamz_api.generators.item2vec import Item2VecGenerator, Item2VecSettings
from kwamz_api.generators.labels import ArtistTags, LabelFilter, similarity, tag_vector
from kwamz_api.generators.methods import (
    METHODS,
    NoFill,
    baseline_labels,
    is_personal_owner,
    stand_in,
    stand_in_labels,
    stand_in_personal,
    stand_in_personal_labels,
)
from kwamz_core.embeddings import EMBEDDING_DIM, to_pgvector
from kwamz_core.personal import PersonalPlaylists
from kwamz_core.radio import GeneratorDeps
from kwamz_core.songs import Song, get_songs
from kwamz_core.testing.song_index import write_index

GENRES = frozenset({"house", "deep house", "techno", "hip hop", "southern hip hop", "trap"})


type TagRow = tuple[str, str, bool, str, int, bool]  # mbid, name, unique, tag, votes, genre


def write_tags(path: Path, rows: list[TagRow]) -> Path:
    schema = pa.schema(
        [
            ("artist_mbid", pa.string()),
            ("artist", pa.string()),
            ("name_unique", pa.bool_()),
            ("tag", pa.string()),
            ("votes", pa.int32()),
            ("genre", pa.bool_()),
        ]
    )
    columns = list(zip(*rows, strict=True)) if rows else [[] for _ in schema.names]
    pq.write_table(pa.table(dict(zip(schema.names, columns, strict=True)), schema=schema), path)
    return path


@pytest.fixture(autouse=True)
def no_local_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Settings come from each test, not from the developer's .env or environment."""
    monkeypatch.chdir(tmp_path)
    for name in ("LABELS", "LABELS_PATH", "INDEX_DIR", "PERSONAL_DIR", "PERSONAL_OWNER"):
        monkeypatch.delenv(f"ITEM2VEC_{name}", raising=False)


# --- tags and similarity ---------------------------------------------------------------


def test_a_subgenre_also_counts_half_as_its_parent() -> None:
    assert tag_vector({"deep house": 2}, GENRES) == {"deep house": 2, "house": 1}


def test_generic_tags_are_ignored_but_their_subgenres_count() -> None:
    assert tag_vector({"hip hop": 3, "southern hip hop": 2, "trap": 1}, GENRES) == {
        "southern hip hop": 2,
        "trap": 1,
    }
    assert tag_vector({"hip hop": 3}, GENRES) == {}


def test_similarity_is_the_cosine_of_the_tag_votes() -> None:
    assert similarity({"house": 1}, {"house": 3}) == pytest.approx(1.0)
    assert similarity({"house": 1}, {"techno": 1}) == 0.0
    assert similarity({"house": 1, "techno": 1}, {"house": 1}) == pytest.approx(0.5**0.5)


def test_load_keeps_genre_tags_with_enough_votes(tmp_path: Path) -> None:
    path = write_tags(
        tmp_path / "artist_tags.parquet",
        [
            ("a1", "Prospa", True, "house", 2, True),
            ("a1", "Prospa", True, "british", 5, False),  # not a genre
            ("a1", "Prospa", True, "techno", 1, True),
            # another MusicBrainz artist (maybe untagged) has this name too
            ("a2", "Twin", False, "trap", 1, True),
            ("a4", "Generic", True, "hip hop", 4, True),  # only a generic tag: untagged
        ],
    )
    tags = ArtistTags.load(path, min_votes=2)
    assert tags.vectors == {"a1": {"house": 2}}

    tags = ArtistTags.load(path)
    assert tags.get("a1") == {"house": 2, "techno": 1}
    assert tags.get("a4") is None
    assert tags.mbid_named("prospa") == "a1"
    assert tags.mbid_named("Twin") is None


# --- the generator -----------------------------------------------------------------------

type Vector = list[float]


def direction(rng: random.Random) -> Vector:
    v = [rng.gauss(0, 1) for _ in range(EMBEDDING_DIM)]
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v]


def near(centre: Vector, rng: random.Random) -> Vector:
    return [x + rng.gauss(0, 0.05 / math.sqrt(EMBEDDING_DIM)) for x in centre]


@dataclass
class Data:
    """Songs in the test database; every name ends in this test's tag."""

    db: psycopg.Connection
    rng: random.Random
    tag: str

    def song(
        self,
        title: str,
        artist: str,
        embedding: Vector | None = None,
        artist_mbid: uuid.UUID | None = None,
    ) -> Song:
        row = self.db.execute(
            "insert into songs (title, artist, apple_id, artist_mbid, embedding)"
            " values (%s, %s, %s, %s, %s::vector) returning id",
            (
                f"{title} {self.tag}",
                f"{artist} {self.tag}",
                f"a{uuid.uuid4().hex[:12]}",
                artist_mbid,
                to_pgvector(embedding) if embedding is not None else None,
            ),
        ).fetchone()
        assert row is not None
        return get_songs(self.db, [row[0]])[row[0]]

    def cluster(self, name: str, centre: Vector, count: int) -> None:
        for i in range(count):
            self.song(f"{name} {i}", f"{name}{i}", near(centre, self.rng))


@pytest.fixture
def pool(db_url: str) -> Iterator[ConnectionPool]:
    with ConnectionPool[psycopg.Connection](db_url, min_size=1, max_size=4) as p:
        yield p


@pytest.fixture
def db(db_url: str) -> Iterator[psycopg.Connection]:
    with psycopg.connect(db_url, autocommit=True) as conn:
        yield conn


@pytest.fixture
def data(db: psycopg.Connection) -> Data:
    return Data(db, random.Random(), uuid.uuid4().hex[:6])


def settings(**values: object) -> Item2VecSettings:
    return Item2VecSettings(_env_file=None, **values)  # pyright: ignore[reportCallIssue]


def generator(pool: ConnectionPool, labels: LabelFilter, candidates: int) -> Item2VecGenerator:
    """Looks no further than the test's own songs (other tests' songs share the DB)."""
    deps = GeneratorDeps(pool=pool, catalog=None)
    config = settings(candidates=candidates, widen_to=candidates)
    return Item2VecGenerator(deps, config, fill=NoFill(), labels=labels)


def artists_of(data: Data, tracks: list[uuid.UUID]) -> set[str]:
    """The artists of the picks that are this test's own songs. Other tests' songs share
    the database, and the approximate (HNSW) search can return one of them."""
    songs = get_songs(data.db, tracks)
    return {songs[t].artist.split(" ")[0] for t in tracks if songs[t].artist.endswith(data.tag)}


def others(data: Data, count: int = 5) -> tuple[list[float], uuid.UUID]:
    """`count` songs by an Afrobeats artist ("Other"), around a fresh centre."""
    other = uuid.uuid4()
    centre = direction(data.rng)
    for i in range(count):
        data.song(f"Other {i}", "Other", near(centre, data.rng), artist_mbid=other)
    return centre, other


def test_drops_neighbours_whose_artist_does_not_fit_and_never_tops_up(
    data: Data, db: psycopg.Connection, pool: ConnectionPool, tmp_path: Path
) -> None:
    seed_artist, fits, other, untagged = (uuid.uuid4() for _ in range(4))
    centre = direction(data.rng)
    for name, mbid in (("Fits", fits), ("Other", other), ("Untagged", untagged)):
        for i in range(5):
            data.song(f"{name} {i}", name, near(centre, data.rng), artist_mbid=mbid)
    seed = data.song("Seed", "Seed", near(centre, data.rng), artist_mbid=seed_artist)
    tags = ArtistTags.load(
        write_tags(
            tmp_path / "t.parquet",
            [
                (str(seed_artist), "Seed", True, "reggaeton", 2, True),
                (str(fits), "Fits", True, "reggaeton", 1, True),
                (str(other), "Other", True, "afrobeats", 3, True),
            ],
        )
    )

    result = generator(pool, LabelFilter(tags, 0.15), 15).generate(uuid.uuid4(), seed)

    assert result.model_version.endswith("+hw2+labels")
    assert artists_of(data, result.tracks) == {"Fits", "Untagged"}
    assert len(result.tracks) == 10  # short: the dropped songs aren't replaced


def test_a_seed_artist_without_tags_filters_nothing(
    data: Data, db: psycopg.Connection, pool: ConnectionPool, tmp_path: Path
) -> None:
    centre, other = others(data)
    seed = data.song("Seed", "Seed", near(centre, data.rng), artist_mbid=uuid.uuid4())
    tags = ArtistTags.load(
        write_tags(tmp_path / "t.parquet", [(str(other), "Other", True, "afrobeats", 3, True)])
    )

    result = generator(pool, LabelFilter(tags, 0.15), 5).generate(uuid.uuid4(), seed)

    assert "+labels" not in result.model_version
    assert artists_of(data, result.tracks) == {"Other"}


def test_a_known_untagged_seed_artist_is_not_swapped_for_a_tagged_namesake(
    data: Data, db: psycopg.Connection, pool: ConnectionPool, tmp_path: Path
) -> None:
    centre, other = others(data)
    seed = data.song("Seed", "Seed", near(centre, data.rng), artist_mbid=uuid.uuid4())
    tags = ArtistTags.load(
        write_tags(
            tmp_path / "t.parquet",
            [
                ("namesake", f"Seed {data.tag}", True, "reggaeton", 1, True),
                (str(other), "Other", True, "afrobeats", 3, True),
            ],
        )
    )

    result = generator(pool, LabelFilter(tags, 0.15), 5).generate(uuid.uuid4(), seed)

    assert "+labels" not in result.model_version
    assert artists_of(data, result.tracks) == {"Other"}


def test_a_seed_without_an_artist_mbid_is_found_by_its_unique_name(
    data: Data, pool: ConnectionPool, tmp_path: Path
) -> None:
    centre, other = others(data)
    seed = data.song("Seed", "Seed", near(centre, data.rng))  # no artist MBID anywhere
    tags = ArtistTags.load(
        write_tags(
            tmp_path / "t.parquet",
            [
                ("seed-mbid", f"Seed {data.tag}", True, "reggaeton", 1, True),
                (str(other), "Other", True, "afrobeats", 3, True),
            ],
        )
    )

    result = generator(pool, LabelFilter(tags, 0.15), 5).generate(uuid.uuid4(), seed)

    assert result.model_version.endswith("+labels")
    assert result.tracks == []


def test_a_name_other_musicbrainz_artists_share_is_not_used(
    data: Data, pool: ConnectionPool, tmp_path: Path
) -> None:
    centre, other = others(data)
    seed = data.song("Seed", "Seed", near(centre, data.rng))
    tags = ArtistTags.load(
        write_tags(
            tmp_path / "t.parquet",
            [
                ("seed-mbid", f"Seed {data.tag}", False, "reggaeton", 1, True),
                (str(other), "Other", True, "afrobeats", 3, True),
            ],
        )
    )

    result = generator(pool, LabelFilter(tags, 0.15), 5).generate(uuid.uuid4(), seed)

    assert "+labels" not in result.model_version
    assert len(result.tracks) == 5


@pytest.mark.parametrize("path", [None, "missing.parquet"])
def test_without_the_tag_file_nothing_is_filtered(
    data: Data, pool: ConnectionPool, tmp_path: Path, path: str | None
) -> None:
    centre, _ = others(data)
    seed = data.song("Seed", "Seed", near(centre, data.rng))
    config = settings(
        labels=True,
        labels_path=tmp_path / path if path else None,
        candidates=5,
        widen_to=5,
    )
    gen = Item2VecGenerator(GeneratorDeps(pool=pool, catalog=None), config, fill=NoFill())

    result = gen.generate(uuid.uuid4(), seed)

    assert "+labels" not in result.model_version
    assert len(result.tracks) == 5


def test_normal_radios_have_the_filter_off_by_default(data: Data, pool: ConnectionPool) -> None:
    assert Item2VecSettings().labels is False
    seed = data.song("Seed", "Seed")
    gen = Item2VecGenerator(GeneratorDeps(pool=pool, catalog=None), settings(), fill=NoFill())
    assert "+labels" not in gen.generate(uuid.uuid4(), seed).model_version


def test_normal_radios_with_labels_on_are_not_topped_up(
    data: Data, pool: ConnectionPool, tmp_path: Path
) -> None:
    centre, other = others(data)
    seed_artist = uuid.uuid4()
    seed = data.song("Seed", "Seed", near(centre, data.rng), artist_mbid=seed_artist)
    path = write_tags(
        tmp_path / "t.parquet",
        [
            (str(seed_artist), "Seed", True, "reggaeton", 1, True),
            (str(other), "Other", True, "afrobeats", 3, True),
        ],
    )
    config = settings(labels=True, labels_path=path, candidates=5, widen_to=5)
    gen = Item2VecGenerator(GeneratorDeps(pool=pool, catalog=None), config)  # default fill

    result = gen.generate(uuid.uuid4(), seed)

    assert result.model_version.endswith("+labels")
    assert result.tracks == []


def test_baseline_labels_is_a_radio_method(
    pool: ConnectionPool,
    db: psycopg.Connection,
    data: Data,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    centre, other = others(data)
    seed_artist = uuid.uuid4()
    seed = data.song("Seed", "Seed", near(centre, data.rng), artist_mbid=seed_artist)
    path = write_tags(
        tmp_path / "t.parquet",
        [
            (str(seed_artist), "Seed", True, "reggaeton", 1, True),
            (str(other), "Other", True, "afrobeats", 3, True),
        ],
    )
    monkeypatch.setenv("ITEM2VEC_LABELS_PATH", str(path))
    assert {"baseline", "baseline_labels"} <= METHODS.keys()

    gen = METHODS["baseline_labels"].build(GeneratorDeps(pool=pool, catalog=None))
    result = gen.generate(uuid.uuid4(), seed)

    assert result.model_version.endswith("+labels")
    songs = get_songs(db, result.tracks).values()
    assert result.tracks and other not in {s.artist_mbid for s in songs}


# --- labelled check methods --------------------------------------------------------------

LABELLED = ("baseline_labels", "stand_in_labels", "stand_in_personal_labels")


def configure_index_and_playlists(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> uuid.UUID:
    """A tiny local index and the owner's playlists; returns the owner."""
    folder = write_index(tmp_path / "index", [{"key": "k", "title": "x", "artist": "y"}], [[0.0]])
    playlists = PersonalPlaylists.from_playlists([["1", "2"]]).save(tmp_path / "p").parent
    owner = uuid.uuid4()
    monkeypatch.setenv("ITEM2VEC_INDEX_DIR", str(folder))
    monkeypatch.setenv("ITEM2VEC_PERSONAL_DIR", str(playlists))
    monkeypatch.setenv("ITEM2VEC_PERSONAL_OWNER", str(owner))
    return owner


def available() -> dict[str, bool]:
    return {name: METHODS[name].available() for name in LABELLED}


def test_labelled_methods_are_left_out_without_the_tag_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    owner = configure_index_and_playlists(monkeypatch, tmp_path)
    assert METHODS["stand_in"].available() and METHODS["stand_in_personal"].available()

    assert available() == dict.fromkeys(LABELLED, False)  # no ITEM2VEC_LABELS_PATH
    monkeypatch.setenv("ITEM2VEC_LABELS_PATH", str(tmp_path / "missing.parquet"))
    assert available() == dict.fromkeys(LABELLED, False)

    path = write_tags(tmp_path / "t.parquet", [("a1", "A", True, "house", 1, True)])
    monkeypatch.setenv("ITEM2VEC_LABELS_PATH", str(path))
    monkeypatch.setenv("ITEM2VEC_LABELS", "false")  # off for real radios: checks don't care
    assert available() == dict.fromkeys(LABELLED, True)

    # the stand-ins still need what their unlabelled versions need
    monkeypatch.delenv("ITEM2VEC_PERSONAL_DIR")
    assert available() == {
        "baseline_labels": True,
        "stand_in_labels": True,
        "stand_in_personal_labels": False,
    }
    monkeypatch.delenv("ITEM2VEC_INDEX_DIR")
    assert available() == {
        "baseline_labels": True,
        "stand_in_labels": False,
        "stand_in_personal_labels": False,
    }
    # only the owner gets the personal one
    mine = METHODS["stand_in_personal_labels"]
    assert mine.for_user is is_personal_owner
    assert mine.for_user(owner) and not mine.for_user(uuid.uuid4())
    assert METHODS["stand_in_labels"].for_user(uuid.uuid4())


def test_labelled_stand_ins_use_the_stand_in_finders_and_the_labels_build() -> None:
    assert baseline_labels.METHOD.stand_in is None
    assert stand_in_labels.METHOD.stand_in == stand_in.FINDERS
    assert stand_in_personal_labels.METHOD.stand_in == stand_in_personal.FINDERS
    assert list(METHODS) == [
        "baseline",
        "stand_in",
        "stand_in_personal",
        "baseline_labels",
        "stand_in_labels",
        "stand_in_personal_labels",
        "baseline_floor10",
        "baseline_replays",
    ]


def test_labelled_stand_in_radios_skip_the_seed_and_filter_by_label(
    pool: ConnectionPool,
    db: psycopg.Connection,
    data: Data,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    tag, rng = data.tag, data.rng
    seed_artist, fits, other, odd = (str(uuid.uuid4()) for _ in range(4))
    a, c = direction(rng), direction(rng)
    items: list[dict[str, object]] = []
    vectors: list[Vector] = []

    def item(title: str, artist: str, mbid: str, vector: Vector) -> str:
        apple_id = f"{tag}-{len(items)}"
        items.append(
            {
                "key": str(uuid.uuid4()),
                "title": f"{title} {tag}",
                "artist": f"{artist} {tag}",
                "artist_mbid": mbid,
                "apple_id": apple_id,
            }
        )
        vectors.append(vector)
        return apple_id

    # Enough songs that fit around the stand-in (five artists, for the artist spacing),
    # so a radio from it never needs to reach the seed's own neighbours ("Odd").
    for i in range(25):
        item(f"Fits {i}", f"Fits{i % 5}", fits, near(a, rng))
    for i in range(5):
        item(f"Own {i}", "Own", seed_artist, near(a, rng))
        item(f"Other {i}", "Other", other, near(a, rng))
        # the seed's own neighbours, a fit by label: only a radio from the seed has them
        item(f"Odd {i}", "Odd", odd, near(c, rng))
    seed_apple = item("Seed", "Own", seed_artist, c)
    row = db.execute(
        "insert into songs (title, artist, apple_id, artist_mbid) values (%s, %s, %s, %s)"
        " returning id",
        (f"Seed {tag}", f"Own {tag}", seed_apple, seed_artist),
    ).fetchone()
    assert row is not None
    seed = get_songs(db, [row[0]])[row[0]]
    path = write_tags(
        tmp_path / "t.parquet",
        [
            (seed_artist, "Own", True, "reggaeton", 1, True),
            (fits, "Fits", True, "reggaeton", 2, True),
            (odd, "Odd", True, "reggaeton", 2, True),
            (other, "Other", True, "afrobeats", 3, True),
        ],
    )
    configure_index_and_playlists(monkeypatch, tmp_path)
    monkeypatch.setenv("ITEM2VEC_INDEX_DIR", str(write_index(tmp_path / "idx", items, vectors)))
    monkeypatch.setenv("ITEM2VEC_LABELS_PATH", str(path))

    for name in ("stand_in_labels", "stand_in_personal_labels"):
        gen = METHODS[name].build(GeneratorDeps(pool=pool, catalog=None))
        result = gen.generate(uuid.uuid4(), seed)

        assert result.seed_strategy == "fallback_artist", name
        assert result.model_version.endswith("+labels"), name
        artists = {s.artist.split(" ")[0] for s in get_songs(db, result.tracks).values()}
        assert result.tracks, name
        assert all(a.startswith(("Own", "Fits")) for a in artists), (name, artists)
