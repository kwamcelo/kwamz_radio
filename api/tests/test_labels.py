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

from kwamz_api.generators.item2vec import Item2VecGenerator, Item2VecSettings, radio_version
from kwamz_api.generators.labels import (
    ArtistTags,
    LabelFilter,
    Labels,
    similarity,
    style_vector,
    tag_vector,
)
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
from kwamz_core.discogs import BROAD_STYLES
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
    names = ("LABELS", "LABELS_PATH", "LABELS_DISCOGS_PATH", "INDEX_DIR", "PERSONAL_DIR")
    for name in (*names, "PERSONAL_OWNER"):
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


# --- Discogs styles, for artists MusicBrainz hasn't tagged -------------------------------

# mbid, name, name_unique, style, records, artist_records, artist_records_specific
type StyleRow = tuple[str, str, bool, str, int, int, int]


def write_styles(path: Path, rows: list[StyleRow]) -> Path:
    schema = pa.schema(
        [
            ("artist_mbid", pa.string()),
            ("artist", pa.string()),
            ("name_unique", pa.bool_()),
            ("style", pa.string()),
            ("records", pa.int32()),
            ("artist_records", pa.int32()),
            ("artist_records_specific", pa.int32()),
        ]
    )
    columns = list(zip(*rows, strict=True)) if rows else [[] for _ in schema.names]
    pq.write_table(pa.table(dict(zip(schema.names, columns, strict=True)), schema=schema), path)
    return path


def style(mbid: str, name: str, s: str, n: int, total: int, specific: int) -> StyleRow:
    return (mbid, name, True, s, n, total, specific)


MB_TAGS: list[TagRow] = [
    ("mb", "Skepta", True, "grime", 3, True),
    ("generic", "Generic", True, "hip hop", 4, True),  # only a generic tag: no MB labels
    ("plain", "Plain", True, "british", 2, False),  # no genre tag
]
STYLES: list[StyleRow] = [
    style("mb", "Skepta", "Drill", 9, 9, 9),  # MusicBrainz has labels: Discogs is ignored
    style("generic", "Generic", "Drill", 5, 6, 6),
    style("generic", "Generic", "Trap", 2, 6, 6),
    style("plain", "Plain", "Contemporary R&B", 3, 3, 3),
    style("dc", "Discogs Only", "Grime", 4, 4, 4),  # not in the MusicBrainz tag file
    style("one", "One", "Grime", 1, 1, 1),  # a single record: too little evidence
    style("broad", "Broad", "Synth-pop", 3, 3, 0),  # only broad styles: no labels
    style("broad", "Broad", "Soundtrack", 1, 3, 0),
    # two Synth-pop records and one Grime one: one record that isn't broad, too few
    style("mostly", "Mostly", "Synth-pop", 2, 3, 1),
    style("mostly", "Mostly", "Grime", 1, 3, 1),
    ("twin", "Twin", False, "Grime", 3, 3, 3),  # another MusicBrainz artist is "Twin"
]


def load_both(tmp_path: Path, min_records: int = 2) -> ArtistTags:
    return ArtistTags.load(
        write_tags(tmp_path / "t.parquet", MB_TAGS),
        discogs_path=write_styles(tmp_path / "s.parquet", STYLES),
        discogs_min_records=min_records,
    )


def test_artists_without_musicbrainz_labels_fall_back_to_discogs(tmp_path: Path) -> None:
    tags = load_both(tmp_path)

    assert tags.labels("mb") == Labels("musicbrainz", {"grime": 3})
    assert tags.labels("generic") == Labels("discogs", {"Drill": 5, "Trap": 2})
    assert tags.labels("plain") == Labels("discogs", {"Contemporary R&B": 3})
    assert tags.labels("dc") == Labels("discogs", {"Grime": 4})
    assert tags.labels("unknown") is None and tags.labels(None) is None
    assert tags.get("generic") is None  # `get` stays MusicBrainz only
    assert tags.mbid_named("generic") == "generic"  # found by name: it has labels now


def test_artists_labelled_only_by_discogs_are_found_by_unique_name(tmp_path: Path) -> None:
    tags = load_both(tmp_path)
    assert tags.mbid_named("discogs only") == "dc"  # named only in the Discogs file
    assert tags.mbid_named("Twin") is None  # not a unique name
    assert tags.mbid_named("One") is None  # no labels: too few records
    without = ArtistTags.load(write_tags(tmp_path / "t2.parquet", MB_TAGS))
    assert without.mbid_named("discogs only") is None


def test_a_discogs_artist_needs_enough_records_with_a_specific_style(tmp_path: Path) -> None:
    assert load_both(tmp_path).labels("one") is None
    assert load_both(tmp_path, min_records=1).labels("one") == Labels("discogs", {"Grime": 1})
    assert load_both(tmp_path, min_records=6).labels("generic") is not None  # 6 records
    assert load_both(tmp_path, min_records=7).labels("generic") is None
    # 2 × Synth-pop + 1 × Grime: three records, but only one that isn't broad
    assert load_both(tmp_path).labels("mostly") is None
    assert load_both(tmp_path, min_records=1).labels("mostly") == Labels("discogs", {"Grime": 1})


def test_broad_styles_are_dropped(tmp_path: Path) -> None:
    assert {"Electro", "Synth-pop", "Pop Rap", "Soundtrack", "Vocal"} <= BROAD_STYLES
    assert style_vector({"Grime": 3, "Electro": 5, "Pop Rap": 2}) == {"Grime": 3}
    assert load_both(tmp_path, min_records=0).labels("broad") is None  # only broad styles


def test_labels_from_different_sources_are_never_compared(tmp_path: Path) -> None:
    tags = load_both(tmp_path)
    labels = LabelFilter(tags, 0.15)
    musicbrainz_seed, discogs_seed = tags.labels("mb"), tags.labels("dc")
    assert musicbrainz_seed is not None and discogs_seed is not None

    # a Discogs-labelled candidate for a MusicBrainz-labelled seed counts as untagged
    assert labels.keeps(musicbrainz_seed, "generic")  # Drill vs grime: would differ
    assert labels.keeps(discogs_seed, "mb")  # and the other way round
    # within one source, the usual rule
    assert not labels.keeps(discogs_seed, "generic")  # Drill, Trap vs Grime
    assert labels.keeps(discogs_seed, "dc")
    assert labels.keeps(discogs_seed, "unknown")


def test_without_discogs_labels_are_musicbrainz_only(tmp_path: Path) -> None:
    tags = ArtistTags.load(write_tags(tmp_path / "t.parquet", MB_TAGS))
    assert tags.discogs == {}
    assert tags.labels("mb") == Labels("musicbrainz", {"grime": 3})
    assert all(tags.labels(m) is None for m in ("generic", "plain", "dc"))
    assert tags.mbid_named("generic") is None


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
    assert artists_of(data, result.tracks) == set()  # "Other" dropped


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
    assert artists_of(data, result.tracks) == set()  # "Other" dropped
    assert len(result.tracks) <= 5  # and not topped up to 20 (only 5 candidates)


@pytest.mark.parametrize("discogs", ["set", "unset", "missing"])
def test_discogs_styles_label_a_seed_only_when_configured(
    data: Data, pool: ConnectionPool, tmp_path: Path, discogs: str
) -> None:
    centre, other = others(data)
    seed_artist = uuid.uuid4()
    seed = data.song("Seed", "Seed", near(centre, data.rng), artist_mbid=seed_artist)
    tags = write_tags(tmp_path / "t.parquet", [("x", "X", True, "house", 1, True)])
    styles = write_styles(
        tmp_path / "s.parquet",
        [
            style(str(seed_artist), "Seed", "Grime", 3, 3, 3),
            style(str(other), "Other", "Afrobeat", 4, 4, 4),
        ],
    )
    path = {"set": styles, "unset": None, "missing": tmp_path / "missing.parquet"}[discogs]
    config = settings(
        labels=True, labels_path=tags, labels_discogs_path=path, candidates=5, widen_to=5
    )
    gen = Item2VecGenerator(GeneratorDeps(pool=pool, catalog=None), config, fill=NoFill())

    result = gen.generate(uuid.uuid4(), seed)

    if discogs == "set":
        assert result.model_version.endswith("+labels-dc")
        assert artists_of(data, result.tracks) == set()  # "Other" dropped
    else:  # exactly as before: the seed artist has no MusicBrainz tags
        assert "+labels" not in result.model_version
        assert artists_of(data, result.tracks) == {"Other"}


def test_the_version_says_when_discogs_styles_were_loaded(
    data: Data, pool: ConnectionPool, tmp_path: Path
) -> None:
    """A MusicBrainz-tagged seed: filtered either way, `-dc` only with Discogs loaded."""
    centre, other = others(data)
    seed_artist = uuid.uuid4()
    seed = data.song("Seed", "Seed", near(centre, data.rng), artist_mbid=seed_artist)
    tags = write_tags(
        tmp_path / "t.parquet",
        [
            (str(seed_artist), "Seed", True, "reggaeton", 1, True),
            (str(other), "Other", True, "afrobeats", 3, True),
        ],
    )
    styles = write_styles(tmp_path / "s.parquet", [style("x", "X", "Grime", 3, 3, 3)])
    deps = GeneratorDeps(pool=pool, catalog=None)
    versions = []
    for path in (None, styles):
        config = settings(labels=True, labels_path=tags, labels_discogs_path=path)
        gen = Item2VecGenerator(deps, config.model_copy(update={"candidates": 5}), fill=NoFill())
        versions.append(gen.generate(uuid.uuid4(), seed).model_version)

    assert versions[0].endswith("+hw2+labels")
    assert versions[1].endswith("+hw2+labels-dc")
    assert radio_version("m+hw2", labels=True, discogs=True, replays=True) == (
        "m+hw2+labels-dc+replays"
    )
    assert radio_version("m+hw2", discogs=True) == "m+hw2"  # not filtered: no step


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
        "old_dummy",
        "similar_artists",
        "baseline_versions",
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
