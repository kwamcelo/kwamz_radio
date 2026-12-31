from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from kwamz_core.song_index import (
    LISTENERS_FILE,
    NAMES_FILE,
    SongIndex,
    credited_names,
    listener_table,
    name_table,
)
from kwamz_core.testing.song_index import write_index


@pytest.fixture
def index(tmp_path: Path) -> SongIndex:
    #  row  key   playable  vector
    #  0    k0    yes       (1, 0)       seed-ish
    #  1    k1    yes       (0.9, 0.1)   closest to row 0
    #  2    k2    no        (1, 0.01)    closer still, but not on Apple
    #  3    k3    yes       (0, 1)       far
    #  4    k4    yes       (-1, 0)      opposite
    items = [
        {"key": "k0", "mbid": "m0", "apple_id": "a0", "artist": "Odeal", "artist_mbid": "art1",
         "genres": ["Afrobeats", "African"], "isrc": "QZHN51943257"},
        {"key": "k1", "mbid": "m1", "apple_id": "a1", "artist": "WSTRN", "artist_mbid": "art2",
         "genres": ["Afrobeats"]},
        {"key": "k2", "mbid": "m2", "artist": "Odeal", "artist_mbid": "art1"},
        {"key": "old3", "mbid": "m3", "apple_id": "a3", "artist": "odeal",
         "genres": ["Afrobeats", "African"]},
        {"key": "k4", "mbid": "m4", "apple_id": "a4", "artist": "Kranium", "genres": ["Reggae"]},
    ]  # fmt: skip
    vectors = [[1, 0], [0.9, 0.1], [1, 0.01], [0, 1], [-1, 0]]
    folder = write_index(tmp_path / "index", items, vectors, isrcs=[("GBAAA2000002", 1)])
    return SongIndex.load(folder)


def test_neighbours_come_only_from_playable_songs_best_first(index: SongIndex) -> None:
    assert index.playable == 4
    found = index.nearest(index.vector(0), k=3)
    assert [row for row, _ in found] == [0, 1, 3]
    assert found[0][1] == pytest.approx(1.0)
    assert found[1][1] > found[2][1]


def test_excluded_rows_are_never_neighbours(index: SongIndex) -> None:
    found = index.nearest(index.vector(0), k=10, exclude=np.array([0, 2, 4]))
    assert [row for row, _ in found] == [1, 3]


def test_within_limits_neighbours_to_those_rows(index: SongIndex) -> None:
    found = index.nearest(index.vector(0), k=10, within=np.array([1, 2, 4]))
    assert [row for row, _ in found] == [1, 4]  # row 2 isn't playable
    assert index.nearest(index.vector(0), k=10, within=np.array([], dtype=np.int64)) == []


def test_within_and_exclude_together(index: SongIndex) -> None:
    found = index.nearest(index.vector(0), k=10, exclude=np.array([1]), within=np.array([0, 1]))
    assert [row for row, _ in found] == [0]


def test_artists_rows_by_several_mbids(index: SongIndex) -> None:
    assert index.artists_rows(["art2", "art1", "nope"]).tolist() == [0, 1, 2]
    assert index.artists_rows([]).tolist() == []


def test_a_songs_row_is_found_by_mbid_merged_key_apple_id_or_isrc(index: SongIndex) -> None:
    assert index.row_for(mbid="m1") == 1
    assert index.row_for(mbid="old3") == 3  # the model's key, a merged MBID
    assert index.row_for(apple_id="a4") == 4
    assert index.row_for(isrc="qzhn51943257") == 0
    assert index.row_for(isrc="GBAAA2000002") == 1  # another ISRC of the recording
    assert index.row_for(mbid="nope", apple_id="nope", isrc="nope") is None


def test_rows_matching_apple_ids_and_mbids(index: SongIndex) -> None:
    assert index.rows_matching(apple_ids=["a1"], mbids=["m4", "old3"]).tolist() == [1, 3, 4]
    assert index.rows_matching().tolist() == []


def test_rows_matching_isrcs(index: SongIndex) -> None:
    assert index.rows_matching(isrcs=["qzhn51943257", "GBAAA2000002"]).tolist() == [0, 1]
    assert index.rows_matching(isrcs=["nope"], apple_ids=["a4"]).tolist() == [4]


def test_artist_rows_by_mbid_or_by_name(index: SongIndex) -> None:
    assert index.artist_rows(artist_mbid="art1").tolist() == [0, 2]
    assert index.artist_rows(artist="ODEAL").tolist() == [0, 2, 3]
    assert index.artist_rows().tolist() == []


def test_genre_rows_share_the_most_genres(index: SongIndex) -> None:
    assert index.genre_rows(["Afrobeats", "African"]).tolist() == [0, 3]
    assert index.genre_rows(["Reggae", "Jazz"]).tolist() == [4]
    assert index.genre_rows(["Jazz"]).tolist() == []


def test_mean_vector_averages_unit_vectors_playable_or_not(index: SongIndex) -> None:
    mean = index.mean_vector(np.array([2, 3]))  # row 2 isn't playable: read from disk
    assert mean is not None
    expected = (np.array([1, 0.01]) / np.linalg.norm([1, 0.01]) + np.array([0, 1])) / 2
    assert mean == pytest.approx(expected, rel=1e-5)
    assert index.mean_vector(np.array([], dtype=np.int64)) is None


def test_items_carry_what_a_songs_row_needs(index: SongIndex) -> None:
    [item] = index.items([3])
    assert (item.row, item.key, item.mbid, item.apple_id) == (3, "old3", "m3", "a3")
    assert item.genres == ["Afrobeats", "African"]


def test_vectors_and_items_must_line_up(tmp_path: Path) -> None:
    folder = write_index(tmp_path / "bad", [{"key": "k0"}], [[1, 0], [0, 1]])
    with pytest.raises(ValueError, match="2 vectors for 1 items"):
        SongIndex.load(folder)


def test_rows_named_compare_titles_and_whole_artist_names(tmp_path: Path) -> None:
    items = [
        {"key": "k0", "title": "Composure 2", "artist": "Odeal"},
        {"key": "k1", "title": "Composure 2 (feat. Someone)", "artist": "Odeal & WSTRN"},
        {"key": "k2", "title": "Composure 2", "artist": "Someone Else"},
        {"key": "k3", "title": "Composure", "artist": "Odeal"},
        {"key": "k4", "title": None, "artist": "Odeal"},
        {"key": "k5", "title": "Hold On", "artist": "STS x RJD2"},
        {"key": "k6", "title": "Intro", "artist": "The xx"},
        {"key": "k7", "title": "Stay", "artist": "Justin Bieber"},
    ]
    index = SongIndex.load(write_index(tmp_path / "index", items, np.eye(8, 2)))

    assert index.rows_named("COMPOSURE 2", "odeal").tolist() == [0, 1]
    assert index.rows_named("Composure 2", "Nobody").tolist() == []
    assert index.rows_named("Nothing like it", "Odeal").tolist() == []
    # whole names, not substrings
    assert index.rows_named("Hold On", "X").tolist() == []
    assert index.rows_named("Hold On", "RJD2").tolist() == [5]
    assert index.rows_named("Intro", "The").tolist() == []
    assert index.rows_named("Stay", "The Kid LAROI & Justin Bieber").tolist() == [7]


def test_credited_names_split_on_credit_separators() -> None:
    assert credited_names("A & B, C; D x E feat. F ft. G with H") == set("abcdefgh")
    assert credited_names("Lil Nas X") == {"lil nas x"}
    assert credited_names("Florence + the Machine") == {"florence the machine"}
    assert credited_names(None) == frozenset()


def test_punctuation_only_titles_are_never_found_by_name(tmp_path: Path) -> None:
    items = [
        {"key": "k0", "title": "!!!!!!!", "artist": "Billie Eilish"},
        {"key": "k1", "title": "=", "artist": "Coldplay"},
        {"key": "k2", "title": None, "artist": "Coldplay"},
        {"key": "k3", "title": "Yellow", "artist": "Coldplay"},
    ]
    folder = write_index(tmp_path / "index", items, np.eye(4, 2))
    index = SongIndex.load(folder)

    assert index.rows_named("!!!!!!!", "Billie Eilish").tolist() == []
    assert index.rows_named("?", "Coldplay").tolist() == []
    assert pq.read_table(folder / NAMES_FILE)["row"].to_pylist() == [3]


def test_an_index_without_names_finds_nothing_by_name(tmp_path: Path) -> None:
    items = [{"key": "k0", "title": "Composure 2", "artist": "Odeal"}]
    index = SongIndex.load(write_index(tmp_path / "index", items, [[1, 0]], names=False))

    assert index.rows_named("Composure 2", "Odeal").tolist() == []


def test_stale_names_are_ignored_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    items = [{"key": "k0", "title": "Composure 2", "artist": "Odeal"}]
    folder = write_index(tmp_path / "index", items, [[1, 0]])
    pq.write_table(name_table(["Composure 2", "Lemonade"]), folder / NAMES_FILE)

    index = SongIndex.load(folder)

    assert index.rows_named("Composure 2", "Odeal").tolist() == []
    assert "made from 2 items, not 1" in caplog.text


def test_nearest_unmatched_finds_named_songs_without_an_apple_id(tmp_path: Path) -> None:
    items = [
        {"key": "k0", "apple_id": "a0", "title": "Played", "artist": "A"},
        {"key": "k1", "title": "Close", "artist": "B"},
        {"key": "k2", "title": "Closer", "artist": "C"},
        {"key": "k3", "title": "Far", "artist": "D"},
        {"key": "k4", "artist": "E"},  # no title: nothing to search for
    ]
    vectors = [[1, 0], [0.8, 0.2], [1, 0.05], [-1, 0], [1, 0]]
    folder = write_index(tmp_path / "index", items, vectors)
    query = np.array([1, 0], np.float32)

    assert SongIndex.load(folder).nearest_unmatched(query, 5) == []
    index = SongIndex.load(folder, unmatched=True)
    found = index.nearest_unmatched(query, 2)
    assert [row for row, _ in found] == [2, 1]
    assert found[0][1] == pytest.approx(1 / np.linalg.norm([1, 0.05]), rel=1e-3)
    rest = index.nearest_unmatched(query, 5, exclude=np.array([2]))
    assert [row for row, _ in rest] == [1, 3]
    assert [row for row, _ in index.nearest(query, 5)] == [0]


def test_instrumental_rows_by_title(tmp_path: Path) -> None:
    titles = ["Song", "Song (Instrumental)", "song - inst", None, "Instinct", "Beat [Inst.]"]
    items = [{"key": f"k{i}", "title": t} for i, t in enumerate(titles)]
    index = SongIndex.load(write_index(tmp_path / "index", items, [[1, 0]] * len(titles)))

    assert index.instrumental_rows().tolist() == [1, 2, 5]


def test_live_rows_by_title(tmp_path: Path) -> None:
    titles = ["Song", "Song (Live)", "Live and Let Die", "Song - Live at Wembley", None]
    items = [{"key": f"k{i}", "title": t} for i, t in enumerate(titles)]
    index = SongIndex.load(write_index(tmp_path / "index", items, [[1, 0]] * len(titles)))

    assert index.live_rows().tolist() == [1, 3]


def test_nearest_unmatched_within_rows(tmp_path: Path) -> None:
    items = [
        {"key": "k0", "apple_id": "a0", "title": "Played", "artist": "A"},
        {"key": "k1", "title": "Close", "artist": "B"},
        {"key": "k2", "title": "Closer", "artist": "C"},
        {"key": "k3", "title": "Far", "artist": "D"},
    ]
    vectors = [[1, 0], [0.8, 0.2], [1, 0.05], [-1, 0]]
    index = SongIndex.load(write_index(tmp_path / "index", items, vectors), unmatched=True)
    query = np.array([1, 0], np.float32)

    found = index.nearest_unmatched(query, 5, within=np.array([0, 1, 3]))
    assert [row for row, _ in found] == [1, 3]  # row 0 is playable, not unmatched
    assert index.nearest_unmatched(query, 5, within=np.array([], dtype=np.int64)) == []


def test_items_carry_their_distinct_listeners(tmp_path: Path) -> None:
    items = [{"key": "k0"}, {"key": "k1"}, {"key": "k2"}]
    folder = write_index(tmp_path / "index", items, [[1, 0]] * 3, listeners=[12, None, 0])

    index = SongIndex.load(folder)

    assert index.has_listeners
    assert [i.listeners for i in index.items([2, 0, 1])] == [0, 12, None]


def test_without_listeners_none_are_known(tmp_path: Path) -> None:
    index = SongIndex.load(write_index(tmp_path / "index", [{"key": "k0"}], [[1, 0]]))

    assert not index.has_listeners
    assert index.items([0])[0].listeners is None


@pytest.mark.parametrize(
    ("counts", "version", "metadata", "warning"),
    [
        ([5, 6], "item2vec-test", None, "made from 2 items, not 1"),
        ([5], "item2vec-old", None, "made for model item2vec-old, not item2vec-test"),
        ([5], "item2vec-test", {b"items": b"many"}, "made from many items, not 1"),
        ([5], "item2vec-test", {}, "made from unknown items, not 1"),
    ],
)
def test_stale_listeners_are_ignored_with_a_warning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    counts: list[int],
    version: str,
    metadata: dict[bytes, bytes] | None,
    warning: str,
) -> None:
    folder = write_index(tmp_path / "index", [{"key": "k0"}], [[1, 0]])
    stale = listener_table(np.array(counts, dtype=np.int32), np.ones(len(counts), bool), version)
    if metadata is not None:
        stale = stale.replace_schema_metadata(metadata)
    pq.write_table(stale, folder / LISTENERS_FILE)

    index = SongIndex.load(folder)

    assert not index.has_listeners
    assert index.items([0])[0].listeners is None
    assert f"listeners.parquet was {warning}" in caplog.text
