"""Building the local song index: MusicBrainz joins, Apple by ISRC (faked), resuming."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from gensim.models import KeyedVectors

from kwamz_core.apple import AppleMusicUnavailable
from kwamz_core.embeddings import EMBEDDING_DIM
from kwamz_core.song_index import NAMES_FILE, SongIndex
from kwamz_core.songs import AppleSong
from kwamz_ml.item2vec.__main__ import main
from kwamz_ml.item2vec.index import IsrcCache, build_index, fetch_batch, write_names
from kwamz_ml.item2vec.train import TrainedModel

REC_A = "aaaaaaaa-0000-0000-0000-000000000001"
REC_B = "aaaaaaaa-0000-0000-0000-000000000002"
REC_C = "aaaaaaaa-0000-0000-0000-000000000003"
REC_OLD = "aaaaaaaa-0000-0000-0000-0000000000ff"  # merged into REC_B
ARTIST = "bbbbbbbb-0000-0000-0000-000000000001"


def song(apple_id: str, isrc: str, duration_ms: int, title: str = "Composure 2") -> AppleSong:
    return AppleSong(
        apple_id=apple_id, title=title, artist="Odeal", isrc=isrc, duration_ms=duration_ms,
        genres=["Afrobeats"],
    )  # fmt: skip


class FakeApple:
    def __init__(self, catalog: dict[str, list[AppleSong]], refuse: frozenset[str] = frozenset()):
        self.catalog = catalog
        self.refuse = refuse
        self.requests: list[list[str]] = []

    def __call__(self, isrcs: Sequence[str]) -> list[AppleSong]:
        self.requests.append(list(isrcs))
        if self.refuse & set(isrcs):
            raise AppleMusicUnavailable("400 Bad Request", 400)
        return [s for i in isrcs for s in self.catalog.get(i, [])]


@pytest.fixture
def mb_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "mb"
    folder.mkdir()
    pq.write_table(
        pa.table(
            {
                "mbid": [REC_A, REC_B, REC_C],
                "title": ["Composure 2", "Lemonade", "No ISRC"],
                "artist": ["Odeal", "WSTRN", "Odeal"],
                "artist_mbid": [ARTIST, None, ARTIST],
                "length_ms": pa.array([201000, None, 1000], pa.int32()),
            }
        ),
        folder / "recordings.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "mbid": [REC_A, REC_A, REC_B, REC_B],
                "isrc": ["QZHN51943257", "GBAAA2000001", "GBAAA2000002", "BADISRC00000"],
            }
        ),
        folder / "isrcs.parquet",
    )
    pq.write_table(pa.table({"old_mbid": [REC_OLD], "mbid": [REC_B]}), folder / "redirects.parquet")
    return folder


@pytest.fixture
def model() -> TrainedModel:
    keys = [REC_A, REC_OLD, REC_C, "not-a-recording"]
    kv = KeyedVectors(EMBEDDING_DIM)
    kv.add_vectors(keys, np.random.default_rng(0).normal(size=(4, EMBEDDING_DIM)))
    for key, count in zip(keys, [50, 40, 30, 20], strict=True):
        kv.set_vecattr(key, "count", count)
    return TrainedModel("item2vec-test", kv, {"version": "item2vec-test"})


APPLE = {
    # the same recording on two albums, an edit of another length: closest wins
    "QZHN51943257": [song("1", "QZHN51943257", 260000), song("2", "QZHN51943257", 200500)],
    "GBAAA2000001": [song("3", "GBAAA2000001", 201000 + 4000)],
    "GBAAA2000002": [song("4", "GBAAA2000002", 180000, "Lemonade")],
}


def build(tmp_path: Path, model: TrainedModel, mb_dir: Path, apple: FakeApple):
    cache = IsrcCache(tmp_path / "out" / "apple-isrc-ca.sqlite")
    try:
        return build_index(
            model, mb_dir, tmp_path / "out", cache, apple, storefront="ca", workers=2,
            sleep=lambda _: None,
        )  # fmt: skip
    finally:
        cache.close()


def test_index_matches_model_songs_to_apple_by_isrc(
    tmp_path: Path, model: TrainedModel, mb_dir: Path
) -> None:
    apple = FakeApple(APPLE, refuse=frozenset({"BADISRC00000"}))

    report = build(tmp_path, model, mb_dir, apple)

    assert (report.songs, report.with_mbid, report.with_isrc, report.playable) == (4, 3, 2, 2)
    assert (report.listens, report.playable_listens) == (140, 90)
    index = SongIndex.load(tmp_path / "out" / "item2vec-test")
    a, old, c, unknown = index.items([0, 1, 2, 3])
    # closest length over all its ISRCs; Apple's spelling and genres
    assert (a.apple_id, a.isrc, a.duration_ms, a.genres) == (
        "2",
        "QZHN51943257",
        200500,
        ["Afrobeats"],
    )
    assert (a.mbid, a.artist_mbid, a.listens) == (REC_A, ARTIST, 50)
    # a merged MBID gets the current one; its rows keep the model's order
    assert (old.key, old.mbid, old.apple_id, old.title) == (REC_OLD, REC_B, "4", "Lemonade")
    # known to MusicBrainz without an ISRC: kept, not playable
    assert (c.mbid, c.title, c.apple_id) == (REC_C, "No ISRC", None)
    assert (unknown.key, unknown.mbid, unknown.title) == ("not-a-recording", None, None)
    # every ISRC of a model song finds its row, even ones Apple doesn't know
    assert index.row_for(isrc="GBAAA2000001") == 0
    assert index.row_for(isrc="BADISRC00000") == 1
    np.testing.assert_allclose(index.vector(1), model.vectors[REC_OLD], rtol=1e-6)
    assert index.version == "item2vec-test"
    # and by title + artist
    assert index.rows_named("No ISRC", "Odeal").tolist() == [2]


def test_names_can_be_added_to_an_index_built_without_them(
    tmp_path: Path, model: TrainedModel, mb_dir: Path
) -> None:
    build(tmp_path, model, mb_dir, FakeApple(APPLE))
    folder = tmp_path / "out" / "item2vec-test"
    (folder / NAMES_FILE).unlink()
    assert SongIndex.load(folder).rows_named("No ISRC", "Odeal").tolist() == []

    assert write_names(folder) == 4

    assert SongIndex.load(folder).rows_named("No ISRC", "Odeal").tolist() == [2]


def test_the_names_command_adds_names_to_an_index(
    tmp_path: Path, model: TrainedModel, mb_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    build(tmp_path, model, mb_dir, FakeApple(APPLE))
    folder = tmp_path / "out" / "item2vec-test"
    (folder / NAMES_FILE).unlink()

    main(["names", str(folder)])

    assert "names.parquet written for 4 songs" in capsys.readouterr().out
    assert SongIndex.load(folder).rows_named("No ISRC", "Odeal").tolist() == [2]


def test_a_second_build_asks_apple_nothing_it_already_knows(
    tmp_path: Path, model: TrainedModel, mb_dir: Path
) -> None:
    build(tmp_path, model, mb_dir, FakeApple(APPLE))
    again = FakeApple({})
    report = build(tmp_path, model, mb_dir, again)
    assert again.requests == []
    assert report.isrcs_fetched == 0
    assert report.playable == 2  # answers come from the cache


def test_a_refused_isrc_is_split_out_and_recorded_as_a_miss() -> None:
    apple = FakeApple(APPLE, refuse=frozenset({"BADISRC00000"}))
    found = fetch_batch(apple, ["GBAAA2000002", "BADISRC00000", "QZHN51943257"], lambda _: None)
    assert found["BADISRC00000"] == []
    assert [s.apple_id for s in found["GBAAA2000002"]] == ["4"]
    assert len(found["QZHN51943257"]) == 2


def test_rate_limits_and_outages_are_retried_with_backoff() -> None:
    calls: list[int] = []
    waits: list[float] = []

    def flaky(isrcs: Sequence[str]) -> list[AppleSong]:
        calls.append(1)
        if len(calls) < 3:
            raise AppleMusicUnavailable("429 Too Many Requests", 429)
        return APPLE["GBAAA2000002"]

    found = fetch_batch(flaky, ["GBAAA2000002"], waits.append)
    assert [s.apple_id for s in found["GBAAA2000002"]] == ["4"]
    assert waits == [1.0, 2.0]


def test_a_long_outage_stops_the_run(tmp_path: Path, model: TrainedModel, mb_dir: Path) -> None:
    def down(isrcs: Sequence[str]) -> list[AppleSong]:
        raise AppleMusicUnavailable("503", 503)

    with pytest.raises(AppleMusicUnavailable):
        build(tmp_path, model, mb_dir, down)  # type: ignore[arg-type]
    assert not (tmp_path / "out" / "item2vec-test").exists()
