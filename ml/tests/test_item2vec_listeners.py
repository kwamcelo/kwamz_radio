from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from kwamz_core.song_index import LISTENERS_FILE, SongIndex
from kwamz_core.testing.song_index import write_index
from kwamz_ml.item2vec.__main__ import main
from kwamz_ml.item2vec.listeners import count_listeners, write_listeners

START = datetime(2024, 1, 1, tzinfo=UTC)


def write_compact(folder: Path, files: dict[str, list[tuple[int, list[int]]]]) -> Path:
    """Compact sessions: `files` maps 'year=Y/month=M' to (user, tracks) sessions."""
    recordings = pa.table(
        {
            # rows not in id order: ids, not row positions, are what sessions hold
            "id": pa.array([2, 0, 3, 1], pa.int32()),
            "recording_mbid": ["m2", "m0", "m3", "m1"],
            "artist_mbid": [None] * 4,
            "listens": pa.array([9, 3, 1, 0], pa.int64()),
        }
    )
    folder.mkdir(parents=True)
    pq.write_table(recordings, folder / "recordings.parquet")
    for partition, sessions in files.items():
        (folder / "sessions" / partition).mkdir(parents=True)
        table = pa.table(
            {
                "user": pa.array([u for u, _ in sessions], pa.int32()),
                "start": pa.array([START] * len(sessions), pa.timestamp("s", tz="UTC")),
                "tracks": pa.array([t for _, t in sessions], pa.list_(pa.int32())),
            }
        )
        pq.write_table(table, folder / "sessions" / partition / "part-00000.parquet")
    return folder


@pytest.fixture
def compact(tmp_path: Path) -> Path:
    return write_compact(
        tmp_path / "compact",
        {
            # user 0 plays m0 four times over two months: still one listener
            "year=2024/month=01": [(0, [0, 1, 0]), (1, [0, 2])],
            "year=2024/month=02": [(0, [0, 0]), (2, [1, 0]), (1, [1])],
        },
    )


@pytest.mark.parametrize("buckets", [1, 3, 64])
def test_counts_distinct_users_per_song_across_files(compact: Path, buckets: int) -> None:
    mbids, counts = count_listeners(compact, buckets=buckets)

    assert dict(zip(mbids.to_pylist(), counts.tolist(), strict=True)) == {
        "m0": 3, "m1": 3, "m2": 1, "m3": 0,
    }  # fmt: skip


def test_listeners_are_added_to_an_index_by_vocabulary_key(tmp_path: Path, compact: Path) -> None:
    items = [{"key": "m2"}, {"key": "not-in-sessions"}, {"key": "m0"}]
    folder = write_index(tmp_path / "index", items, [[1, 0]] * 3)

    assert write_listeners(folder, compact) == (3, 2)

    index = SongIndex.load(folder)
    assert index.has_listeners
    assert [i.listeners for i in index.items([0, 1, 2])] == [1, None, 3]
    metadata = pq.read_schema(folder / LISTENERS_FILE).metadata
    assert metadata[b"version"] == b"item2vec-test"


def test_the_listeners_command_adds_listeners_to_an_index(
    tmp_path: Path, compact: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = write_index(tmp_path / "index", [{"key": "m1"}], [[1, 0]])

    main(["listeners", str(folder), "--compact", str(compact)])

    assert (folder / LISTENERS_FILE).exists()
    assert "listeners.parquet written for 1 songs (1 in the sessions)" in capsys.readouterr().out
