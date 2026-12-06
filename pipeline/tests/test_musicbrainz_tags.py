from pathlib import Path

import pyarrow.parquet as pq
import pytest

from kwamz_pipeline.musicbrainz import tags
from kwamz_pipeline.musicbrainz.__main__ import main
from kwamz_pipeline.musicbrainz.dump import DumpFormatError
from kwamz_pipeline.testing.musicbrainz_dump import ARTIST_1, ARTIST_2, TABLES, write_fixture_dump

GENRE = [
    ["1", "54c01942-22fd-4184-9877-1db0089b18f1", "afroswing", "", "0", "2026-01-01"],
    ["2", "54c01942-22fd-4184-9877-1db0089b18f2", "r&b", "", "0", "2026-01-01"],
]
DERIVED = {
    "tag": [["7", "afroswing", "2"], ["8", "r&b", "1"], ["9", "british", "1"], ["10", "x", "1"]],
    "artist_tag": [
        ["1", "7", "3", "2026-01-01"],
        ["1", "9", "1", "2026-01-01"],  # not a genre: kept, marked
        ["2", "8", "1", "2026-01-01"],
        ["2", "10", "0", "2026-01-01"],  # voted down to nothing: dropped
        ["99", "8", "1", "2026-01-01"],  # artist not in the dump: dropped
    ],
}


# A third artist, untagged, also called "wstrn": that name is no longer unique.
ARTISTS = [
    *TABLES["artist"],
    ["3", "bbbbbbbb-0000-0000-0000-000000000003", "wstrn", "wstrn",
     *["\\N"] * 9, "", "0", "2026-01-01", "f", "\\N", "\\N"],
]  # fmt: skip


def write_dumps(folder: Path) -> Path:
    write_fixture_dump(folder, {"artist": ARTISTS, "genre": GENRE})
    write_fixture_dump(folder, DERIVED, name="mbdump-derived.tar.bz2")
    return folder


def row(mbid: str, name: str, unique: bool, tag: str, votes: int, genre: bool) -> dict[str, object]:
    return {"artist_mbid": mbid, "artist": name, "name_unique": unique, "tag": tag,
            "votes": votes, "genre": genre}  # fmt: skip


def test_tags_keeps_positive_votes_by_artist_mbid(tmp_path: Path) -> None:
    report = tags.extract_tags(write_dumps(tmp_path))

    rows = pq.read_table(tmp_path / "artist_tags.parquet").to_pylist()
    assert rows == [
        row(ARTIST_1, "Odeal", True, "afroswing", 3, True),
        row(ARTIST_1, "Odeal", True, "british", 1, False),
        row(ARTIST_2, "WSTRN", False, "r&b", 1, True),
    ]
    assert (report.artists, report.rows, report.genre_rows, report.artists_with_genre) == (
        2, 3, 2, 2,
    )  # fmt: skip
    # the unpacked tables are cleaned up, the archives left alone
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "artist_tags.parquet", "mbdump-derived.tar.bz2", "mbdump.tar.bz2",
    ]  # fmt: skip


def test_a_missing_table_stops_it(tmp_path: Path) -> None:
    write_fixture_dump(tmp_path, {"artist": TABLES["artist"]})  # no genre table
    write_fixture_dump(tmp_path, DERIVED, name="mbdump-derived.tar.bz2")
    with pytest.raises(DumpFormatError, match="genre"):
        tags.extract_tags(tmp_path)


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(["tags", str(write_dumps(tmp_path)), "--out", str(tmp_path / "t.parquet")])
    assert (tmp_path / "t.parquet").exists()
    assert '"rows": 3' in capsys.readouterr().out
