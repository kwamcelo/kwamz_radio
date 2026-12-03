from pathlib import Path

import pyarrow.parquet as pq
import pytest

from kwamz_pipeline.musicbrainz import dump
from kwamz_pipeline.musicbrainz.__main__ import main
from kwamz_pipeline.testing.musicbrainz_dump import (
    ARTIST_1,
    ARTIST_2,
    REC_A,
    REC_B,
    REC_C,
    REC_OLD,
    TABLES,
    write_fixture_dump,
)


def test_extract_keeps_recordings_isrcs_and_redirects(tmp_path: Path) -> None:
    archive = write_fixture_dump(tmp_path)
    out = tmp_path / "out"

    report = dump.extract(archive, out)

    assert (report.recordings, report.isrcs, report.recordings_with_isrc, report.redirects) == (
        3, 3, 2, 1,
    )  # fmt: skip
    assert report.schema_sequence == 30
    recordings = {r["mbid"]: r for r in pq.read_table(out / "recordings.parquet").to_pylist()}
    assert recordings[REC_A] == {
        "mbid": REC_A,
        "title": "Composure 2",
        "artist": "Odeal",
        "artist_mbid": ARTIST_1,
        "length_ms": 201000,
    }
    # the credit as printed, its first artist's MBID, an unknown length stays unknown
    assert recordings[REC_B]["artist"] == "WSTRN & Odeal"
    assert recordings[REC_B]["artist_mbid"] == ARTIST_2
    assert recordings[REC_B]["length_ms"] is None
    # COPY escapes are undone
    assert recordings[REC_C]["title"] == "Back\\slash"
    assert recordings[REC_C]["artist"] == "Tab\tName"

    isrcs = sorted((r["mbid"], r["isrc"]) for r in pq.read_table(out / "isrcs.parquet").to_pylist())
    # upper-cased; the ISRC of a recording missing from the dump is dropped
    assert isrcs == [(REC_A, "GBAAA2000001"), (REC_A, "QZHN51943257"), (REC_B, "GBAAA2000002")]
    assert pq.read_table(out / "redirects.parquet").to_pylist() == [
        {"old_mbid": REC_OLD, "mbid": REC_A}
    ]
    # the unpacked tables are cleaned up
    assert sorted(p.name for p in tmp_path.iterdir()) == ["mbdump.tar.bz2", "out"]


def test_a_table_with_other_columns_stops_the_extract(tmp_path: Path) -> None:
    tables = dict(TABLES)
    tables["isrc"] = [r[:3] for r in TABLES["isrc"]]  # an older/newer schema
    archive = write_fixture_dump(tmp_path, tables)
    with pytest.raises(dump.DumpFormatError, match="isrc: 3 columns"):
        dump.extract(archive, tmp_path / "out")


def test_a_missing_table_stops_the_extract(tmp_path: Path) -> None:
    tables = {k: v for k, v in TABLES.items() if k != "recording_gid_redirect"}
    archive = write_fixture_dump(tmp_path, tables)
    with pytest.raises(dump.DumpFormatError, match="recording_gid_redirect"):
        dump.extract(archive, tmp_path / "out")


def test_cli_writes_next_to_the_archive(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    archive = write_fixture_dump(tmp_path)
    main(["extract", str(archive)])
    assert (tmp_path / "recordings.parquet").exists()
    assert '"recordings": 3' in capsys.readouterr().out
