"""A tiny MusicBrainz core dump (`mbdump.tar.bz2`) for tests."""

import io
import tarfile
from pathlib import Path

REC_A = "aaaaaaaa-0000-0000-0000-000000000001"
REC_B = "aaaaaaaa-0000-0000-0000-000000000002"
REC_C = "aaaaaaaa-0000-0000-0000-000000000003"
REC_OLD = "aaaaaaaa-0000-0000-0000-0000000000ff"  # merged into REC_A
ARTIST_1 = "bbbbbbbb-0000-0000-0000-000000000001"
ARTIST_2 = "bbbbbbbb-0000-0000-0000-000000000002"

TABLES: dict[str, list[list[str]]] = {
    "artist": [
        ["1", ARTIST_1, "Odeal", "Odeal", *["\\N"] * 9, "", "0", "2026-01-01", "f", "\\N", "\\N"],
        ["2", ARTIST_2, "WSTRN", "WSTRN", *["\\N"] * 9, "", "0", "2026-01-01", "f", "\\N", "\\N"],
    ],
    "artist_credit": [
        ["10", "Odeal", "1", "1", "2026-01-01", "0", "cccccccc-0000-0000-0000-000000000010"],
        [
            "11",
            "WSTRN & Odeal",
            "2",
            "1",
            "2026-01-01",
            "0",
            "cccccccc-0000-0000-0000-000000000011",
        ],
        ["12", "Tab\\tName", "1", "1", "2026-01-01", "0", "cccccccc-0000-0000-0000-000000000012"],
    ],
    "artist_credit_name": [
        ["10", "0", "1", "Odeal", ""],
        ["11", "0", "2", "WSTRN", " & "],
        ["11", "1", "1", "Odeal", ""],
        ["12", "0", "2", "Tab\\tName", ""],
    ],
    "recording": [
        ["100", REC_A, "Composure 2", "10", "201000", "", "0", "2026-01-01", "f"],
        ["101", REC_B, "Lemonade", "11", "\\N", "", "0", "2026-01-01", "f"],
        ["102", REC_C, "Back\\\\slash", "12", "180000", "", "0", "2026-01-01", "f"],
    ],
    "isrc": [
        ["1", "100", "qzhn51943257", "0", "2026-01-01"],
        ["2", "100", "GBAAA2000001", "0", "2026-01-01"],
        ["3", "101", "GBAAA2000002", "0", "2026-01-01"],
        ["4", "999", "GBAAA2000099", "0", "2026-01-01"],  # recording not in the dump
    ],
    "recording_gid_redirect": [[REC_OLD, "100", "2026-01-01"]],
}


def write_fixture_dump(
    folder: Path, tables: dict[str, list[list[str]]] | None = None, name: str = "mbdump.tar.bz2"
) -> Path:
    path = folder / name
    with tarfile.open(path, "w:bz2") as tar:
        files = {"SCHEMA_SEQUENCE": "30\n"}
        for name, rows in (tables or TABLES).items():
            files[name] = "".join("\t".join(r) + "\n" for r in rows)
        for name, text in files.items():
            data = text.encode()
            # As in the real dump: SCHEMA_SEQUENCE at the top, the tables under mbdump/.
            info = tarfile.TarInfo(name if name == "SCHEMA_SEQUENCE" else f"mbdump/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path
