import gzip
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from kwamz_pipeline.discogs import styles
from kwamz_pipeline.discogs.__main__ import main
from kwamz_pipeline.musicbrainz.dump import DumpFormatError
from kwamz_pipeline.testing.musicbrainz_dump import ARTIST_1, ARTIST_2, TABLES, write_fixture_dump

ARTIST_3 = "bbbbbbbb-0000-0000-0000-000000000003"
ARTIST_4 = "bbbbbbbb-0000-0000-0000-000000000004"


def mb_artist(row_id: str, mbid: str, name: str) -> list[str]:
    return [row_id, mbid, name, name, *["\\N"] * 9, "", "0", "2026-01-01", "f", "\\N", "\\N"]


ARTISTS = [
    *TABLES["artist"],
    mb_artist("3", ARTIST_3, "Twin"),
    mb_artist("4", ARTIST_4, "wstrn"),  # WSTRN's name, another case: no longer unique
    mb_artist("5", "bbbbbbbb-0000-0000-0000-000000000005", "Unlinked"),
]


def url(url_id: str, address: str) -> list[str]:
    return [url_id, f"dddddddd-0000-0000-0000-0000000000{url_id}", address, "0", "2026-01-01"]


URLS = [
    url("50", "https://www.discogs.com/artist/100"),
    url("51", "http://discogs.com/artist/200-WSTRN"),  # http, no www, a name slug
    url("52", "https://www.discogs.com/artist/201/"),  # trailing slash
    url("53", "https://www.discogs.com/label/100"),  # a label page, not an artist
    url("54", "https://example.com/artist/1"),
    url("55", "https://www.discogs.com/artist/300?anv=Grime"),  # query string
]


def link(link_id: str, artist: str, url_id: str) -> list[str]:
    return [link_id, "1", artist, url_id, "0", "2026-01-01", "0", "", ""]


LINKS = [
    link("1", "1", "50"),  # Odeal -> Discogs 100
    link("2", "2", "51"),  # WSTRN -> Discogs 200 and 201
    link("3", "2", "52"),
    link("4", "3", "50"),  # Twin -> Discogs 100 too: one Discogs artist, two MB artists
    link("5", "3", "53"),
    link("6", "3", "54"),
    link("7", "4", "55"),  # wstrn -> Discogs 300
]

MASTERS = """<masters>
<master id="1"><main_release>11</main_release>
  <artists><artist><id>100</id><name>Odeal</name></artist></artists>
  <genres><genre>Funk / Soul</genre></genres>
  <styles><style>Contemporary R&amp;B</style><style>Afrobeat</style></styles>
</master>
<master id="2"><artists><artist><id>200</id><name>WSTRN</name></artist>
  <artist><id>201</id><name>WSTRN (2)</name></artist></artists>
  <styles><style>Contemporary R&amp;B</style><style>Synth-pop</style></styles></master>
<master id="3"><artists><artist><id>999</id><name>Unlinked</name></artist></artists>
  <styles><style>Grime</style></styles></master>
<master id="4"><artists><artist><id>100</id><name>Odeal</name></artist></artists>
  <genres><genre>Pop</genre></genres></master>
<master id="5"><artists><artist><id>300</id><name>wstrn</name></artist></artists>
  <styles><style>Synth-pop</style></styles></master>
<master id="6"><artists><artist><id>300</id><name>wstrn</name></artist></artists>
  <styles><style>Synth-pop</style><style>Pop Rap</style></styles></master>
<master id="7"><artists><artist><id>300</id><name>wstrn</name></artist></artists>
  <styles><style>Grime</style></styles></master>
</masters>
"""

RELEASES = """<releases>
<release id="11" status="Accepted">
  <artists><artist><id>100</id><name>Odeal</name></artist></artists>
  <styles><style>House</style></styles>
  <master_id is_main_release="true">1</master_id>
</release>
<release id="12"><artists><artist><id>100</id><name>Odeal</name></artist></artists>
  <styles><style>Afrobeat</style></styles><master_id>1</master_id></release>
<release id="13"><artists><artist><id>100</id><name>Odeal</name></artist></artists>
  <styles><style>Contemporary R&amp;B</style></styles><master_id>0</master_id></release>
<release id="14"><artists><artist><id>100</id><name>Odeal</name></artist></artists>
  <styles><style>Contemporary R&amp;B</style><style>Soul</style></styles></release>
<release id="15"><artists><artist><id>201</id><name>WSTRN</name></artist></artists>
  <styles><style>Afroswing</style></styles><master_id>0</master_id></release>
<release id="16">
  <artists><artist><id>100</id><name>Odeal</name></artist></artists>
  <extraartists><artist><id>200</id><name>WSTRN</name><role>Producer</role></artist>
  </extraartists>
  <styles><style>Grime</style></styles>
  <tracklist><track><title>Soweto</title>
    <artists><artist><id>201</id><name>WSTRN</name></artist></artists>
    <extraartists><artist><id>300</id><name>wstrn</name></artist></extraartists>
  </track></tracklist>
</release>
</releases>
"""


def write_discogs(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for kind, text in (("masters", MASTERS), ("releases", RELEASES)):
        with gzip.open(folder / f"discogs_20261201_{kind}.xml.gz", "wt") as f:
            f.write(text)
    return folder


def write_mb(folder: Path, tables: dict[str, list[list[str]]] | None = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    write_fixture_dump(folder, tables or {"artist": ARTISTS, "l_artist_url": LINKS, "url": URLS})
    return folder


type Row = tuple[str, str, bool, str, int, int, int]


def rows_of(path: Path) -> list[Row]:
    return [tuple(r.values()) for r in pq.read_table(path).to_pylist()]  # pyright: ignore[reportReturnType]


ODEAL: list[tuple[str, int]] = [("Contemporary R&B", 3), ("Afrobeat", 1), ("Grime", 1), ("Soul", 1)]


def test_styles_count_each_master_once_and_each_lone_release_on_its_own(tmp_path: Path) -> None:
    discogs, mb = write_discogs(tmp_path / "discogs"), write_mb(tmp_path / "mb")

    report = styles.extract_styles(discogs, mb)

    # Odeal: master 1 (its own styles, not its releases' House or extra Afrobeat),
    # three lone releases (master_id 0, or none at all: each its own record). Master 4
    # has no styles: not a record that counts. Twin links to the same Discogs artist.
    # WSTRN: master 2 credits both its Discogs artists: one record, not two; release 15.
    # wstrn: three records, but only one with a style that isn't broad.
    assert rows_of(discogs / "artist_styles.parquet") == [
        *[(ARTIST_1, "Odeal", True, s, n, 4, 4) for s, n in ODEAL],
        (ARTIST_2, "WSTRN", False, "Afroswing", 1, 2, 2),
        (ARTIST_2, "WSTRN", False, "Contemporary R&B", 1, 2, 2),
        (ARTIST_2, "WSTRN", False, "Synth-pop", 1, 2, 2),
        *[(ARTIST_3, "Twin", True, s, n, 4, 4) for s, n in ODEAL],
        (ARTIST_4, "wstrn", False, "Synth-pop", 2, 3, 1),
        (ARTIST_4, "wstrn", False, "Grime", 1, 3, 1),
        (ARTIST_4, "wstrn", False, "Pop Rap", 1, 3, 1),
    ]
    assert report == styles.StylesReport(
        linked_artists=4, masters=7, releases=6, lone_releases=4, artists=4, rows=14
    )
    # the unpacked MusicBrainz tables are cleaned up, the dumps left alone
    assert sorted(p.name for p in discogs.iterdir()) == [
        "artist_styles.parquet",
        "discogs_20261201_masters.xml.gz",
        "discogs_20261201_releases.xml.gz",
    ]
    assert sorted(p.name for p in mb.iterdir()) == ["mbdump.tar.bz2"]


def test_only_main_artists_count(tmp_path: Path) -> None:
    """Release 16 (no master) credits WSTRN and wstrn only as producer and on a track."""
    discogs, mb = write_discogs(tmp_path / "discogs"), write_mb(tmp_path / "mb")
    styles.extract_styles(discogs, mb)

    grime = {r[0] for r in rows_of(discogs / "artist_styles.parquet") if r[3] == "Grime"}
    assert grime == {ARTIST_1, ARTIST_3, ARTIST_4}  # wstrn from its own master 7
    wstrn = [r for r in rows_of(discogs / "artist_styles.parquet") if r[0] == ARTIST_4]
    assert {r[5] for r in wstrn} == {3}


@pytest.mark.parametrize(
    ("address", "expected"),
    [
        ("https://www.discogs.com/artist/100", 100),
        ("http://www.discogs.com/artist/100", 100),
        ("https://discogs.com/artist/100", 100),
        ("https://www.discogs.com/artist/100-Odeal", 100),
        ("https://www.discogs.com/artist/100/", 100),
        ("https://www.discogs.com/artist/100?anv=Odeal", 100),
        ("https://www.discogs.com/label/100", None),
        ("https://www.discogs.com/artist/Odeal", None),
        ("https://example.com/discogs.com/artist/100", None),
    ],
)
def test_discogs_artist_urls(address: str, expected: int | None) -> None:
    assert styles.discogs_artist_id(address) == expected


def test_a_table_with_other_columns_stops_it_and_cleans_up(tmp_path: Path) -> None:
    bad = [row[:5] for row in LINKS]
    mb = write_mb(tmp_path / "mb", {"artist": ARTISTS, "l_artist_url": bad, "url": URLS})
    discogs = write_discogs(tmp_path / "discogs")
    with pytest.raises(DumpFormatError, match="l_artist_url"):
        styles.extract_styles(discogs, mb)
    assert sorted(p.name for p in discogs.iterdir()) == [
        "discogs_20261201_masters.xml.gz",
        "discogs_20261201_releases.xml.gz",
    ]


def test_a_failed_write_leaves_the_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    discogs, mb = write_discogs(tmp_path / "discogs"), write_mb(tmp_path / "mb")
    out = discogs / "artist_styles.parquet"
    out.write_bytes(b"old")

    def broken(*args: object, **kwargs: object) -> None:
        Path(str(args[1])).write_bytes(b"half")
        raise OSError("disk full")

    monkeypatch.setattr(styles.pq, "write_table", broken)
    with pytest.raises(OSError, match="disk full"):
        styles.extract_styles(discogs, mb)
    assert out.read_bytes() == b"old"
    assert sorted(p.name for p in discogs.iterdir() if p.name.startswith(".")) == []


def test_a_missing_dump_file_stops_it(tmp_path: Path) -> None:
    discogs = write_discogs(tmp_path / "discogs")
    (discogs / "discogs_20261201_masters.xml.gz").unlink()
    with pytest.raises(FileNotFoundError, match="masters"):
        styles.extract_styles(discogs, write_mb(tmp_path / "mb"))


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    discogs, mb = write_discogs(tmp_path / "discogs"), write_mb(tmp_path / "mb")
    out = tmp_path / "s.parquet"
    main(["styles", str(discogs), "--musicbrainz", str(mb), "--out", str(out)])
    assert out.exists()
    assert '"rows": 14' in capsys.readouterr().out
