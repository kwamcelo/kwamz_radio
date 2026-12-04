import math
from pathlib import Path

import pytest

from kwamz_core.personal import PLAYLISTS_FILE, PersonalPlaylists


def test_playlists_drop_repeats_and_empty_ones() -> None:
    p = PersonalPlaylists.from_playlists([["a", "b", "a"], [], ["b", "c"]])
    assert p.sizes == (2, 2)
    assert p.songs == {"a": (0,), "b": (0, 1), "c": (1,)}


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    p = PersonalPlaylists.from_playlists([["1", "2"], ["2", "3", "4"]])
    path = p.save(tmp_path / "personal")
    assert path == tmp_path / "personal" / PLAYLISTS_FILE
    assert PersonalPlaylists.load(tmp_path / "personal") == p


def test_an_unknown_format_is_refused(tmp_path: Path) -> None:
    (tmp_path / PLAYLISTS_FILE).write_text('{"format": 99, "sizes": [], "songs": {}}')
    with pytest.raises(ValueError, match="format"):
        PersonalPlaylists.load(tmp_path)


def test_co_occurring_counts_shared_playlists_and_prefers_small_ones() -> None:
    small = ["seed", "twice", "small"]
    big = ["seed", "twice", "big", *(f"x{i}" for i in range(12))]
    p = PersonalPlaylists.from_playlists([small, big, ["elsewhere", "small"]])

    weights = p.co_occurring("seed")

    assert "seed" not in weights and "elsewhere" not in weights
    assert weights["twice"] > weights["small"] > weights["big"]
    assert weights["twice"] == pytest.approx(1 / math.log2(4) + 1 / math.log2(16))
    assert p.co_occurring("not in any playlist") == {}


def test_weights_are_rounded_so_ties_are_exact() -> None:
    playlists = [["seed", "a", "b", *(f"x{s}-{i}" for i in range(s))] for s in (1, 5, 9)]
    weights = PersonalPlaylists.from_playlists(playlists).co_occurring("seed")
    assert weights["a"] == weights["b"] == round(weights["a"], 9)


def test_ids_of_one_song_share_its_playlists_and_survive_a_save(tmp_path: Path) -> None:
    p = PersonalPlaylists.from_playlists([["album", "x"], ["y", "z"]])
    merged = p.with_same_songs([["single", "album"], ["lonely"]])

    assert merged.songs["single"] == merged.songs["album"] == (0,)
    # never the song itself under its other ID
    x = {"x": round(1 / math.log2(3), 9)}
    assert merged.co_occurring("single") == merged.co_occurring("album") == x
    merged.save(tmp_path)
    assert PersonalPlaylists.load(tmp_path) == merged


def test_a_missing_file_names_the_import_command(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="python -m kwamz_pipeline.personal playlists"):
        PersonalPlaylists.load(tmp_path)
