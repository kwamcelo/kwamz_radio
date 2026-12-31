import re

import pytest

from kwamz_core.titles import INSTRUMENTAL_PG, LIVE_PG, Versions, is_instrumental, is_live, matching


@pytest.mark.parametrize(
    "title",
    [
        "nike air dunks - inst",
        "Song (Inst.)",
        "Song [Inst]",
        "Song (Instrumental)",
        "Song - Instrumental Version",
        "Song – Inst.",
        "Be Patient Grow Daily (Instrumental)",
        "INSTRUMENTAL",
    ],
)
def test_instrumentals_by_title(title: str) -> None:
    assert is_instrumental(title)


@pytest.mark.parametrize(
    "title", ["Hold On", "Instinct", "Song (Instinct Remix)", "Instrumentalist", "Insta", "", None]
)
def test_vocal_songs_by_title(title: str | None) -> None:
    assert not is_instrumental(title)


def test_the_postgres_rule_is_the_same_rule() -> None:
    # PostgreSQL's \y is Python's \b: the patterns differ only there and in the order of
    # the dashes in the bracket.
    as_python = re.compile(INSTRUMENTAL_PG.replace(r"\y", r"\b"), re.IGNORECASE)
    for title in ["song - inst", "Song (Instrumental)", "Instinct", "Hold On", "x [Inst.]"]:
        assert (as_python.search(title) is not None) == is_instrumental(title)


@pytest.mark.parametrize(
    "title",
    [
        "Song (Live)",
        "Through the Wire (live)",
        "Di nuovo (Live @ San Siro 2025)",
        "Killin Dem (Apple Music Live)",
        "Exodus - Live",
        "Song - Live at Wembley",
        "Song [Live 1990]",
    ],
)
def test_live_versions_by_title(title: str) -> None:
    assert is_live(title)


@pytest.mark.parametrize(
    "title",
    ["Live and Let Die", "Reasons to Live", "Alive", "Song (Deliver Remix)", "Liver", "", None],
)
def test_studio_songs_by_title(title: str | None) -> None:
    assert not is_live(title)


def test_the_postgres_live_rule_is_the_same_rule() -> None:
    as_python = re.compile(LIVE_PG.replace(r"\y", r"\b"), re.IGNORECASE)
    for title in ["Song (Live)", "Song - Live at X", "Live and Let Die", "Alive", "x [live]"]:
        assert (as_python.search(title) is not None) == is_live(title)


def test_the_version_match() -> None:
    assert matching("Hold On") == Versions(instrumental=False, live=False)
    assert matching("nike air dunks - inst") == Versions(instrumental=True, live=False)
    assert matching("Song (Live)") == Versions(instrumental=False, live=None)
