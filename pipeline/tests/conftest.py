from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest

from kwamz_pipeline.testing.listenbrainz_dump import write_fixture_dump


@pytest.fixture
def fixture_dump(tmp_path: Path) -> Path:
    """The tiny listens dump described in `kwamz_pipeline.testing.listenbrainz_dump`."""
    dumps = tmp_path / "dumps"
    dumps.mkdir()
    return write_fixture_dump(dumps)


@pytest.fixture
def conn(db_url: str) -> Iterator[psycopg.Connection]:
    """A connection to the session's throwaway database (changes are committed)."""
    with psycopg.connect(db_url) as connection:
        yield connection
