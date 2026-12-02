"""Song embeddings in `songs.embedding` (pgvector), shared by training and the API."""

from collections.abc import Iterable

import psycopg

# Fixed by migration 0004 (`vector(64)`). Changing it needs a migration.
EMBEDDING_DIM = 64


def to_pgvector(values: Iterable[float]) -> str:
    """pgvector's text format, e.g. '[0.1,-0.2]'. Psycopg sends it as text; cast with
    `%s::vector` in queries."""
    return "[" + ",".join(repr(float(v)) for v in values) + "]"


def parse_pgvector(text: str) -> list[float]:
    return [float(v) for v in text.strip("[]").split(",")] if text.strip("[]") else []


def active_model(conn: psycopg.Connection, kind: str = "item2vec") -> str | None:
    """Id of the active model of this kind in `model_versions`, if any."""
    row = conn.execute(
        "select id from model_versions where kind = %s and is_active", (kind,)
    ).fetchone()
    return row[0] if row else None
