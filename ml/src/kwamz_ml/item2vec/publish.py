"""Write a trained item2vec model into `songs.embedding` and make it the active model.

One transaction: register the version in `model_versions`, clear every embedding, write
the new ones for MBIDs that exist in `songs`, and switch the active `item2vec` row. The
API therefore only ever sees vectors from one model. Publishing an older version again
is a rollback; publishing the current one again fills in songs resolved since.
"""

from dataclasses import dataclass
from typing import Any
from uuid import UUID

import psycopg
from psycopg.types.json import Jsonb

from kwamz_core.embeddings import EMBEDDING_DIM, to_pgvector
from kwamz_ml.item2vec.train import TrainedModel


@dataclass(frozen=True)
class PublishStats:
    version: str
    vocab: int
    songs_with_mbid: int
    written: int

    @property
    def coverage(self) -> float:
        """Share of the model's songs that exist in `songs` (so can be recommended)."""
        return self.written / self.vocab if self.vocab else 0.0

    def summary(self) -> str:
        return (
            f"{self.version}: {self.written:,} of {self.vocab:,} model songs written"
            f" ({100 * self.coverage:.1f}%); {self.songs_with_mbid:,} songs have an MBID"
        )


def _mbid(key: str) -> UUID | None:
    try:
        return UUID(key)
    except ValueError:
        return None


def publish(conn: psycopg.Connection, trained: TrainedModel) -> PublishStats:
    """All or nothing: runs in `conn.transaction()` (use an autocommit connection, or
    commit afterwards)."""
    vectors = trained.vectors
    if vectors.vector_size != EMBEDDING_DIM:
        raise ValueError(f"model has {vectors.vector_size} dimensions, expected {EMBEDDING_DIM}")
    with conn.transaction():
        known: set[UUID] = {
            row[0] for row in conn.execute("select mbid from songs where mbid is not null")
        }
        conn.execute(
            "create temp table item2vec_load"
            " (mbid uuid primary key, embedding vector(64), listen_count integer)"
            " on commit drop"
        )
        written = 0
        with conn.cursor().copy(
            "copy item2vec_load (mbid, embedding, listen_count) from stdin"
        ) as copy:
            for key in vectors.index_to_key:
                mbid = _mbid(str(key))
                if mbid is None or mbid not in known:
                    continue
                count = int(vectors.get_vecattr(key, "count"))
                copy.write_row((mbid, to_pgvector(vectors[key]), count))
                written += 1

        metrics: dict[str, Any] = {"training": trained.meta}
        conn.execute(
            "insert into model_versions (id, kind, metrics) values (%s, 'item2vec', %s)"
            " on conflict (id) do nothing",
            (trained.version, Jsonb(metrics)),
        )
        conn.execute(
            "update songs set embedding = null, listen_count = 0"
            " where embedding is not null or listen_count <> 0"
        )
        conn.execute(
            "update songs s set embedding = t.embedding, listen_count = t.listen_count"
            " from item2vec_load t where s.mbid = t.mbid"
        )
        conn.execute(
            "update model_versions set is_active = false where kind = 'item2vec' and is_active"
        )
        conn.execute("update model_versions set is_active = true where id = %s", (trained.version,))
    return PublishStats(trained.version, len(vectors), len(known), written)
