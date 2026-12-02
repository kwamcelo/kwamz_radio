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
from kwamz_ml.item2vec.coverage import known_songs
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
        # Includes MBIDs MusicBrainz merged into the one a `songs` row carries.
        known = known_songs(conn)
        conn.execute(
            "create temp table item2vec_load"
            " (mbid uuid primary key, embedding vector(64), listen_count integer)"
            " on commit drop"
        )
        written: set[UUID] = set()
        with conn.cursor().copy(
            "copy item2vec_load (mbid, embedding, listen_count) from stdin"
        ) as copy:
            # Most frequent first: if an old and a merged MBID both have vectors, the
            # better-trained one wins.
            for key in vectors.index_to_key:
                mbid = _mbid(str(key))
                hit = known.get(str(mbid)) if mbid else None
                if hit is None or hit[0] in written:
                    continue
                count = int(vectors.get_vecattr(key, "count"))
                copy.write_row((hit[0], to_pgvector(vectors[key]), count))
                written.add(hit[0])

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
    songs_with_mbid = sum(1 for k, (mbid, _) in known.items() if k == str(mbid))
    return PublishStats(trained.version, len(vectors), songs_with_mbid, len(written))
