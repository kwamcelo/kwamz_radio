-- B2: item2vec embeddings. See docs/tickets/B2-item2vec-model.md and kwamz_ml/item2vec.
--
-- `songs.embedding` always holds vectors from one model: the active `item2vec` row in
-- model_versions. Publishing a model clears every embedding, writes the new ones and
-- switches the active row in a single transaction, so vectors from different training
-- runs (whose spaces don't line up) never mix.

-- Fix the dimension so the column can have an ANN index. Existing values (none are
-- written before B2) would have to match it.
alter table songs alter column embedding type vector(64);

-- How often the song occurs in the sessions the active model was trained on. The
-- re-ranker's discovery weight uses it to favour less-played songs. 0 = not in the model.
alter table songs add column listen_count integer not null default 0
  check (listen_count >= 0);

-- Nearest neighbours by cosine distance (`embedding <=> query`).
create index songs_embedding_hnsw_idx on songs using hnsw (embedding vector_cosine_ops);

-- No DDL: `lookup_cache.source` also takes 'musicbrainz_isrc' (ISRC -> recording MBIDs,
-- for linking Apple-only songs), written by kwamz_core.resolver.SongResolver.link_isrc.
