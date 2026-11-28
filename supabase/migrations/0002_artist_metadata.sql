-- B1: artist metadata for the seed fallback chain (design: same artist → similar
-- artists → MusicBrainz sub-genre). Filled by `kwamz_pipeline.listenbrainz artists`.

-- When each source was last fetched for an artist, so a long ingestion run can resume
-- and skip artists it already has. Null = never fetched.
alter table artists
  add column mb_fetched_at timestamptz,
  add column similar_fetched_at timestamptz;

create table similar_artists (
  artist_mbid uuid not null references artists (mbid) on delete cascade,
  similar_artist_mbid uuid not null references artists (mbid) on delete cascade,
  -- 'listenbrainz' now; 'apple' leaves room for Apple's similar-artist data later.
  source text not null check (source in ('listenbrainz', 'apple')),
  -- Source-specific strength (ListenBrainz: co-listening score). Higher = more similar.
  score real not null check (score >= 0),
  -- 0 = most similar, within (artist_mbid, source).
  rank smallint not null check (rank >= 0),
  primary key (artist_mbid, source, similar_artist_mbid),
  check (artist_mbid <> similar_artist_mbid)
);

grant all on similar_artists to service_role;
grant select on similar_artists to authenticated;

alter table similar_artists enable row level security;

-- Shared catalog, like artists: readable by any signed-in user.
create policy similar_artists_read on similar_artists for select to authenticated using (true);
