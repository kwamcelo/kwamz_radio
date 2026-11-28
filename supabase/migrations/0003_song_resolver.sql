-- C1: song resolver (artist + title → MBID → ISRC → Apple ID).
-- See docs/tickets/C1-song-resolver.md and kwamz_core/resolver.py.
--
-- Both tables are internal to the resolver: service_role only, RLS on, no policies.

-- Every external lookup the resolver makes, so re-resolving (re-imports, retrains)
-- costs no requests. `found = false` caches a miss; misses are retried after a while
-- (the resolver decides how long), hits are kept.
create table lookup_cache (
  -- 'listenbrainz_lookup', 'musicbrainz_recording', 'apple_isrc', 'apple_search'.
  source text not null,
  -- Normalised request key, e.g. an MBID, an ISRC or '<storefront>:<search term>'.
  key text not null,
  found boolean not null,
  -- The parsed result (not the raw HTTP body).
  value jsonb not null,
  fetched_at timestamptz not null default now(),
  primary key (source, key)
);

-- Artist/title pairs that could not be resolved to any song. A later successful
-- resolve of the same pair deletes its row.
create table unmatched_songs (
  artist text not null,
  title text not null,
  duration_ms integer check (duration_ms > 0),
  reason text not null check (
    reason in ('not_found', 'ambiguous_apple_match', 'duration_mismatch')
  ),
  detail jsonb not null default '{}',
  attempts integer not null default 1 check (attempts > 0),
  first_seen_at timestamptz not null default now(),
  last_seen_at timestamptz not null default now(),
  primary key (artist, title)
);

-- Real Supabase grants anon/authenticated default privileges on new tables.
revoke all on lookup_cache, unmatched_songs from anon, authenticated;
grant all on lookup_cache, unmatched_songs to service_role;

alter table lookup_cache enable row level security;
alter table unmatched_songs enable row level security;
