-- Discovery radio 2a: a seed outside the model can stand in for itself with the songs it
-- shares the owner's playlists with (kwamz_api.generators.seeds.personal).

alter type seed_strategy add value if not exists 'fallback_personal';
