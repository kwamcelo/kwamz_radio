-- Discovery radio 4-3: a seed outside the model can stand in for itself with the songs
-- on its own release that the model knows (kwamz_api.generators.seeds.release).

alter type seed_strategy add value if not exists 'fallback_release';
