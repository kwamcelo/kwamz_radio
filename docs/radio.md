# Radio generator

How the item2vec radio generator (`kwamz_api.generators.item2vec`, `RADIO_GENERATOR=item2vec`) makes a radio, and how radio checks compare ways of making one. Settings and defaults: [`.env.example`](../.env.example). Building the model and index: [data.md](data.md#item2vec-model). Design: [design.md](design.md).

A song radio is for finding songs like the seed, not hits: no step ranks by popularity, and the fill never uses charts.

## Overview

1. **Find the seed's query vector** with the seed finders below, recording which one in `seed_strategy`.
2. **Fetch neighbours:** the ~500 nearest playable songs minus bans and exclusions (~2,000 if those can't fill the radio). With the local index (`ITEM2VEC_INDEX_DIR`) they come from every playable model song, and only the songs a radio picks get a `songs` row. Without it, vectors come from `songs.embedding` (pgvector HNSW, needs pgvector 0.8+, filled by `item2vec publish`).
3. **Re-rank** them and keep the same artist 3 slots apart (`ITEM2VEC_ARTIST_SPACING`).
4. **Fill:** if the radio is short, the dummy generator (without its chart sources) fills the rest, spaced out by artist like the item2vec picks (it's asked for 3× the missing songs so its seed-artist songs can be mixed in). Not when the label filter runs, and never in a radio check.

`model_version` is `<item2vec model>+hw2`, with suffixes for the trust floor and label filter (below).

## Seed finders

`kwamz_api.generators.seeds`: with the local index, each step is a module, tried in `DEFAULT_FINDERS` order until one returns a vector. A new finder is a new module plus one line in that list.

| Order | Finder | `seed_strategy` / notes |
|---|---|---|
| 1 | `known.in_index` | The seed itself, by MBID, Apple ID or ISRC (an Apple-only seed gets the model's MBID saved on its row). Marked `@finds_seed_itself`. |
| 2 | `by_name.in_index` | The seed by title + artist, compared as the song resolver does; the most-listened match wins (e.g. a recording without an ISRC). Marked `@finds_seed_itself`. |
| 3 | `personal.playlist_stand_in` | `fallback_personal`: owner only, see [Personal playlists](#personal-playlists-owner-only). |
| 4 | `release.same_release` | `fallback_release`: see [Same release](#same-release). |
| 5 | `artist.same_artist` | Mean vector of the seed artist's songs. |
| 6 | `artist.similar_artists` | Mean of its similar artists' songs. |
| 7 | `artist.artists_sharing_tags` | Mean of the artists sharing the most MusicBrainz tags. |
| 8 | `genre.apple_genres` | Apple genres, as a backup to tags. |

`STAND_IN_FINDERS` are the finders left once those marked `@finds_seed_itself` are skipped.

## Same release

A seed the model doesn't know can stand in with the mean of the model songs on its own release (`fallback_release`), with the local index and Apple Music.

- The release and its songs come from Apple. A radio waits at most `ITEM2VEC_APPLE_RELEASE_BUDGET_S` (2 s; 0 turns it off); radio checks wait up to 5 s.
- Release songs are found by Apple ID, ISRC or title + artist. Never the seed or a version of it (a track whose title differs only after " (", " [" or " - ": vocal and instrumental, remixes, sped up, edits), and never a compilation. At least 2 songs are needed.
- Cached in `data/item2vec-index/apple-release-<storefront>.sqlite`: releases for good, none-found for 30 days, errors not at all. A known seed or a cached release costs no wait.

## Apple search at radio time

With the local index and Apple Music, of the 40 nearest songs the index has no Apple ID for (`ITEM2VEC_APPLE_SEARCH_NEIGHBOURS`, 0 turns it off), those closer to the seed than the playable candidate at 2 × the radio length are searched on Apple by artist + title.

- Match rule (the song resolver's): title and artist match once normalised, length within ±3 s, ambiguous results skipped. A credit with several artists that finds nothing is retried with its first artist. Matches become candidates like ISRC matches.
- A radio with enough close playable songs asks nothing. Each radio waits at most `ITEM2VEC_APPLE_SEARCH_BUDGET_S` (3 s), once; later answers finish in the background. Radio checks wait up to 15 s so every method sees the same answers.
- Cached in `data/item2vec-index/apple-search-<storefront>.sqlite`: matches for good, misses for 30 days, errors not at all.
- After a 429 from Apple, nothing new is asked for 30 s, by Apple search or the release lookup.
- The waits add up: a radio for a seed outside the model waits at most 2 + 3 = 5 s for Apple (a radio check 5 + 15 = 20 s per method).
- Costs ~1.1 GB more RAM and a few seconds more at startup (the unmatched songs' vectors, in float16).

## Re-ranker

Score = `SIMILARITY_WEIGHT × similarity` + `AFFINITY_WEIGHT × artist affinity` + `DISCOVERY_WEIGHT × similarity × novelty`, set with `ITEM2VEC_*` variables.

- **Artist affinity** = (positive − bans) / (positive + bans + 1) for that artist, where positive = likes + `LIBRARY_ADD_WEIGHT` (default 2) × songs the user added to Apple Music (+ `ITEM2VEC_REPLAYS_WEIGHT` × replayed songs for the owner, when [replays](#replays-count-as-likes-owner-only) are on).
- **Novelty** = 1 for the least-played candidate down to 0 for the most played (log scale, from `listen_count`). Multiplying by similarity means only songs that fit get the bonus. `ITEM2VEC_DISCOVERY_WEIGHT=0` turns it off; raise it (e.g. 0.2–0.3) to surface more small artists.

## Trust floor

With `ITEM2VEC_DISCOVERY_MIN_LISTENERS=10`, only songs at least 10 distinct ListenBrainz users played get the discovery bonus (from the index's `listeners.parquet`): a song with fewer, or an unknown count, can look obscure from one person's habits. They can still be picked on similarity. Default 0: off.

- `model_version` then ends `+hw2-floor10` (`+hw2-floor10+labels` with the label filter too).
- Without listener counts (no local index, or no current `listeners.parquet`) no song gets the bonus: the API logs a warning and `model_version` ends `+hw2-floor10-nodata`.
- The radio method `baseline_floor10` has it on, to compare with `baseline`.

## Label filter

`kwamz_api.generators.labels`: item2vec neighbours can drift across genres, so a radio can drop candidates whose artist's MusicBrainz genre tags don't fit the seed artist's. Tag file: [data.md](data.md#musicbrainz-genre-tags).

- **Rule:** only genre tags count, minus the broad ones (`lookups.GENERIC_TAGS`: hip hop, pop, electronic, rock, dance); a tag ending in another genre ("deep house") also counts half as that genre ("house"). A candidate is kept when the cosine between its artist's tag votes and the seed artist's is at least `ITEM2VEC_LABELS_MIN_SIMILARITY` (0.15).
- Candidates whose artist has no tags are kept (most small artists have none). A seed artist without tags filters nothing.
- The seed artist is its MBID, else, when the model knows the seed (local index, even for a forced stand-in), the artist on its own index row, else the one the database has for its name; only when neither gives one, the one MusicBrainz artist with exactly that name (a collaboration credit like "A & B" matches none).
- Songs without an Apple ID are filtered before Apple search, so no lookups are spent on them.
- **Where it's on:** the `*_labels` radio methods, and normal radios only with `ITEM2VEC_LABELS=true` (off by default). It needs `ITEM2VEC_LABELS_PATH`; without it (or if the file is missing) nothing is filtered, with a warning.
- **Discogs backup** (optional, `ITEM2VEC_LABELS_DISCOGS_PATH`; file: [data.md](data.md#discogs-styles)): an artist without MusicBrainz genre tags (or only generic ones) falls back to its Discogs styles. Each artist's labels come from one source; Discogs never overrides or mixes with MusicBrainz.
  - A style's weight is how many of the artist's records have it. Broad styles are dropped (`kwamz_core.discogs.BROAD_STYLES`: Electro, Synth-pop, Pop Rap, Soundtrack, …).
  - An artist needs at least `ITEM2VEC_LABELS_DISCOGS_MIN_RECORDS` (2) records with a style that isn't broad.
  - The sources use different words ("uk drill" vs "Drill"), so a candidate labelled by the other source than the seed artist counts as untagged and is kept.
  - A seed found by name can be any MusicBrainz artist with a unique name and labels from either source.
  - With the file loaded, a filtered radio's `model_version` ends in `+labels-dc` instead of `+labels`. Unset or missing file: MusicBrainz only, as before.
- When it runs, `model_version` ends in `+labels`, the app shows the MusicBrainz credit with the radio, and a short radio stays short: no fill from the dummy.

## Version match

`kwamz_core.titles`: the model learns from what's played together, not from sound, so it can't tell which version of a song it has, and Apple previews may not be analysed. The title is the only signal:

- **Instrumental:** "instrumental" anywhere, or "inst" after a bracket or dash ("Song (Instrumental)", "song - inst", "Beat [Inst.]"; not "Instinct"). About 58k of the model's 11.3M songs.
- **Live:** "live" inside brackets or after a spaced dash ("Song (Live)", "Song (Live @ San Siro 2025)", "Song (Apple Music Live)", "Song - Live at Wembley"; not "Live and Let Die"). About 115k songs.

With the match on:

- An instrumental seed gets only instrumentals: neighbours (and Apple search's lookups) come only from those songs, closest first. Any other seed gets none.
- A live seed may get live versions and studio songs alike. Any other seed gets no live versions.
- **Where it's on:** the `baseline_versions` radio method, and normal radios only with `ITEM2VEC_VERSIONS=true` (off by default).
- When it runs, `model_version` ends in `+versions`, and a short radio stays short: no fill from the dummy.

## Personal playlists (owner only)

A seed the model doesn't know (e.g. a song not in MusicBrainz) can stand in with the songs the owner has put in playlists with it (`fallback_personal`), before the artist fallbacks. The playlists come from the owner's Apple Music export and stay on the owner's machine: never in Supabase, R2 or the shared model, and nothing is looked up online.

```bash
uv run python -m kwamz_pipeline.personal playlists "<export>/Apple_Media_Services/Apple Music Activity" --out data/personal
```

- Reads `Apple Music Library Playlists.json(.zip)` and `Apple Music Library Tracks.json(.zip)`, keeps only playlists the owner made, and writes `data/personal/playlists.json` (git-ignored): Apple song IDs and playlist numbers, no names. Rerun after a new export.
- Library copies of one song (same normalised title and artist, lengths within 3 s, e.g. a single and its album version) share their playlists.
- API settings: `ITEM2VEC_PERSONAL_DIR=data/personal`, `ITEM2VEC_PERSONAL_OWNER=<your users.id>` (with `ITEM2VEC_INDEX_DIR`). Other users' radios never use it.
- The stand-in is the weighted mean of the model songs sharing the most playlists with the seed (at most `ITEM2VEC_PERSONAL_GROUP`, default 25; each shared playlist counts 1 / log2(1 + its size)). Songs tied at the cut are left out together, or all taken when nothing ranks above them.
- It needs at least 3 such songs. If the seed artist has at least 3 songs in the model and the stand-in's cosine to their mean is below `ITEM2VEC_PERSONAL_MIN_ARTIST_SIMILARITY` (0.5), the next finder takes over.

## Replays count as likes (owner only)

Songs the owner plays to the end again and again count as songs they like: each counts as half a like (`ITEM2VEC_REPLAYS_WEIGHT`, default 0.5) for its artist's affinity in the [re-ranker](#re-ranker). Only the artist's affinity changes; the songs themselves get no boost of their own (radio is for discovery). Listening sessions and skips are not used. Like the playlists, it stays on the owner's machine.

```bash
uv run python -m kwamz_pipeline.personal replays "<export>/Apple_Media_Services/Apple Music Activity" --out data/personal
```

- Reads `Apple Music - Play History Daily Tracks.csv(.zip)` (one row per song and day, with the song's Apple Music ID and how that day's play ended; the Play Activity CSV has no song IDs or, in recent exports, artists).
- Writes `data/personal/replays.json` (git-ignored): each song played to the end (Apple's natural end of track) on at least 5 different days (`--min-days`), with its title and artist as the export spells them, its Apple IDs (played as, plus library tracks with the same normalised title and artist, so a single and its album version count together) and its counts. Counting days, not plays, means a song looped all afternoon counts once.
- The API finds each song in the model by Apple ID, else by title and artist, and adds half a like to the model's artist for it, and to each name in that credit ("A feat. B" counts for A's and B's own songs too, once per song). Songs the model doesn't know are left out. The songs are found on the owner's first radio (about 10 s, once per process), not at startup.
- Needs `ITEM2VEC_INDEX_DIR`, `ITEM2VEC_PERSONAL_DIR` and `ITEM2VEC_PERSONAL_OWNER`. A missing or unreadable replays file is skipped with a warning.
- Off for normal radios unless `ITEM2VEC_REPLAYS=true`; the `baseline_replays` method has it on, for the owner's checks only. It never leaks into the other check methods (see "Radio methods").
- When it counts, `model_version` ends in `+replays` (after `+labels`).

## Banned songs in saved radios

Bans never reorder or steer a radio. A song banned while its radio is open stays in the list (only left out of the queue).

- When the radio is opened again (`GET /radios/{id}`), each banned song is replaced **at its own position** by the generator's best unused song for the same seed, and saved.
- Never used as a replacement: the seed, a banned song, or any song in the radio's "keep going" tree (the radios it continues and all their continuations).
- No artist spacing (an artist's songs can differ wildly); the generator is asked for bans + 10 songs.
- The seed at the top stays even if banned. A ban with no replacement is dropped, leaving a gap in positions.
- If the generator fails or isn't configured, banned songs are only hidden and replaced on a later open. `model_version` and `seed_strategy` stay as they were; `GET /radios` shows radios as saved.
- Radios are otherwise frozen (the `radio_tracks` trigger in `supabase/migrations/0001_schema.sql` forbids updates), so a replacement deletes the row and inserts a new one.

## Radio methods

`kwamz_api.generators.methods`: the ways of making a radio that a radio check compares, blind. A new method is a new module plus one line in `_all()`. A method never tops a short radio up.

Every method sets its own switches (`check_settings`): the label filter, replays, the version match and the discovery floor are off unless the method is about that switch, whatever `ITEM2VEC_LABELS`, `ITEM2VEC_REPLAYS`, `ITEM2VEC_VERSIONS` or `ITEM2VEC_DISCOVERY_MIN_LISTENERS` say for normal radios. So `baseline` is always the radio without them, and a tester's two radios always differ only by labels.

**Normal radios like a method:** `RADIO_GENERATOR=stand_in_labels` makes every normal radio the way the `stand_in_labels` method does (the seed through the stand-in finders, never the owner's playlists; label filter on; needs `ITEM2VEC_INDEX_DIR`). Other settings come from the environment as usual, and the usual fill still runs when no stand-in is found at all (a filtered radio stays short).

| Method | What |
|---|---|
| `baseline` | item2vec neighbours of the seed, re-ranked; no labels, trust floor as configured. |
| `stand_in` | Forced stand-in: release → same artist → similar artists → tags → Apple genres. |
| `stand_in_personal` | Forced stand-in: the owner's playlists first, then as `stand_in`. Owner only. |
| `baseline_labels`, `stand_in_labels`, `stand_in_personal_labels` | The above with the label filter on. Need `ITEM2VEC_LABELS_PATH`, whatever `ITEM2VEC_LABELS` says. |
| `baseline_floor10` | `baseline` with the trust floor at 10 listeners. Needs a current `listeners.parquet`. |
| `baseline_replays` | `baseline` with [replays](#replays-count-as-likes-owner-only) on. Owner only; needs the local index and `replays.json`. |
| `similar_artists` | `baseline`, but only songs by the seed artist's similar artists (ListenBrainz's `similar_artists` merged with Apple's list, matched to the model through their top songs' Apple IDs; the seed's own artist left out), closest to the seed first. Short radios stay short. Needs the local index. |
| `baseline_versions` | `baseline` with the version match on: instrumentals only for instrumental seeds (and only instrumentals), live versions only for live seeds (see "Version match"). Short radios stay short. |
| `old_dummy` | The pre-item2vec radio (`dummy-v1`): the seed artist's songs, then similar artists' Apple top songs, then charts. Only to compare against. |

- A **forced stand-in** (`forced_stand_in`) skips the finders marked `@finds_seed_itself`, so even a seed the model knows gets a stand-in, never built from any index row that is the seed (same MBID, Apple ID or ISRC, or a copy by title and artist). Needs the local index; `stand_in_personal` also needs `ITEM2VEC_PERSONAL_*`.
- A forced radio's check entry has `stand_in_closeness`: the cosine of the stand-in to the seed's real vector (null when the model doesn't know the seed), and a null `seed_strategy` if no stand-in was found. For a seed the model doesn't know, baseline and stand-in radios are built the same way, so they look alike.
- Forced radios are made first, so a baseline radio linking MBIDs onto the seed's row can't change them, and closeness is taken from the vector the radio actually started from.
- A method a check can't build (missing index, tag file, playlists, listener counts, replays file) or that doesn't apply to the user is left out.

## Radio checks

Dev only: with `DEV_TOOLS=1` on the API (never on a shared server), the app's search screen shows "Radio check (dev)" in development builds.

- Pick a seed; it makes one radio per method of 20 new songs, not counting the seed (a real radio is the seed + 19 new; a "keep going" radio is 20 new), shown blind as "Radio 1", "Radio 2", ... Tap a song to play it; mark it similar to the seed or not (a song in several radios is voted on once). Short radios show how many songs they found.
- Each check is saved as `data/radio-checks/<id>.json` (`RADIO_CHECKS_DIR`; git-ignored) with which method made which radio, the songs and the votes. Nothing in a check counts as a like, a ban or a play. Every method gets the same Apple search answers.

**Tester checks** let someone else score on the owner's phone: "Tester" on the radio-check screen, then the test-mode notice, a consent text (decline: nothing saved), and their first and last name.

- The name is saved only in `data/radio-checks/consent.jsonl` (one line per consent: random tester ID, name, time, SHA-256 of the consent text). Their checks carry the tester ID instead of `"owner"`, never the name.
- A tester check is always two blind radios, `baseline` and `baseline_labels`, 10 new songs each, made as the tester: none of the owner's playlists, likes or bans.
- Without `ITEM2VEC_LABELS_PATH`, tester checks are refused (409) before anything is saved.

Testers, local and owner only (folder: `RADIO_CHECKS_DIR`, or `--folder`):

```bash
uv run python -m kwamz_api.radio_check_testers list [--names]
uv run python -m kwamz_api.radio_check_testers delete [--yes]       # asks for the name
uv run python -m kwamz_api.radio_check_testers delete --id <tester id> [--yes]
```

- `list`: each tester ID, its consent time and number of checks. Names only with `--names`.
- `delete` removes a tester who withdraws: every consent with that name (case, extra spaces and Unicode forms don't matter, so someone who consented twice loses both IDs) and their check files. It asks for the name, so it stays out of shell history (`--first`/`--last` also work). Testers have no database rows: their radios are never saved.
- It lists the matching IDs and asks first (two people can share a name), unless `--yes`. No match: exits 1. A damaged consent line holding the name goes too; other damaged lines are kept and counted.
- `delete --id` removes one tester ID's checks, e.g. those `list` shows as "(no consent on file)" (a vote can rewrite a check after its consent is gone). Never `owner`.
- `consent.jsonl` is rewritten last, through a new file and a rename, under the lock the API takes to add a consent. Safest with the API stopped.

## Radio check report

Read-only, local:

```bash
uv run python -m kwamz_api.radio_check_report [--folder data/radio-checks] [--tester owner|testers|<id>|all] [--json]
```

- A radio's score is the number of its songs voted similar (a song in several radios counts for each); a short radio scores out of the songs it showed, and its shortfall is listed.
- Prints, as plain tables (or JSON): each seed × method's yes / judged / shown, short by, unjudged, `seed_strategy` and stand-in closeness, one line per check (by date) plus an "all" line for seeds checked more than once; each method's totals and how many seeds it covers; and pairs (labels off vs on, `baseline` vs `baseline_floor10`, `baseline` vs each stand-in), counting songs in both radios, only in one, and the yes votes on each, within each check.
- Missing radios and unvoted songs are fine. There's no pass mark.
- `--tester` defaults to `owner` (testers vote on 10 songs per radio, so they're kept apart unless asked). It never reads `consent.jsonl`, so it never shows tester names.
