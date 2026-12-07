# kwamz_radio

Radio-style playlists from a single seed song, powered by a recommendation model trained on public listening data, personal listening history, and in-app behaviour.

- Design: [docs/design.md](docs/design.md)
- Tickets: [docs/tickets/README.md](docs/tickets/README.md) (mirrored as GitHub issues)

## Layout

| Path | What |
|---|---|
| `app/` | Expo (React Native + TypeScript) mobile app |
| `api/` | FastAPI backend (`kwamz_api`) |
| `ml/` | Model training and evaluation (`kwamz_ml`) |
| `pipeline/` | Data import and song matching (`kwamz_pipeline`) |
| `core/` | Shared Python code (`kwamz_core`) |
| `supabase/migrations/` | SQL migrations |

## Prerequisites

- Node 22+ and pnpm (`corepack enable`; the version is pinned in `package.json`)
- [uv](https://docs.astral.sh/uv/) for Python
- Docker (Docker Desktop or OrbStack)

## Setup

```bash
cp .env.example .env   # then fill in your values
pnpm install
uv sync
docker compose up -d   # Postgres 16 + pgvector on localhost:54322
```

Migrations in `supabase/migrations/` run automatically the first time the database volume is created, after `supabase/local/` (a local-only stand-in for Supabase's `auth` schema and roles; never applied to real Supabase). After adding a migration, recreate the volume: `docker compose down -v && docker compose up -d`.

Schema tests (`supabase/tests/`) create and drop their own throwaway database on that server, so they always test the migrations from scratch. They're skipped if no database is running (and fail in CI).

## Run

```bash
uv run uvicorn kwamz_api.main:app --reload   # API on http://localhost:8000
pnpm --filter @kwamz-radio/app start         # Expo dev server
```

### On an iPhone

The app needs a development build (MusicKit and the sign-in sheets are native code, so Expo Go won't work). Needs Xcode, CocoaPods, and the phone in Developer Mode.

1. `cp app/.env.example app/.env.local` and fill it in. `EXPO_PUBLIC_API_URL` is your Mac's LAN address (`ipconfig getifaddr en0`), not `localhost`.
2. Run the API against the real Supabase database, reachable from the phone. Real sign-ins create users in Supabase's `auth.users`, which the local database doesn't have:
   ```bash
   set -a; . ./.env; set +a
   DATABASE_URL="$SUPABASE_DB_URL" uv run uvicorn kwamz_api.main:app --host 0.0.0.0 --reload
   ```
3. Plug in the phone and build: `cd app && npx expo run:ios --device`. Later JS changes reload live; rebuild only after native changes (`modules/`, `app.json`, `app.config.ts`, new native packages).

If the phone can't reach the Mac (some campus Wi-Fi blocks device-to-device traffic), put both on a phone hotspot.

Supabase dashboard settings sign-in depends on:
- Apple provider → Client IDs includes the bundle ID `kwamz.radio`.
- Google provider → Client IDs lists the web client ID first, then the iOS client ID; "Skip nonce check" on (the iOS Google SDK adds a nonce Supabase can't see).

## Song resolver

`kwamz_core.resolver` turns artist + title (+ optional duration) into a `songs` row: ListenBrainz metadata lookup → recording MBID → MusicBrainz ISRCs → Apple catalog by ISRC, falling back to Apple text search checked against the duration (±3 s). It's shared by the pipeline, ml and the API, and never calls Spotify.

```python
import psycopg
from kwamz_core.apple import AppleMusicClient, DeveloperTokenProvider
from kwamz_core.resolver import SongResolver, match_report

apple = AppleMusicClient(DeveloperTokenProvider(team_id, key_id, private_key), storefront="ca")
with psycopg.connect(database_url) as conn:
    resolver = SongResolver(conn, apple)
    result = resolver.resolve("Artist", "Title", duration_ms=214000)
    result.song, result.method, result.reason  # song is None when nothing matched
    conn.commit()  # the resolver never commits

print(match_report(results).summary())  # "18,432 plays, 87% matched"
```

- `method`: `isrc` (MBID + ISRC + Apple ID), `apple_search` (Apple ID from text search; MBID too when ListenBrainz knew it) or `mbid_only` (not on Apple). Total misses go to `unmatched_songs` with a reason (`not_found`, `ambiguous_apple_match`, `duration_mismatch`).
- Every lookup is cached in `lookup_cache` (hits kept, misses retried after 30 days). MusicBrainz is held to 1 request/s; ListenBrainz/MusicBrainz get a generic User-Agent.
- Existing rows are filled in, never replaced: an Apple-ID-only row from in-app search gains its MBID. See `upsert_resolved_song` for the merge rules.
- Service outages raise (`MetadataUnavailable`, `AppleMusicUnavailable`) instead of being logged as misses.
## ListenBrainz ingestion

`kwamz_pipeline.listenbrainz` turns ListenBrainz's listening history (CC0) into listening sessions for item2vec, and fills `artists` / `similar_artists` for the seed fallbacks.

**Use the spark dump.** Each full dump on the mirror has two archives with the same listens:
- `listenbrainz-listens-dump-*.tar.zst` (JSON lines) only holds what clients submitted: artist and title text and an internal `recording_msid`. Almost no line has a recording MBID (about 1 in 100 in dump 2789), so it can't build sessions.
- `listenbrainz-spark-dump-*.tar` holds the same listens already mapped to MBIDs by ListenBrainz (about 90–97% mapped). It's an uncompressed tar of Parquet files `N.parquet` that together are one stream sorted by listen time, cut into pieces of about 180 MB (~2 million listens, days to weeks each; about 1,500 pieces).

`spark` processes that archive **a piece at a time, newest first**, straight from the mirror:
1. **Map** the archive once: one small range request per member header (tens of minutes; saved as it goes and resumed after a failure).
2. **Fetch** one piece with range requests (4 parallel connections, `--connections`), and delete it once processed. The ~263 GB archive never sits on disk.
3. **Check** before trusting it: the columns and types must match, a piece with 10,000+ listens must have at least half of them mapped (`--min-mapped`), it must be sorted by time and end before the newer piece starts. Otherwise the run stops (exit code 3) without marking anything done.
4. **Filter:** keep listens with a recording MBID inside `[--start, --end)` (default: 2002 up to today).
5. **Sessionise per user:** drop exact duplicates (same user, time and recording); a gap of more than 30 min starts a new session; drop sessions with fewer than 3 tracks. Each user's first session in a piece that could continue in the older piece is held back (`carry/`) and joined to it, so sessions spanning two pieces stay whole.
6. **Write** under `data/listenbrainz/spark/` (all of it stays on this Mac; see step 9 for R2):
   - `sessions/year=YYYY/month=MM/part-NNNNN.parquet` with `user_hash, session_id, ts, recording_mbid, artist_mbid`, by the month each session starts. `user_hash` is a keyed HMAC of `id:<ListenBrainz user id>`, so no user ids are written. `session_id` is deterministic. About 43 MB per piece.
   - `counts/…` per-piece listen counts (local only, ~25 MB a piece: inputs to the totals), and `pieces/NNNNN.json` (that piece's stats), written last: it marks the piece done.
7. **Resume:** rerunning continues with the next piece. A run stays on the dump it started with (`dump.json`), because another dump cuts its pieces differently; the mirror keeps only the two newest full dumps (about 4 weeks), and if the run's dump disappears first, `spark` stops and says so.
8. **Totals:** when every piece is done, `spark` writes `recording_counts.parquet`, `artist_counts.parquet` and `report.json`. `spark-finalize` writes them early, from the pieces done so far, e.g. to train B2 on recent years while older ones download.
9. **Compact copy for R2:** then `spark` builds `compact/` from the sessions and uploads it to `listenbrainz/compact/`. The full sessions (~65 GB) would cost money on R2; the compact copy fits in its free 10 GB:
   - `recordings.parquet`: `id, recording_mbid, artist_mbid, listens`, one row per song, id 0 the most listened.
   - `sessions/year=YYYY/month=MM/part-NNNNN.parquet`: `user, start, tracks`, one row per session, `tracks` the song ids in play order. Users are plain numbers (no hash).
   - Left out: each listen's own time, and a per-listen artist (a song keeps the first artist it was credited to).
   - It is checked to hold every listen and session of the pieces done, and is never uploaded over 9.5 GB. `spark-compact --no-upload` builds it early to look at; without `--no-upload` it only uploads once every piece is done.

```bash
set -a; . ./.env; set +a                  # R2_*, LISTENBRAINZ_USER_HASH_KEY, DATABASE_URL
uv run python -m kwamz_pipeline.listenbrainz spark                     # newest full dump, every piece
uv run python -m kwamz_pipeline.listenbrainz spark-finalize            # totals from the pieces done
uv run python -m kwamz_pipeline.listenbrainz spark-compact --no-upload # compact copy of the pieces done
DATABASE_URL="$SUPABASE_DB_URL" uv run python -m kwamz_pipeline.listenbrainz artists \
  data/listenbrainz/spark/artist_counts.parquet --top 50000
```

- `spark --pieces N` stops after N pieces; `--no-upload` skips uploading the compact copy; `--url` takes an exact spark archive.
- `artists` fetches MusicBrainz tags (most-voted first, into `artists.mb_tags`) and ListenBrainz Labs similar artists (into `similar_artists`) for the most-listened artists. Each API is called at most once a second, so the default 50,000 artists take about a day (run it overnight). Artists already fetched are skipped, so an interrupted run can just be restarted (`--refresh` refetches everything).
- The older `download` + `sessions` commands still work on a JSON listens dump, but only keep the few client-submitted MBIDs. `sessions` now refuses to upload or delete the dump when under half of its lines were kept (`--min-kept`), and stops after the first million lines if none is usable.

**What the owner does for the real run** (not automated, nothing downloads in CI):
- Set `LISTENBRAINZ_USER_HASH_KEY` once (see `.env.example`) and keep it. Changing it changes every `user_hash` and `session_id`.
- Create the R2 bucket (`R2_BUCKET`) and an API token with write access to it.
- Free disk for the output only: about 100 GB for sessions and counts (one piece is downloaded at a time). Keep it: it is the only full copy once the dump leaves the mirror (an external-drive backup is worth it). R2 holds only the compact copy.
- Record the output size from `report.json` (`output_bytes`) in the B1 PR.

## item2vec

`kwamz_ml.item2vec` learns a 64-d vector per recording MBID from listening sessions (gensim Word2Vec, skip-gram: songs played in the same session end up close together), and `RADIO_GENERATOR=item2vec` builds radios from it. The dummy generator stays the default.

```bash
set -a; . ./.env; set +a
uv run python -m kwamz_ml.item2vec train data/listenbrainz/spark \
  --start 2023-01-01 --end 2026-01-01          # saves data/models/item2vec/item2vec-<today>/
uv run python -m kwamz_ml.item2vec publish data/models/item2vec/<version>   # writes to DATABASE_URL
```

- **Training input:** one or more B1 output folders (or their `sessions/` folders); anything written with the same columns and layout (e.g. imported exports) can be added as another argument. Files are read one at a time and re-read every epoch, so memory is the model plus one file. `--start/--end` keep sessions that *start* in that period (whole month partitions outside it are skipped).
- **`--min-count`** (default 2): songs heard fewer times get no vector and can never be recommended. It is low on purpose so small artists' songs make it in. On the full dump the vocabulary can get large (roughly 1 KB of RAM per song); `--max-vocab N` caps it by raising the effective min-count instead of running out of memory. Other knobs: `--window`, `--epochs`, `--negative`, `--sample`, `--ns-exponent`, `--workers`, `--seed`.
- **Model folders** (`vectors.kv` + `meta.json`) are never overwritten, so every version is kept. `train --publish` publishes straight away.
- **Publish** clears every `songs.embedding`, writes the new vectors (and `songs.listen_count`) for MBIDs that already exist in `songs`, registers the version in `model_versions` and makes it the active `item2vec` model, all in one transaction. It prints the coverage. Publishing an older folder again is a rollback; publishing the current one again fills in songs resolved since.

**Coverage** (run it before publishing, or vectors have nowhere to go): a vector only reaches radios when its MBID has a playable `songs` row, and C1 only creates rows for songs someone searched. `resolve` fills `songs` from the most-listened recordings:

```bash
set -a; . ./.env; set +a                   # DATABASE_URL, APPLE_* (as for the API)
uv run python -m kwamz_ml.item2vec resolve --counts data/listenbrainz/spark/recording_counts.parquet
uv run python -m kwamz_ml.item2vec coverage --model data/models/item2vec/<version>
```

- Ranks recordings by `--counts` (B1's `recording_counts.parquet`, available as soon as B1 is done) or `--model` (a trained model's vocabulary counts) and takes the top `--top` (default 200,000).
- First links Apple-ID-only rows (in-app search, the dummy) to their recording through their ISRC (MusicBrainz ISRC lookup; when several recordings share it, the most-listened one wins). `--no-reverse` skips this.
- Then resolves each recording with C1's resolver (`SongResolver.resolve_mbid`): MusicBrainz → ISRCs → Apple, else Apple text search on MusicBrainz's artist + title, checked against the length. Not on Apple → an MBID-only row (unplayable, but counted).
- **Resumable:** MBIDs already in `songs` or answered from `lookup_cache` (misses are retried after 30 days) are skipped, and progress commits every `--batch` (50) recordings. Ctrl-C loses at most one batch; a MusicBrainz/Apple outage stops the run after committing what's done. Rerun the same command to continue.
- **Runtime:** MusicBrainz allows 1 request/s, plus an Apple lookup per recording: about 1.2–1.5 s each, so roughly 3 days for 200,000. Run it in `tmux` or overnight, several times.
- Prints progress per batch and, at the end, the coverage: the share of recordings (and of listens) with a playable `songs` row. `coverage` prints it on its own. Publishing afterwards (or again) writes vectors for the newly covered songs, including MBIDs MusicBrainz has merged into another.

**Local song index** (the default way to serve a model): Supabase's free tier can't hold millions of vectors or song rows, so the API can search every model song on disk instead. Building it matches the whole vocabulary to Apple Music by ISRC, which needs the MusicBrainz core dump (CC0, ~7.3 GB; the newest folder named in [`LATEST`](https://data.metabrainz.org/pub/musicbrainz/data/fullexport/LATEST)):

```bash
mkdir -p data/musicbrainz/<dump> && cd data/musicbrainz/<dump>
curl -O https://data.metabrainz.org/pub/musicbrainz/data/fullexport/<dump>/mbdump.tar.bz2
cd -
uv run python -m kwamz_pipeline.musicbrainz extract data/musicbrainz/<dump>/mbdump.tar.bz2
set -a; . ./.env; set +a                   # APPLE_* (as for the API)
uv run python -m kwamz_ml.item2vec index data/models/item2vec/<version> \
  --musicbrainz data/musicbrainz/<dump>    # writes data/item2vec-index/<version>/
```

- **`extract`** (~20 min, mostly bzip2) keeps only `recordings.parquet` (title, artist credit, first artist MBID, length), `isrcs.parquet` and `redirects.parquet` (merged MBIDs, which ListenBrainz listens can still carry) next to the archive.
- **`index`** finds each model song's current MBID and ISRCs, then asks Apple for 25 ISRCs per request (`--workers` in parallel, default 6; Apple starts refusing around 16). Of the Apple songs an ISRC returns, the one closest to the recording's length is kept. Answers are cached in `data/item2vec-index/apple-isrc-<storefront>.sqlite`: an interrupted run resumes, and indexing a new model only asks about new ISRCs. Songs without an ISRC or not on Apple stay in the index (as seeds and for fallbacks); radios only offer them when Apple search finds them (below).
- The folder holds `vectors.npy` (the model's vectors, ~3 GB for 11 M songs), `items.parquet`, `isrcs.parquet`, `names.parquet` (a hash of each normalised title, to find seeds by title + artist) and `index.json` (counts, coverage). An index built before `names.parquet` existed gets it with `uv run python -m kwamz_ml.item2vec names data/item2vec-index/<version>` (reads `items.parquet` only, no Apple or MusicBrainz); without it, seeds just aren't found by name. `listeners.parquet` (how many distinct ListenBrainz users played each song, for the trust floor below) is added with `uv run python -m kwamz_ml.item2vec listeners data/item2vec-index/<version>` (reads the 6.6 GB compact sessions in `data/listenbrainz/spark/compact` and writes ~8 MB; ~11 min and ~5.5 GB of RAM for the whole dump; on the way it writes several GB of temporary bucket files to the system temp folder, or `--work <folder>`, deleted when done). Counts are per model key, like listens: a merged recording and its successor each keep their own. **Rerun `listeners` after every `item2vec index`**: a `listeners.parquet` made for another model or song count is ignored with a warning. Point the API at it with `ITEM2VEC_INDEX_DIR=data/item2vec-index/<version>`; it loads once at startup (a few seconds, ~1.5 GB of RAM for the playable songs' unit vectors). No `publish` is needed: `model_version` is the index's model.

**The generator** (`kwamz_api.generators.item2vec`): takes the seed's vector, or when it has none, for the owner a stand-in from their own playlists (see "Personal playlists"), then (anyone, with the local index and Apple Music) the mean of the model songs on the seed's own release ("fallback_release": the release and its songs come from Apple, waiting at most 2 s per radio, `ITEM2VEC_APPLE_RELEASE_BUDGET_S`, 0 turns it off, and in radio checks up to 5 s; its songs are found by Apple ID, ISRC or title + artist, never the seed or a version of it (any track whose title differs only after " (", " [" or " - ": vocal and instrumental, remixes, sped up, edits) and never a compilation, at least 2 needed; cached in `data/item2vec-index/apple-release-<storefront>.sqlite`, releases for good, none for 30 days, errors not at all), then the mean vector of the seed artist's songs → of its similar artists' songs → of the artists sharing the most MusicBrainz tags (Apple genres as backup), and records which in `seed_strategy`. None of these rank by popularity, and the fill never uses charts: a song radio is for finding songs like the seed, not hits. With the local index, the seed is found by its MBID, Apple ID or ISRC (an Apple-only seed gets the model's MBID saved on its row), else by title + artist as the song resolver compares them (the most-listened match wins; e.g. a recording without an ISRC), neighbours come from every playable model song, and only the songs a radio picks get a `songs` row. **Apple search at radio time:** when Apple Music is set up, of the 40 nearest songs the index has no Apple ID for (`ITEM2VEC_APPLE_SEARCH_NEIGHBOURS`, 0 turns it off), those closer to the seed than the playable candidate at 2 × the radio length are searched on Apple by artist + title with C1's rule (title and artist match once normalised, length within ±3 s, ambiguous skipped; a credit with several artists that finds nothing is tried with its first artist). Matches become candidates like ISRC matches. A radio with enough close playable songs asks nothing. Each radio waits at most 3 s for answers, once (`ITEM2VEC_APPLE_SEARCH_BUDGET_S`); later answers finish in the background, and radio checks wait up to 15 s so every method sees the same answers. Answers are cached in `data/item2vec-index/apple-search-<storefront>.sqlite` (matches for good, misses for 30 days, errors not at all). After a 429 from Apple nothing new is asked for 30 s, by Apple search or the release lookup. The two waits add up: a radio for a seed outside the model waits at most 2 + 3 = 5 s for Apple (a radio check 5 + 15 = 20 s per method); a known seed or a cached release costs no release wait. It costs ~1.1 GB more RAM and a few seconds more at startup (the unmatched songs' vectors, in float16). Without it, vectors come from `songs.embedding` (pgvector HNSW, needs pgvector 0.8+, filled by `publish`). It fetches the ~500 nearest playable songs minus bans and exclusions (~2,000 if those can't fill the radio), re-ranks them and keeps artists 3 slots apart. If that leaves the radio short, the dummy (without its chart sources) fills the rest, spaced out by artist like the item2vec picks (the dummy is asked for 3× the missing songs so its seed-artist songs can be mixed in instead of stacked at the end). `model_version` is `<item2vec model>+hw2`.

**Banned songs in saved radios:** bans never reorder or steer a radio. A song banned while its radio is open stays in the list (it's only left out of the queue). When the radio is opened again (`GET /radios/{id}`), each of its songs the user has banned is replaced at the same position by a new song from the generator for the same seed: never the seed, a banned song, or a song in any radio of its "keep going" tree (the radios it continues, back to the first, and every continuation of those, siblings included). The replacement is saved, so the radio stays that way. A ban with no replacement is dropped, which leaves a gap in the positions (positions stay stable for events). The seed at the top of a radio stays even if banned: the user chose it. Banned positions are filled top to bottom with the generator's songs in its own order (the best fit for the seed first), with no artist spacing (an artist's songs can differ wildly); the generator is asked for 10 more songs than bans, as a margin for songs that can't be used. Replacements may come from a newer model than the rest of the radio; the radio's `model_version` and `seed_strategy` stay as they were. If the generator fails or isn't configured, the banned songs are only hidden, and replaced on a later open. The list (`GET /radios`) shows radios as saved. This is the one exception to frozen radios: the `radio_tracks` trigger in `supabase/migrations/0001_schema.sql` ("Radios are frozen") still forbids updates, so a replacement deletes the row and inserts a new one at the same position.

**Label filter** (`kwamz_api.generators.labels`): item2vec neighbours can drift across genres, so a radio can drop candidates whose artist's MusicBrainz genre tags don't fit the seed artist's. The tags come from the MusicBrainz derived dump (CC BY-NC-SA: the app credits "Genre data from MusicBrainz" where it is used), with artist MBIDs and the genre list from the core dump:

```bash
cd data/musicbrainz/<dump>                 # the folder holding mbdump.tar.bz2
curl -O https://data.metabrainz.org/pub/musicbrainz/data/fullexport/<dump>/mbdump-derived.tar.bz2
cd -                                       # ~510 MB
uv run python -m kwamz_pipeline.musicbrainz tags data/musicbrainz/<dump>   # ~1 min
```

- **`tags`** writes `artist_tags.parquet` (~10 MB: artist MBID, name, whether no other MusicBrainz artist has that name, tag, votes, whether the tag is on MusicBrainz's genre list) next to the archives. Only the needed tables are read, near the start of each archive.
- **The rule:** only genre tags count, minus the broad ones (`lookups.GENERIC_TAGS`: hip hop, pop, electronic, rock, dance); a tag ending in another genre ("deep house") also counts half as that genre ("house"). A candidate is kept when the cosine between its artist's tag votes and the seed artist's is at least `ITEM2VEC_LABELS_MIN_SIMILARITY` (0.15). Candidates whose artist has no tags are kept (most small artists have none). A seed artist without tags filters nothing. The seed artist is its MBID, else the one the database has for its name; only when neither gives an MBID, the one MusicBrainz artist with exactly that name (a collaboration credit like "A & B" matches none). Songs without an Apple ID are filtered before Apple search, so no lookups are spent on them.
- **Where it's on:** the `baseline_labels`, `stand_in_labels` and `stand_in_personal_labels` radio methods (radio checks compare them with their unlabelled versions, blind; they need `ITEM2VEC_LABELS_PATH` to point at the tag file, and are left out of checks without it). Normal radios only with `ITEM2VEC_LABELS=true` (off by default). Set `ITEM2VEC_LABELS_PATH=data/musicbrainz/<dump>/artist_tags.parquet`; without it (or if the file is missing) nothing is filtered, with a warning. When the filter runs, `model_version` ends in `+labels`, the app shows the MusicBrainz credit with the radio, and a radio that comes up short stays short: not even normal radios are topped up from the dummy.

Two extension points keep new ideas in their own files: **seed finders** (`kwamz_api.generators.seeds`: the steps tried in order to get a seed's query vector with the local index) and **radio methods** (`kwamz_api.generators.methods`: the ways of making a radio that a radio check compares). Each is a new module plus one line in its list. A **forced stand-in** method (`forced_stand_in`) skips the finders that find the seed itself (marked `@finds_seed_itself`: by ID and by name), so even a seed the model knows gets a stand-in, never built from any index row that is the seed (same MBID, Apple ID or ISRC, or a copy by title and artist). A check has up to six methods: `baseline`, `stand_in` (same artist → similar artists → tags → Apple genres) and `stand_in_personal` (the owner's playlists first, then the same; owner only), and each of them again with the label filter on: `baseline_labels`, `stand_in_labels` and `stand_in_personal_labels` (see "Label filter"; left out without the tag file, whatever `ITEM2VEC_LABELS` says). A forced radio in a check's file also has `stand_in_closeness`: the cosine similarity of the stand-in to the seed's real vector (null when the model doesn't know the seed), and a null `seed_strategy` if it found no stand-in at all. For a seed the model doesn't know, the baseline and stand-in radios are built the same way, so they'll look alike. Forced stand-ins need the local song index (`ITEM2VEC_INDEX_DIR`), and `stand_in_personal` also the owner's playlists (`ITEM2VEC_PERSONAL_*`): without them (or for anyone but the owner), a check leaves those methods out. Forced radios are made first, so a baseline radio linking MBIDs onto the seed's row can't change them, and their closeness is taken from the vector the radio actually started from. Every method gets the same Apple search, so all radios in a check see the same answers.

**Radio checks** (dev only): with `DEV_TOOLS=1` on the API, the app's search screen shows "Radio check (dev)" in development builds. Pick a seed and it makes one radio per method of 20 new songs, not counting the seed (a real radio is 20 songs: the seed first, then 19 new; a "keep going" radio is 20 new songs), shown blind as "Radio 1", "Radio 2", ...; tap a song to play it, and mark it similar to the seed or not (a song in several radios is voted on once). Methods never top a short radio up: it shows how many songs it found. Each check is saved as `data/radio-checks/<id>.json` (git-ignored) with which method made which radio, the songs and the votes. Nothing in a check counts as a like, a ban or a play. **Tester checks** let someone else score on the owner's phone: "Tester" on the radio-check screen, then the test-mode notice, a consent text (decline: nothing saved), and their first and last name. The name is saved only in `data/radio-checks/consent.jsonl` (one line per consent: random tester ID, name, time, SHA-256 of the consent text); their checks carry the tester ID instead of `"owner"`, never the name. A tester check is always two blind radios, `baseline` and `baseline_labels`, 10 new songs each, made as the tester: none of the owner's playlists, likes or bans. Without the tag file (`ITEM2VEC_LABELS_PATH`) tester checks are refused (409) before anything is saved.

**Radio check report** (read-only, local): `uv run python -m kwamz_api.radio_check_report [--folder data/radio-checks] [--tester owner|testers|<id>|all] [--json]`. A radio's score is the number of its songs voted similar (a song in several radios counts for each); a short radio scores out of the songs it showed, and its shortfall is listed. It prints, as plain tables (or JSON with `--json`): each seed × method's yes / judged / shown, short by, unjudged, `seed_strategy` and stand-in closeness, one line per check (by date) and an "all" line when a seed was checked more than once; each method's totals over all seeds and how many seeds it covers; and pairs (labels off vs on, `baseline` vs `baseline_floor10`, `baseline` vs each stand-in), counting songs in both radios, only in one, and the yes votes on each, within each check. Missing radios and unvoted songs are fine. `--tester` defaults to `owner` (20 songs per radio; testers vote on 10, so they're kept apart unless asked). There's no pass mark. It never reads `consent.jsonl`, so it never shows tester names.

Re-ranker score = `SIMILARITY_WEIGHT × similarity` + `AFFINITY_WEIGHT × artist affinity` + `DISCOVERY_WEIGHT × similarity × novelty`, set with `ITEM2VEC_*` variables (see `.env.example`):
- **artist affinity** = (positive − bans) / (positive + bans + 1) for that artist, where positive = likes + `LIBRARY_ADD_WEIGHT` (default 2) × songs the user added to Apple Music;
- **novelty** = 1 for the least-played candidate down to 0 for the most played (log scale, from `listen_count`). Multiplying by similarity means only songs that fit get the bonus. `ITEM2VEC_DISCOVERY_WEIGHT=0` turns it off; raise it (e.g. 0.2–0.3) to surface more small artists.
- **trust floor**: with `ITEM2VEC_DISCOVERY_MIN_LISTENERS=10`, only songs at least 10 distinct ListenBrainz users played get the discovery bonus (from `listeners.parquet`; a song with fewer, or an unknown count, can look obscure from one person's habits). They can still be picked on similarity. Default 0: off. The radio method `baseline_floor10` has it on, to compare with `baseline` in a radio check (checks leave it out unless the local index has a current `listeners.parquet`); `model_version` then ends `+hw2-floor10` (`+hw2-floor10+labels` with the label filter too). Without listener counts (no local index, or no current `listeners.parquet`) no song gets the bonus: the API logs a warning and `model_version` ends `+hw2-floor10-nodata`.

### Personal playlists (owner only)

A seed the model doesn't know (e.g. a song not in MusicBrainz) can stand in for itself with the songs the owner has put in playlists with it ("fallback_personal"), before the artist fallbacks. The playlists come from the owner's Apple Music export and stay on the owner's machine: never in Supabase, R2 or the shared model, and nothing is looked up online.

```bash
uv run python -m kwamz_pipeline.personal playlists "<export>/Apple_Media_Services/Apple Music Activity" --out data/personal
```

It reads `Apple Music Library Playlists.json(.zip)` and `Apple Music Library Tracks.json(.zip)`, keeps only playlists the owner made, and writes `data/personal/playlists.json` (git-ignored): Apple song IDs and playlist numbers, no names. Library copies of one song (same normalised title and artist, lengths within 3 s, e.g. a single and its album version) share their playlists, so a seed picked as the single still finds the album version's playlists. Then set `ITEM2VEC_PERSONAL_DIR=data/personal` and `ITEM2VEC_PERSONAL_OWNER=<your users.id>` for the API (with `ITEM2VEC_INDEX_DIR`); other users' radios never use it. The stand-in is the weighted mean of the model songs sharing the most playlists with the seed (at most `ITEM2VEC_PERSONAL_GROUP`, default 25, minimum 3; each shared playlist counts 1 / log2(1 + its size)). Songs tied at the cut are never picked between: they are left out together, or all taken when nothing ranks above them (e.g. the seed is in one playlist). It needs at least 3 such songs, and if the seed artist has at least 3 songs in the model and the stand-in's cosine to their mean is below `ITEM2VEC_PERSONAL_MIN_ARTIST_SIMILARITY` (default 0.5), the next finder takes over. Rerun the import after a new export.

### Replays count as likes (owner only)

Songs the owner plays to the end again and again count as songs they like: each counts as half a like (`ITEM2VEC_REPLAYS_WEIGHT`, default 0.5) for its artist's affinity in the re-ranker. Only the artist's affinity changes; the songs themselves get no boost of their own (radio is for discovery). Listening sessions and skips are not used. Like the playlists, it stays on the owner's machine.

```bash
uv run python -m kwamz_pipeline.personal replays "<export>/Apple_Media_Services/Apple Music Activity" --out data/personal
```

It reads `Apple Music - Play History Daily Tracks.csv(.zip)` (one row per song and day, with the song's Apple Music ID and how that day's play of it ended; the Play Activity CSV has no song IDs or, in recent exports, artists) and writes `data/personal/replays.json` (git-ignored): each song played to the end (Apple's natural end of track) on at least 5 different days (`--min-days`), with its title and artist as the export spells them, its Apple IDs (played as, plus library tracks with the same normalised title and artist, so a single and its album version count together) and its counts. Counting days, not plays, means a song looped all afternoon counts once. The API finds each song in the model by Apple ID, else by title and artist, and adds half a like to the model's artist for it, and to each name in that credit ("A feat. B" counts for A's and B's own songs too, once per song); songs the model doesn't know are left out. It needs `ITEM2VEC_INDEX_DIR`, `ITEM2VEC_PERSONAL_DIR` and `ITEM2VEC_PERSONAL_OWNER`. Off for normal radios unless `ITEM2VEC_REPLAYS=true`; the `baseline_replays` radio method has it on, for the owner's checks only (left out without the replays file). Like `ITEM2VEC_LABELS`, `ITEM2VEC_REPLAYS=true` turns it on for every radio check method too (so `baseline` would no longer be the comparison without it): set it only once the blind comparison is done. A missing or unreadable replays file is skipped with a warning. The songs are found in the model on the owner's first radio (about 10 s, once per process), not at startup. When it counts, `model_version` ends in `+replays` (after `+labels`).

## Export imports

`kwamz_pipeline.imports` turns listening-history exports into the same sessions Parquet as B1, so item2vec trains on them too:

1. **Parse** to one common play row (`plays.py`): Spotify Extended Streaming History (`Streaming_History_Audio_*.json`) and Apple Music Play Activity CSV (from the Apple Media Services export, nested ZIPs and all). Podcasts, audiobooks, videos, Spotify private-session plays and Apple non-play events are dropped. Apple's paused or scrubbed segments of one play are merged, and both sources' end reasons map onto one vocabulary (`trackdone`, `fwdbtn`, `backbtn`, `clickrow`, `endplay`, `trackerror`, `unknown`). Nothing else in the export is read or kept (no IPs, devices or Spotify URIs).
2. **Resolve** each distinct artist + title once with the C1 resolver. The import's report counts plays: "18,432 plays, 87% matched, 74% playable".
3. **Store** the plays with their resolved songs: `exports/plays/<user_hash>/<import id>.parquet`.
4. **Rebuild the user's sessions** from all their stored plays: drop Spotify/Apple duplicates (same song within ±2 min, Spotify kept), keep plays of 30 s or more with a recording MBID, then sessionise with B1's rules (30-min gap, at least 3 tracks, keyed HMAC user hash) into `exports/sessions/<user_hash>/sessions/year=YYYY/month=MM/`.

**Web upload** (`/upload` on the API): sign in with Supabase (Sign in with Apple or Google, the same accounts as the app), agree to the consent text, upload the ZIP as downloaded. Only the history files are kept from it (`exports/uploads/<import id>.zip`) and are deleted once processed; uploads that failed are deleted by R2 30 days after upload (see below). A worker thread in the API processes uploads one at a time; the page shows the status. The JSON endpoints are `POST /imports`, `GET /imports` and `GET /imports/{id}`.

**Owner CLI**, straight from disk (a ZIP, an unzipped folder or one history file; one `imports` row per source, so it shows on the status page too):

```bash
set -a; . ./.env; set +a      # DATABASE_URL, APPLE_*, LISTENBRAINZ_USER_HASH_KEY, R2_*
DATABASE_URL="$SUPABASE_DB_URL" uv run python -m kwamz_pipeline.imports run ~/Downloads/my_spotify_data.zip --user <your users.id>
DATABASE_URL="$SUPABASE_DB_URL" uv run python -m kwamz_pipeline.imports retry <import id>   # rerun a failed web upload
```

`--no-upload --out DIR` writes to a local folder instead of R2. Resolving is held to MusicBrainz's 1 request/s, so a first import of a big history (thousands of distinct songs) takes hours; everything is cached, so reruns are fast.

**Upload expiry.** Failed uploads are kept so they can be retried, and R2 deletes anything under `exports/uploads/` 30 days after it was uploaded. Set the rule once per bucket (safe to rerun; it keeps the bucket's other lifecycle rules and only matches `exports/uploads/`, so `exports/plays/` and `exports/sessions/` are never expired):

```bash
set -a; . ./.env; set +a      # R2_*
uv run python -m kwamz_pipeline.imports expire-uploads          # --days N to change it
```

### Web sign-in setup (owner, once)

The page signs in through Supabase's OAuth redirect, which the native app doesn't use, so each provider needs a web client too. Below, `<ref>` is the Supabase project ref (from `SUPABASE_URL`) and `<api>` the API's public URL.

**Sign in with Apple on the web:**
1. developer.apple.com → Certificates, Identifiers & Profiles → Identifiers → **+** → *Services IDs* → Continue. Description `kwamz radio web`, identifier `kwamz.radio.web` → Continue → Register.
2. Open `kwamz.radio.web` → tick **Sign in with Apple** → Configure. Primary App ID: `kwamz.radio`. Domains and Subdomains: `<ref>.supabase.co`. Return URLs: `https://<ref>.supabase.co/auth/v1/callback` → Next → Done → Continue → Save.
3. Keys → **+** → name `kwamz radio sign in`, tick **Sign in with Apple** → Configure → Primary App ID `kwamz.radio` → Save → Continue → Register. Download the `.p8` (only possible once; keep it outside the repo) and note its Key ID. Your Team ID is at the top right of the portal.
4. Make the OAuth client secret (a JWT signed with that key; Apple allows at most 6 months, so set a reminder to redo this step):
   ```bash
   uv run python -c "import jwt, time, sys; t = int(time.time()); print(jwt.encode({'iss': sys.argv[1], 'iat': t, 'exp': t + 180 * 86400, 'aud': 'https://appleid.apple.com', 'sub': 'kwamz.radio.web'}, open(sys.argv[3]).read(), algorithm='ES256', headers={'kid': sys.argv[2]}))" <TEAM_ID> <KEY_ID> /path/to/AuthKey_<KEY_ID>.p8
   ```
5. Supabase dashboard → Authentication → Sign In / Providers → **Apple**: Client IDs `kwamz.radio.web,kwamz.radio` (the Services ID first, for the web flow; the bundle ID stays for the app), Secret Key (for OAuth) = the JWT from step 4 → Save. Apple's user id is the same for the Services ID and the app (same team), so a friend gets the same account on both.

**Google on the web:** Google Cloud console → APIs & Services → Credentials → the *Web application* OAuth client (the one whose ID is listed first in Supabase) → Authorized redirect URIs: add `https://<ref>.supabase.co/auth/v1/callback` → Save. In Supabase → Providers → **Google**, fill in that client's Client Secret (for OAuth).

**Redirect URLs:** Supabase → Authentication → URL Configuration → Redirect URLs: add `<api>/upload` (and `http://localhost:8000/upload` for local testing). Without this Supabase sends people back to the Site URL instead of the upload page.

**API settings:** `SUPABASE_URL`, `SUPABASE_PUBLISHABLE_KEY`, R2 (or `IMPORTS_STORE_DIR` locally), the Apple MusicKit key and `LISTENBRAINZ_USER_HASH_KEY`. Without them `/imports` returns 503.

## Checks

```bash
uv run pytest                              # Python tests
uv run ruff check . && uv run ruff format --check .
uv run pyright
pnpm test                                  # app tests (Jest)
pnpm lint
pnpm typecheck
```

## API contract

`api/openapi.json` and the typed TS client in `app/src/api/schema.d.ts` are generated, never hand-edited. After changing any endpoint or schema in `api/`, run:

```bash
make contracts
```

and commit the result. CI fails if they're out of date.

## CI

`.github/workflows/ci.yml` runs on every PR and on pushes to `main`. A `changes` job decides which of `app`, `api`, `pipeline` and `ml` need to run; `contracts` (migrations from scratch + `make contracts` with no diff) always runs. **`CI result`** passes only if every job passed or was skipped: it is the single required check for `main`.

`claude-review.yml` posts advisory review comments when the `ANTHROPIC_API_KEY` secret is set (it is not a required check).
