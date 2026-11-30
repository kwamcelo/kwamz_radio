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

`kwamz_pipeline.listenbrainz` turns a ListenBrainz listens dump (CC0) into listening sessions for item2vec, and fills `artists` / `similar_artists` for the seed fallbacks. It never extracts the dump: the `.tar.zst` is streamed line by line, and sessionising runs one user bucket at a time, so memory stays bounded.

1. **Filter:** keep listens with a recording MBID (server-side `mbid_mapping` first, client-submitted `additional_info` otherwise) inside a date window, `[--start, --end)`, defaulting to every listen (2002 onwards; earlier timestamps are broken clocks) up to today. B2 can still choose a period from the session timestamps.
2. **Sessionise per user:** drop exact duplicates (same user, time and recording); a gap of more than 30 min starts a new session; drop sessions with fewer than 3 tracks.
3. **Write** `data/listenbrainz/out/<dump name>/`:
   - `sessions/year=YYYY/month=MM/part-NNNN.parquet` with `user_hash, session_id, ts, recording_mbid, artist_mbid`, partitioned by the month each session starts. `user_hash` is a keyed HMAC of the ListenBrainz user, so no user names are written. `session_id` is deterministic.
   - `recording_counts.parquet`, `artist_counts.parquet` (listens per recording / artist) and `report.json` (listens kept, users, sessions, unique recordings, and what was dropped).
4. **Upload** that folder to R2 under `listenbrainz/sessions/<dump name>/`, then **delete the dump**. The dump is kept if anything fails, or with `--keep-dump`.

```bash
set -a; . ./.env; set +a                  # R2_*, LISTENBRAINZ_USER_HASH_KEY, DATABASE_URL
uv run python -m kwamz_pipeline.listenbrainz download            # newest full dump → data/listenbrainz/dumps/
uv run python -m kwamz_pipeline.listenbrainz sessions data/listenbrainz/dumps/listenbrainz-listens-dump-*-full.tar.zst \
  --start 2023-01-01 --end 2026-01-01      # prints the report
DATABASE_URL="$SUPABASE_DB_URL" uv run python -m kwamz_pipeline.listenbrainz artists \
  data/listenbrainz/out/<dump name>/artist_counts.parquet --top 50000
```

- `download --kind incremental` fetches the newest incremental dump instead, and `--url` takes an exact archive. The mirror is slow per connection, so the dump is fetched in 64 MB pieces over 4 parallel connections (`--connections`; the mirror refuses more than about 6 from one address): its speed varies a lot (measured 0.2–14 MB/s over 4–6 connections), so the ~265 GB full dump takes from about 7 hours to a few days. The progress line shows the current rate. Stopping it is safe: rerunning the same command fetches only the missing pieces. The finished file is checked against the published sha256.
- `sessions --no-upload` skips R2. `--buckets` (default 256) trades memory for file count: each bucket is loaded whole in pass 2.
- `artists` fetches MusicBrainz tags (most-voted first, into `artists.mb_tags`) and ListenBrainz Labs similar artists (into `similar_artists`) for the most-listened artists. Each API is called at most once a second, so the default 50,000 artists take about a day (run it overnight). Artists already fetched are skipped, so an interrupted run can just be restarted (`--refresh` refetches everything).

**What the owner does for the real run** (not automated, nothing downloads in CI):
- Set `LISTENBRAINZ_USER_HASH_KEY` once (see `.env.example`) and keep it. Changing it changes every `user_hash` and `session_id`.
- Create the R2 bucket (`R2_BUCKET`) and an API token with write access to it.
- Free disk: the full listens dump is about 265 GB, plus a few GB of temporary spill files and output.
- Record the output size from `report.json` (`output_bytes`) in the B1 PR.

## item2vec

`kwamz_ml.item2vec` learns a 64-d vector per recording MBID from listening sessions (gensim Word2Vec, skip-gram: songs played in the same session end up close together), and `RADIO_GENERATOR=item2vec` builds radios from it. The dummy generator stays the default.

```bash
set -a; . ./.env; set +a
uv run python -m kwamz_ml.item2vec train data/listenbrainz/out/<dump name> \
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
uv run python -m kwamz_ml.item2vec resolve --counts data/listenbrainz/out/<dump name>/recording_counts.parquet
uv run python -m kwamz_ml.item2vec coverage --model data/models/item2vec/<version>
```

- Ranks recordings by `--counts` (B1's `recording_counts.parquet`, available as soon as B1 is done) or `--model` (a trained model's vocabulary counts) and takes the top `--top` (default 200,000).
- First links Apple-ID-only rows (in-app search, the dummy) to their recording through their ISRC (MusicBrainz ISRC lookup; when several recordings share it, the most-listened one wins). `--no-reverse` skips this.
- Then resolves each recording with C1's resolver (`SongResolver.resolve_mbid`): MusicBrainz → ISRCs → Apple, else Apple text search on MusicBrainz's artist + title, checked against the length. Not on Apple → an MBID-only row (unplayable, but counted).
- **Resumable:** MBIDs already in `songs` or answered from `lookup_cache` (misses are retried after 30 days) are skipped, and progress commits every `--batch` (50) recordings. Ctrl-C loses at most one batch; a MusicBrainz/Apple outage stops the run after committing what's done. Rerun the same command to continue.
- **Runtime:** MusicBrainz allows 1 request/s, plus an Apple lookup per recording: about 1.2–1.5 s each, so roughly 3 days for 200,000. Run it in `tmux` or overnight, several times.
- Prints progress per batch and, at the end, the coverage: the share of recordings (and of listens) with a playable `songs` row. `coverage` prints it on its own. Publishing afterwards (or again) writes vectors for the newly covered songs, including MBIDs MusicBrainz has merged into another.

**The generator** (`kwamz_api.generators.item2vec`): takes the seed's vector, or when it has none, the mean vector of the seed artist's songs → of its similar artists' songs → of the artists sharing the most MusicBrainz tags (Apple genres as backup), and records which in `seed_strategy`. It fetches the ~500 nearest playable songs (pgvector HNSW, needs pgvector 0.8+) minus bans and exclusions, re-ranks them and keeps artists 3 slots apart. If that leaves the radio short, the dummy fills the rest, spaced out by artist like the item2vec picks (the dummy is asked for 3× the missing songs so its seed-artist songs can be mixed in instead of stacked at the end). `model_version` is `<active item2vec model>+hw1`.

Re-ranker score = `SIMILARITY_WEIGHT × similarity` + `AFFINITY_WEIGHT × artist affinity` + `DISCOVERY_WEIGHT × similarity × novelty`, set with `ITEM2VEC_*` variables (see `.env.example`):
- **artist affinity** = (positive − bans) / (positive + bans + 1) for that artist, where positive = likes + `LIBRARY_ADD_WEIGHT` (default 2) × songs the user added to Apple Music;
- **novelty** = 1 for the least-played candidate down to 0 for the most played (log scale, from `listen_count`). Multiplying by similarity means only songs that fit get the bonus. `ITEM2VEC_DISCOVERY_WEIGHT=0` turns it off; raise it (e.g. 0.2–0.3) to surface more small artists.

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
