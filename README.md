# kwamz_radio

Radio-style playlists from a single seed song, powered by a recommendation model trained on public listening data, personal listening history, and in-app behaviour. A song radio is for discovery: it should find lesser-known songs like the seed, not hits.

- Design and decisions: [docs/design.md](docs/design.md)
- Tickets: [docs/tickets/README.md](docs/tickets/README.md) (mirrored as GitHub issues)
- Details: [docs/data.md](docs/data.md) (data pipeline, model, index, imports), [docs/radio.md](docs/radio.md) (radio generator and radio checks), [docs/sign-in.md](docs/sign-in.md) (Apple/Google sign-in setup)

## Layout

| Path | What |
|---|---|
| `app/` | Expo (React Native + TypeScript) mobile app |
| `api/` | FastAPI backend (`kwamz_api`), incl. radio generators and radio checks |
| `ml/` | Model training and evaluation (`kwamz_ml`) |
| `pipeline/` | Data import and song matching (`kwamz_pipeline`) |
| `core/` | Shared Python code (`kwamz_core`), incl. the song resolver |
| `supabase/migrations/` | SQL migrations; `supabase/local/` is a local-only stand-in for Supabase's `auth` schema |
| `data/`, `exports/` | Local data, models and indexes (git-ignored) |

## Prerequisites

- Node 22+ and pnpm (`corepack enable`; version pinned in `package.json`)
- [uv](https://docs.astral.sh/uv/) for Python
- Docker (Docker Desktop or OrbStack)

## Setup

```bash
cp .env.example .env   # fill in your values; never commit .env
pnpm install
uv sync
docker compose up -d   # Postgres 16 + pgvector on localhost:54322
```

- Settings are documented in [`.env.example`](.env.example). Load them into a shell with `set -a; . ./.env; set +a`.
- If another checkout's virtualenv is active, `unset VIRTUAL_ENV` before running `uv`, so it uses this checkout's `.venv`.
- Migrations run automatically when the database volume is first created, after `supabase/local/`. That shim is **never applied to real Supabase**. After adding a migration: `docker compose down -v && docker compose up -d`.
- Schema tests (`supabase/tests/`) build a throwaway database from the migrations; they're skipped without a running database (and fail in CI).

## Run

```bash
uv run uvicorn kwamz_api.main:app --reload   # API on http://localhost:8000
pnpm --filter @kwamz-radio/app start         # Expo dev server
```

**On an iPhone** (needs a development build: MusicKit and sign-in are native, so Expo Go won't work; needs Xcode, CocoaPods, phone in Developer Mode):

1. `cp app/.env.example app/.env.local` and fill it in. `EXPO_PUBLIC_API_URL` is your Mac's LAN address (`ipconfig getifaddr en0`), not `localhost`.
2. Run the API against real Supabase (real sign-ins create users in `auth.users`, which the local database lacks):
   `DATABASE_URL="$SUPABASE_DB_URL" uv run uvicorn kwamz_api.main:app --host 0.0.0.0 --reload` (after loading `.env`).
3. `cd app && npx expo run:ios --device`. JS changes reload live; rebuild only after native changes (`modules/`, `app.json`, `app.config.ts`, new native packages).

If the phone can't reach the Mac (some campus Wi-Fi blocks it), use a phone hotspot. Supabase provider settings: [docs/sign-in.md](docs/sign-in.md).

## Song resolver

`kwamz_core.resolver` turns artist + title (+ optional duration) into a `songs` row: ListenBrainz → recording MBID → MusicBrainz ISRCs → Apple catalog, with Apple text search as fallback. Shared by pipeline, ml and API; never calls Spotify.

- Results are `isrc`, `apple_search` or `mbid_only`; misses go to `unmatched_songs`. Lookups are cached in `lookup_cache`; MusicBrainz is held to 1 request/s.
- It never commits, and it fills existing rows without replacing them. Details: [docs/data.md#song-resolver](docs/data.md#song-resolver).

## ListenBrainz ingestion

`kwamz_pipeline.listenbrainz` turns ListenBrainz's public listening history (CC0) into listening sessions for item2vec, and fills `artists` / `similar_artists`. It streams the **spark dump** one piece at a time from the mirror; nothing downloads in CI.

```bash
uv run python -m kwamz_pipeline.listenbrainz spark   # resumable; writes data/listenbrainz/spark/
```

- Keep `LISTENBRAINZ_USER_HASH_KEY` fixed once set (changing it changes every `user_hash`).
- Keep the local output in `data/listenbrainz/spark/` (sessions, counts): it's the only full copy. R2 holds only a compact copy.
- Steps, file formats, `spark-finalize` / `spark-compact` / `artists`: [docs/data.md#listenbrainz-ingestion](docs/data.md#listenbrainz-ingestion).

## item2vec and the radio generator

`kwamz_ml.item2vec` learns a vector per recording from listening sessions (songs played together end up close). With `RADIO_GENERATOR=item2vec` the API builds radios from it; `dummy` is the default. The usual way to serve a model is the **local song index** on disk (`ITEM2VEC_INDEX_DIR`), since Supabase's free tier can't hold millions of vectors.

```bash
uv run python -m kwamz_ml.item2vec train data/listenbrainz/spark --start 2023-01-01 --end 2026-01-01
uv run python -m kwamz_ml.item2vec index data/models/item2vec/<version> --musicbrainz data/musicbrainz/<dump>
uv run python -m kwamz_ml.item2vec listeners data/item2vec-index/<version>   # rerun after every index
```

Training, publish, coverage, the MusicBrainz dump and the index: [docs/data.md#item2vec-model](docs/data.md#item2vec-model). How a radio is made: [docs/radio.md](docs/radio.md).

**Radio features** (one line each; details in [docs/radio.md](docs/radio.md)):

- **Seed finders** (`generators/seeds/`): steps tried in order to get a seed's vector: the seed itself, by name, personal playlists, same release, same artist, similar artists, shared tags, Apple genres. New finder = new module + one line.
- **Radio methods** (`generators/methods/`): the ways of making a radio that a radio check compares, blind. New method = new module + one line.
- **Re-ranker**: similarity + artist affinity + a discovery bonus for less-played songs; same artist kept 3 slots apart.
- **Trust floor**: `ITEM2VEC_DISCOVERY_MIN_LISTENERS` limits the discovery bonus to songs enough ListenBrainz users played.
- **Label filter**: drops candidates whose artist's MusicBrainz genre tags (Discogs styles as backup) don't fit the seed artist's (`ITEM2VEC_LABELS`, off by default).
- **Apple search**: close neighbours the index has no Apple ID for are searched on Apple at radio time (≤3 s per radio, cached).
- **Same release**: a seed the model doesn't know can stand in with the songs on its release (≤2 s per radio, cached).
- **Personal playlists** (owner only): a seed can stand in with songs from the owner's own playlists, kept on the owner's machine.
- **Replays** (owner only): songs the owner played to the end on 5+ days count as half a like for their artist (`ITEM2VEC_REPLAYS`, off by default).
- **Banned songs replaced on reopen**: a ban never reorders a radio; next time the radio is opened, each banned song is swapped in place for the closest unused song to the seed.
- **Radio checks** (dev only, `DEV_TOOLS=1`): blind side-by-side scoring of radio methods in the app; testers can score on the owner's phone.
- **Radio check report**: `uv run python -m kwamz_api.radio_check_report` tallies saved checks.
- **Radio check testers**: `uv run python -m kwamz_api.radio_check_testers list|delete` lists testers or deletes one by name or ID.

## Export imports

`kwamz_pipeline.imports` turns Spotify and Apple Music listening-history exports into the same sessions as ListenBrainz, so item2vec trains on them too. Friends upload at `/upload` on the API (Supabase sign-in, consent, ZIP); the owner can import from disk:

```bash
DATABASE_URL="$SUPABASE_DB_URL" uv run python -m kwamz_pipeline.imports run <export.zip> --user <your users.id>
```

Without the Supabase, R2 (or `IMPORTS_STORE_DIR`), Apple and `LISTENBRAINZ_USER_HASH_KEY` settings, `/imports` returns 503. Steps, storage, retries and upload expiry: [docs/data.md#export-imports](docs/data.md#export-imports). Web sign-in setup: [docs/sign-in.md](docs/sign-in.md).

## Checks

```bash
uv run pytest                                                          # Python tests
uv run ruff check . --exclude .claude && uv run ruff format --check . --exclude .claude
uv run pyright
pnpm test && pnpm lint && pnpm typecheck                               # app (Jest, ESLint, tsc)
```

- `--exclude .claude` keeps ruff out of agent worktrees under `.claude/`.
- No Prettier: the app uses ESLint (`expo lint`) only; don't add or run Prettier.

## API contract

`api/openapi.json` and the TS client `app/src/api/schema.d.ts` are generated, never hand-edited. After changing any endpoint or schema in `api/`, run `make contracts` and commit the result; CI fails if they're out of date.

## CI

`.github/workflows/ci.yml` runs on every PR and push to `main`. A `changes` job picks which of `app`, `api`, `pipeline`, `ml` run; `contracts` (migrations from scratch + `make contracts` with no diff) always runs. **`CI result`** is the single required check: it passes only if every job passed or was skipped. `claude-review.yml` posts advisory review comments when `ANTHROPIC_API_KEY` is set (not required).
