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
