# Data, model and index

Details behind the README's data sections. Settings live in [`.env.example`](../.env.example); load them with `set -a; . ./.env; set +a`. How radios use the model: [radio.md](radio.md). Design and decisions: [design.md](design.md).

## Song resolver

`kwamz_core.resolver` turns artist + title (+ optional duration) into a `songs` row: ListenBrainz metadata lookup → recording MBID → MusicBrainz ISRCs → Apple catalog by ISRC, falling back to Apple text search checked against the duration (±3 s). It never calls Spotify.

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
- `listenbrainz-spark-dump-*.tar` holds the same listens already mapped to MBIDs (about 90–97% mapped): an uncompressed tar of Parquet pieces `N.parquet`, one stream sorted by listen time, ~180 MB (~2 million listens) each, about 1,500 pieces.

`spark` processes that archive **a piece at a time, newest first**, straight from the mirror:

1. **Map** the archive once: one small range request per member header (tens of minutes; saved as it goes, resumed after a failure).
2. **Fetch** one piece with range requests (4 parallel connections, `--connections`), deleted once processed. The ~263 GB archive never sits on disk.
3. **Check** it: columns and types must match, a piece with 10,000+ listens must be at least half mapped (`--min-mapped`), sorted by time, and end before the newer piece starts. Otherwise the run stops (exit code 3) without marking anything done.
4. **Filter:** keep listens with a recording MBID inside `[--start, --end)` (default: 2002 up to today).
5. **Sessionise per user:** drop exact duplicates (same user, time and recording); a gap over 30 min starts a new session; drop sessions under 3 tracks. A user's first session in a piece that could continue in the older piece is held back (`carry/`) and joined to it.
6. **Write** under `data/listenbrainz/spark/` (local only):
   - `sessions/year=YYYY/month=MM/part-NNNNN.parquet` with `user_hash, session_id, ts, recording_mbid, artist_mbid`, by the month each session starts. `user_hash` is a keyed HMAC of `id:<ListenBrainz user id>` (no user ids written); `session_id` is deterministic. ~43 MB per piece.
   - `counts/…` per-piece listen counts (~25 MB a piece, inputs to the totals), and `pieces/NNNNN.json` (that piece's stats), written last: it marks the piece done.
7. **Resume:** rerunning continues with the next piece. A run stays on the dump it started with (`dump.json`); the mirror keeps only the two newest full dumps (~4 weeks), and if the run's dump disappears, `spark` stops and says so.
8. **Totals:** when every piece is done, `spark` writes `recording_counts.parquet`, `artist_counts.parquet` and `report.json`. `spark-finalize` writes them early from the pieces done so far.
9. **Compact copy for R2:** `spark` then builds `compact/` and uploads it to `listenbrainz/compact/`. The full sessions (~65 GB) would cost money on R2; the compact copy fits the free 10 GB:
   - `recordings.parquet`: `id, recording_mbid, artist_mbid, listens`, one row per song, id 0 the most listened.
   - `sessions/year=YYYY/month=MM/part-NNNNN.parquet`: `user, start, tracks` (song ids in play order). Users are plain numbers (no hash).
   - Left out: each listen's own time, and a per-listen artist (a song keeps its first credited artist).
   - Checked to hold every listen and session of the pieces done; never uploaded over 9.5 GB. `spark-compact --no-upload` builds it early; without `--no-upload` it only uploads once every piece is done.

```bash
set -a; . ./.env; set +a                  # R2_*, LISTENBRAINZ_USER_HASH_KEY, DATABASE_URL
uv run python -m kwamz_pipeline.listenbrainz spark                     # newest full dump, every piece
uv run python -m kwamz_pipeline.listenbrainz spark-finalize            # totals from the pieces done
uv run python -m kwamz_pipeline.listenbrainz spark-compact --no-upload # compact copy of the pieces done
DATABASE_URL="$SUPABASE_DB_URL" uv run python -m kwamz_pipeline.listenbrainz artists \
  data/listenbrainz/spark/artist_counts.parquet --top 50000
```

- `spark --pieces N` stops after N pieces; `--no-upload` skips uploading the compact copy; `--url` takes an exact spark archive.
- `artists` fills MusicBrainz tags (most-voted first, into `artists.mb_tags`) and ListenBrainz Labs similar artists (into `similar_artists`) for the most-listened artists. Each API is called at most once a second; artists already fetched are skipped, so an interrupted run can be restarted (`--refresh` refetches everything).
  - **Use the dump for MusicBrainz:** `--mb-tags data/musicbrainz/<dump>/artist_tags.parquet --names data/item2vec-index/<version>/items.parquet`. The MusicBrainz API refuses our generic User-Agent (it wants contact details); with these, names and tags come from the dump (untagged artists get the shortest credit carrying their MBID from the index) and only ListenBrainz is called: 50,000 artists in about 14 hours.
- The older `download` + `sessions` commands still work on a JSON listens dump, but keep only the few client-submitted MBIDs. `sessions` refuses to upload or delete the dump when under half of its lines were kept (`--min-kept`), and stops after the first million lines if none is usable.

**Owner's real run** (not automated):

- Set `LISTENBRAINZ_USER_HASH_KEY` once and keep it: changing it changes every `user_hash` and `session_id`.
- Create the R2 bucket (`R2_BUCKET`) and an API token with write access.
- Free ~100 GB for sessions and counts. Keep them: they're the only full copy once the dump leaves the mirror (an external-drive backup is worth it).
- Record `output_bytes` from `report.json` in the B1 PR.

## item2vec model

`kwamz_ml.item2vec` learns a 64-d vector per recording MBID from listening sessions (gensim Word2Vec, skip-gram).

```bash
set -a; . ./.env; set +a
uv run python -m kwamz_ml.item2vec train data/listenbrainz/spark \
  --start 2023-01-01 --end 2026-01-01          # saves data/models/item2vec/item2vec-<today>/
uv run python -m kwamz_ml.item2vec publish data/models/item2vec/<version>   # writes to DATABASE_URL
```

- **Input:** one or more B1 output folders (or their `sessions/`); anything with the same columns and layout (e.g. imported exports) can be added as another argument. Files are read one at a time and re-read every epoch, so memory is the model plus one file. `--start/--end` keep sessions that *start* in that period.
- **`--min-count`** (default 2): songs heard fewer times get no vector and can never be recommended; low on purpose so small artists make it in. The vocabulary costs roughly 1 KB of RAM per song; `--max-vocab N` caps it by raising the effective min-count. Other knobs: `--window`, `--epochs`, `--negative`, `--sample`, `--ns-exponent`, `--workers`, `--seed`.
- **Model folders** (`vectors.kv` + `meta.json`) are never overwritten. `train --publish` publishes straight away.
- **Publish** (only needed without the local index) clears every `songs.embedding`, writes the new vectors (and `songs.listen_count`) for MBIDs already in `songs`, registers the version in `model_versions` and makes it the active `item2vec` model, in one transaction, and prints the coverage. Publishing an older folder is a rollback; publishing the current one again fills in songs resolved since.

### Coverage (database mode)

A published vector only reaches radios when its MBID has a playable `songs` row. `resolve` fills `songs` from the most-listened recordings:

```bash
set -a; . ./.env; set +a                   # DATABASE_URL, APPLE_*
uv run python -m kwamz_ml.item2vec resolve --counts data/listenbrainz/spark/recording_counts.parquet
uv run python -m kwamz_ml.item2vec coverage --model data/models/item2vec/<version>
```

- Ranks recordings by `--counts` (B1's `recording_counts.parquet`) or `--model` (a model's vocabulary counts) and takes the top `--top` (default 200,000).
- First links Apple-ID-only rows to their recording through their ISRC (when several recordings share it, the most-listened wins). `--no-reverse` skips this.
- Then resolves each recording with `SongResolver.resolve_mbid`: MusicBrainz → ISRCs → Apple, else Apple text search checked against the length. Not on Apple → an MBID-only row (unplayable, but counted).
- **Resumable:** MBIDs already in `songs` or answered from `lookup_cache` are skipped; progress commits every `--batch` (50) recordings. A MusicBrainz/Apple outage stops the run after committing what's done.
- **Runtime:** ~1.2–1.5 s per recording, so roughly 3 days for 200,000. Run it in `tmux` or overnight.
- Prints the coverage (share of recordings and of listens with a playable row) per batch and at the end; `coverage` prints it on its own.

### Local song index

The default way to serve a model: the API searches every model song on disk instead of Supabase. Building it matches the whole vocabulary to Apple Music by ISRC, using the MusicBrainz core dump (CC0, ~7.3 GB; the newest folder named in [`LATEST`](https://data.metabrainz.org/pub/musicbrainz/data/fullexport/LATEST)):

```bash
mkdir -p data/musicbrainz/<dump> && cd data/musicbrainz/<dump>
curl -O https://data.metabrainz.org/pub/musicbrainz/data/fullexport/<dump>/mbdump.tar.bz2
cd -
uv run python -m kwamz_pipeline.musicbrainz extract data/musicbrainz/<dump>/mbdump.tar.bz2
set -a; . ./.env; set +a                   # APPLE_*
uv run python -m kwamz_ml.item2vec index data/models/item2vec/<version> \
  --musicbrainz data/musicbrainz/<dump>    # writes data/item2vec-index/<version>/
uv run python -m kwamz_ml.item2vec listeners data/item2vec-index/<version>
```

- **`extract`** (~20 min) keeps `recordings.parquet` (title, artist credit, first artist MBID, length), `isrcs.parquet` and `redirects.parquet` (merged MBIDs) next to the archive.
- **`index`** finds each model song's current MBID and ISRCs, then asks Apple for 25 ISRCs per request (`--workers`, default 6; Apple starts refusing around 16). Of the Apple songs an ISRC returns, the one closest to the recording's length is kept. Answers are cached in `data/item2vec-index/apple-isrc-<storefront>.sqlite`, so an interrupted run resumes and a new model only asks about new ISRCs. Songs without an ISRC or not on Apple stay in the index (as seeds and for fallbacks).
- **Index folder:** `vectors.npy` (~3 GB for 11 M songs), `items.parquet`, `isrcs.parquet`, `names.parquet` (a hash of each normalised title, to find seeds by title + artist), `index.json` (counts, coverage). An older index without `names.parquet` gets it with `item2vec names data/item2vec-index/<version>`; without it, seeds just aren't found by name.
- **`listeners`** adds `listeners.parquet`: how many distinct ListenBrainz users played each song, for the [trust floor](radio.md#trust-floor). It reads the compact sessions in `data/listenbrainz/spark/compact` (~11 min, ~5.5 GB RAM for the whole dump; several GB of temporary files in the system temp folder or `--work <folder>`). Counts are per model key. **Rerun it after every `index`**: a file made for another model or song count is ignored with a warning.
- **Serving:** `ITEM2VEC_INDEX_DIR=data/item2vec-index/<version>`. It loads once at startup (a few seconds, ~1.5 GB RAM, plus ~1.1 GB for the unmatched songs' vectors used by [Apple search](radio.md#apple-search-at-radio-time)). No `publish` is needed: `model_version` is the index's model.

### MusicBrainz genre tags

The [label filter](radio.md#label-filter) reads artist genre tags from the MusicBrainz derived dump (CC BY-NC-SA: the app credits "Genre data from MusicBrainz" where it's used), with artist MBIDs and the genre list from the core dump:

```bash
cd data/musicbrainz/<dump>                 # the folder holding mbdump.tar.bz2
curl -O https://data.metabrainz.org/pub/musicbrainz/data/fullexport/<dump>/mbdump-derived.tar.bz2
cd -                                       # ~510 MB
uv run python -m kwamz_pipeline.musicbrainz tags data/musicbrainz/<dump>   # ~1 min
```

`tags` writes `artist_tags.parquet` (~10 MB: artist MBID, name, whether the name is unique in MusicBrainz, tag, votes, whether the tag is on MusicBrainz's genre list) next to the archives. Point `ITEM2VEC_LABELS_PATH` at it.

### Discogs styles

The label filter's [Discogs backup](radio.md#label-filter) reads styles from the monthly Discogs dump (CC0, no credit needed; releases ~10.6 GB, masters ~0.6 GB), joined to MusicBrainz artists by their links to Discogs artist pages in the core dump:

```bash
mkdir -p data/discogs/20261201 && cd data/discogs/20261201   # the dump's date
for f in releases masters; do
  curl -L -o "discogs_20261201_$f.xml.gz" \
    "https://data.discogs.com/?download=data%2F2026%2Fdiscogs_20261201_$f.xml.gz"
done   # check them against discogs_20261201_CHECKSUM.txt
cd -
uv run python -m kwamz_pipeline.discogs styles data/discogs/20261201 \
  --musicbrainz data/musicbrainz/<dump>   # ~27 min, ~4 GB temporary
```

- `styles` writes `artist_styles.parquet` (~31 MB: artist MBID, MusicBrainz name and whether it's unique, style, records with it, records with any style, records with a style that isn't broad) next to the dumps, via a temporary file renamed into place. Point `ITEM2VEC_LABELS_DISCOGS_PATH` at it.
- A record is a master (all editions, with the master's styles) or a release without one. Only main-artist credits count, once per MusicBrainz artist.
- Rebuild it after changing `kwamz_core.discogs.BROAD_STYLES`.

## MixesDB tracklists

`kwamz_pipeline.mixesdb` turns DJ mix tracklists from [MixesDB](https://www.mixesdb.com) into curated sessions for item2vec.

**Licence and attribution.** MixesDB tracklists are [CC BY-SA 3.0 US](https://creativecommons.org/licenses/by-sa/3.0/us/). Copying them is fine, but anything we share that is built from them must (1) credit the source ("Tracklists from MixesDB"), name the licence and link to it and to the source pages (`tracklists.parquet` keeps each mix's `url` for this), and (2) be shared under the same or a compatible licence (share-alike). This covers the tracklists, matches and sessions, and a model trained on them may count as derived data too: keep `_mixes` models private until that is settled, or publish them under CC BY-SA with the credit. `report.json` and the model's `meta.json` record the source, licence and curated folders.

```bash
uv run python -m kwamz_pipeline.mixesdb pages                    # sitemap -> data/mixesdb/pages.parquet
uv run python -m kwamz_pipeline.mixesdb fetch --only-artists "Prospa,Odeal" [--limit N]
uv run python -m kwamz_pipeline.mixesdb parse                    # -> data/mixesdb/<today>/tracklists.parquet
uv run python -m kwamz_pipeline.mixesdb match data/mixesdb/<today> \
  --index data/item2vec-index/<version> --seeds "Prospa,Odeal"   # matches, sessions/, report.json
uv run python -m kwamz_ml.item2vec train data/listenbrainz/spark \
  --curated data/mixesdb/latest [--curated-weight 2]              # version item2vec-<today>_mixes
```

- **Politeness:** robots.txt is read at the start of every run and again daily, and every URL is checked against it (wildcards included; the rules of every group for our User-Agent, else every `*` group, are merged). One request at a time, starting 4 s (`Crawl-delay`) after the last response ended; `/*?action=` (so the API), `/*?title=`, `/*?*oldid=`, `/db/`, `/tools/`, `/sitemap.txt` and a few `/w/Category:` pages are off limits; named bots and `wget` are refused entirely. Only `https://www.mixesdb.com` is asked (other hosts in the sitemap or in redirects are refused). The User-Agent is fully generic (`music-tracklist-research/0.1 (non-commercial)`). One fetch per computer: `pages` and `fetch` hold `~/Library/Caches/music-tracklists-mixesdb.lock`, whatever cache they use.
- **Errors:** network errors and 429 back off (30 s doubling to 10 min; a Retry-After, in seconds or as a date, is waited out in full). 5xx and 408 get 6 tries per page; a page that fails in 3 runs, or redirects in a loop or off the site, is known-bad (`failed.json`) and skipped. 401/403 or a robots.txt refusal stop the crawl for good (`CRAWL_STOPPED`). Other 4xx are recorded as missing.
- **Pages:** mix pages come from the sitemap index (`/sitemap/sitemap-index-mixesdb.xml`, ~460,000 mixes): titles starting with a date ("2025-05-23 - Prospa @ …"). `fetch --only-artists` takes mixes whose title names an artist, plus the first page of the artist's category (later pages need `?title=`). `--categories "R&B,Hip Hop" --since 2019` adds those categories' mixes.
- **Cache:** `data/mixesdb/` in the repo root, wherever the command runs from. Every answer is kept gzipped in `pages/` (4xx as a marker), synced and renamed into place, so reruns never fetch a page twice and a killed fetch just resumes; a file that won't decompress is fetched again.
- **Full crawl:** `fetch --all` takes every mix page, newest first, so recent music arrives early: ~21 days of awake time. In this mode network errors and 429 never give up (a laptop waking from sleep just carries on). It writes `CRAWL_DONE` once every page is cached or known-bad, and doesn't start while `CRAWL_DONE` or `CRAWL_STOPPED` exists. `status` shows progress. New mixes need `pages --refresh` first.
- **launchd:** `pipeline/scripts/mixesdb-launchd.sh install` (also `status`, `uninstall`, `plist`) loads two LaunchAgents running from the main checkout with `uv run --frozen`: the crawl (at login, restarted after a crash, stopped for good once it exits cleanly, low priority, logs to `data/mixesdb/crawl.log`) and a weekly `update` (Sundays 05:00 or the next wake). `install` refuses while `CRAWL_STOPPED` exists or before the module is on `main`.
- **update:** parses and matches what's cached so far, against the **newest** index folder (`data/item2vec-index/item2vec-*`, by name), into `data/mixesdb/<day>` (built under a temporary name, then renamed), links it as `data/mixesdb/latest` and keeps the last 3 days' folders.
- **parse:** each line under "Tracklist" loses its cue time and label and is split at the first " - " into artist and title; remixes stay as written. Unknown tracks ("?", "ID") are skipped but keep their position. Columns: `mix_id` (page id), `mix_title`, `url`, `date` (as written, e.g. `2003-XX-XX`), `position`, `artist`, `title`.
- **match:** a track matches a model song like a seed found by name (core's `NameTable`: same normalised title, same artists), the most-listened recording when several do; "(Original Mix)" / "(Extended Mix)" fall back to the plain title. Only songs already in the model can match, and a stale names.parquet is refused. Mixes with 2+ matches become sessions in the listening sessions' layout (`user_hash` `mixesdb`, `session_id` `mixesdb:<page id>`, dated by the mix). `report.json` has the match rate and, per seed artist, its tracks, match rate and the model songs sharing a mix with it.
- **Training:** `--curated` folders count `--curated-weight` times (default 2: each mix is repeated, since Word2Vec has no per-session weight; 1.5 repeats every other one) and ignore `--start/--end`. The copies are spread through the corpus (a slice after each listening file, a mix's copies a whole pass apart). The version gets `_mixes` (`_mixes-w3` for another weight; not `+`, which the API uses for its own suffixes) and `meta.json` records the weight, folders, source and licence. Only public tracklists go in `--curated`, never personal playlists or exports.

## Export imports

`kwamz_pipeline.imports` turns listening-history exports into the same sessions Parquet as B1:

1. **Parse** to one common play row (`plays.py`): Spotify Extended Streaming History (`Streaming_History_Audio_*.json`) and Apple Music Play Activity CSV (from the Apple Media Services export, nested ZIPs and all). Podcasts, audiobooks, videos, Spotify private-session plays and Apple non-play events are dropped. Apple's paused or scrubbed segments of one play are merged, and both sources' end reasons map onto one vocabulary (`trackdone`, `fwdbtn`, `backbtn`, `clickrow`, `endplay`, `trackerror`, `unknown`). Recent Apple exports leave Play Activity's artist empty, so it comes from the row's `Track Description` ("Artist - Title") if there is one, else from `Apple Music - Play History Daily Tracks.csv` (kept with Play Activity): the one artist with that normalised title from the UTC day before the play to the day after (Daily Tracks dates rows by UTC day), else, if none, the only artist with that title. Plays with several such artists or none are dropped (`ambiguous_artist`, `no_artist_found` in the parse stats). Nothing else in the export is read or kept (no IPs, devices or Spotify URIs).
2. **Resolve** each distinct artist + title once with the song resolver. The report counts plays: "18,432 plays, 87% matched, 74% playable".
3. **Store** the plays with their resolved songs: `exports/plays/<user_hash>/<import id>.parquet`.
4. **Rebuild the user's sessions** from all their stored plays: drop Spotify/Apple duplicates (same song within ±2 min, Spotify kept), keep plays of 30 s or more with a recording MBID, then sessionise with B1's rules (30-min gap, at least 3 tracks, keyed HMAC user hash) into `exports/sessions/<user_hash>/sessions/year=YYYY/month=MM/`.

**Web upload** (`/upload` on the API): sign in with Supabase (Apple or Google, the same accounts as the app), agree to the consent text, upload the ZIP as downloaded. Only the history files (and Apple's Daily Tracks) are kept, trimmed to the columns or fields the parser reads (`exports/uploads/<import id>.zip`), deleted once processed. A worker thread in the API processes uploads one at a time; the page shows the status. JSON endpoints: `POST /imports`, `GET /imports`, `GET /imports/{id}`. Needs `SUPABASE_URL`, `SUPABASE_PUBLISHABLE_KEY`, R2 (or `IMPORTS_STORE_DIR` locally), the Apple MusicKit key and `LISTENBRAINZ_USER_HASH_KEY`; without them `/imports` returns 503. Provider setup: [sign-in.md](sign-in.md#web-sign-in-for-the-upload-page).

**Owner CLI**, from disk (a ZIP, an unzipped folder or one history file; one `imports` row per source):

```bash
set -a; . ./.env; set +a      # DATABASE_URL, APPLE_*, LISTENBRAINZ_USER_HASH_KEY, R2_*
DATABASE_URL="$SUPABASE_DB_URL" uv run python -m kwamz_pipeline.imports run ~/Downloads/my_spotify_data.zip --user <your users.id>
DATABASE_URL="$SUPABASE_DB_URL" uv run python -m kwamz_pipeline.imports retry <import id>   # rerun a failed web upload
```

`--no-upload --out DIR` writes to a local folder instead of R2. Resolving is held to MusicBrainz's 1 request/s, so a first import of a big history takes hours; everything is cached, so reruns are fast.

**Upload expiry.** Failed uploads are kept for retries, and R2 deletes anything under `exports/uploads/` 30 days after upload. Set the rule once per bucket (safe to rerun; it keeps the bucket's other lifecycle rules and never matches `exports/plays/` or `exports/sessions/`):

```bash
set -a; . ./.env; set +a      # R2_*
uv run python -m kwamz_pipeline.imports expire-uploads          # --days N to change it
```
