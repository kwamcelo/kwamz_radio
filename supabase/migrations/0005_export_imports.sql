-- C2: export imports (Spotify / Apple listening history). See docs/tickets/C2-export-import.md
-- and kwamz_pipeline/imports/job.py.
--
-- One `imports` row per uploaded export (one source each). `total_rows` counts the
-- export's music plays, `matched_rows` those resolved to a song, `playable_rows` those
-- resolved to a song with an Apple Music ID.

alter table imports
  add column playable_rows integer check (playable_rows >= 0),
  -- When the uploader agreed to their history being used for training (uploads are
  -- opt-in, separate from sign-up consent).
  add column consent_at timestamptz,
  -- `r2_key` is the uploaded file while it is kept (null once deleted);
  -- `plays_r2_key` the parsed plays Parquet, kept until delete-my-data.
  add column plays_r2_key text,
  -- Shown to the uploader when status = 'failed'.
  add column error text,
  -- Parse / match / dedupe / session counts, and progress while processing.
  add column stats jsonb not null default '{}',
  add column updated_at timestamptz not null default now(),
  add column finished_at timestamptz;

create trigger imports_set_updated_at before update on imports
  for each row execute function set_updated_at();
