"""Discogs styles shared by the pipeline (`kwamz_pipeline.discogs`) and the label filter
(`kwamz_api.generators.labels`)."""

# Styles too broad to tell scenes apart, dropped like MusicBrainz's generic tags. Electro,
# Synth-pop and Pop Rap land on R&B, house, drill and Afrobeats artists alike in the
# 2026-12 dump (The Internet, Prospa, Central Cee, Burna Boy); the others say what a
# record is for or how it's sung or played, not how it sounds. `artist_styles.parquet`
# counts records with a style not in this list: rebuild it after changing the list.
BROAD_STYLES = frozenset(
    {
        "Electro",
        "Synth-pop",
        "Pop Rap",
        "Soundtrack",
        "Score",
        "Theme",
        "Vocal",
        "Instrumental",
        "Holiday",
    }
)
