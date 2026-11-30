"""Apple Music catalog access. The client lives in `kwamz_core.apple` (shared with the
song resolver); this module re-exports it for the API."""

from kwamz_core.apple import (
    API_BASE,
    CHART_LIMIT,
    MUSIC_GENRE_ID,
    REFRESH_MARGIN_S,
    SEARCH_LIMIT,
    TOKEN_LIFETIME_S,
    VIEW_LIMIT,
    AppleMusicClient,
    AppleMusicUnavailable,
    DeveloperTokenProvider,
)

__all__ = [
    "API_BASE",
    "CHART_LIMIT",
    "MUSIC_GENRE_ID",
    "REFRESH_MARGIN_S",
    "SEARCH_LIMIT",
    "TOKEN_LIFETIME_S",
    "VIEW_LIMIT",
    "AppleMusicClient",
    "AppleMusicUnavailable",
    "DeveloperTokenProvider",
]
