"""Request/response models. These define the public API contract (api/openapi.json)."""

from datetime import datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, StringConstraints

from kwamz_core.radio import SeedStrategy
from kwamz_core.songs import Song, SongId

type ProviderPreference = Literal["auto", "apple", "youtube"]
type PlaybackProvider = Literal["apple", "youtube"]
type EventType = Literal[
    "play_start",
    "progress",
    "pause",
    "seek",
    "skip",
    "complete",
    "like",
    "unlike",
    "add_to_library",
    "ban",
    "start_radio_from",
    "unavailable",
]
type RadioPosition = Annotated[int, Field(ge=0, le=19)]

MAX_EVENT_BATCH = 500


class SearchResults(BaseModel):
    songs: list[Song]


class CreateRadio(BaseModel):
    seed_song_id: SongId
    parent_radio_id: UUID | None = Field(
        default=None, description='Set for "keep going": continues this radio.'
    )


class RadioTrack(BaseModel):
    position: RadioPosition
    song: Song
    liked: bool = Field(default=False, description="The current user has liked this song.")
    banned: bool = Field(default=False, description="The current user has banned this song.")


class Radio(BaseModel):
    id: UUID
    seed_song: Song
    parent_radio_id: UUID | None
    model_version: str
    seed_strategy: SeedStrategy
    created_at: datetime
    tracks: list[RadioTrack]


class EventIn(BaseModel):
    id: UUID | None = Field(
        default=None, description="Client-generated id; resending the same id is a no-op."
    )
    song_id: SongId
    radio_id: UUID | None = None
    type: EventType
    provider: PlaybackProvider | None = None
    position_ms: Annotated[int, Field(ge=0)] | None = None
    radio_position: RadioPosition | None = None
    client_ts: datetime
    payload: dict[str, Any] = {}


class EventBatchResult(BaseModel):
    received: int
    inserted: int = Field(description="Excludes events whose id was already stored.")


class Me(BaseModel):
    id: UUID
    provider_preference: ProviderPreference
    consent_at: datetime | None
    created_at: datetime


class MeUpdate(BaseModel):
    provider_preference: ProviderPreference


type ImportSource = Literal["spotify", "apple"]
type ImportStatus = Literal["pending", "processing", "done", "failed"]


class ImportProgress(BaseModel):
    songs_done: int
    songs_total: int


class Import(BaseModel):
    """One uploaded listening-history export and how far it got."""

    id: UUID
    source: ImportSource
    status: ImportStatus
    total_rows: int | None = Field(description="Music plays found in the export.")
    matched_rows: int | None = Field(description="Plays resolved to a song.")
    playable_rows: int | None = Field(description="Plays resolved to a song on Apple Music.")
    summary: str | None = Field(
        description='When done, e.g. "18,432 plays, 87% matched, 74% playable".'
    )
    progress: ImportProgress | None = Field(description="Songs resolved so far, while processing.")
    error: str | None = Field(description="Why it failed, for the uploader.")
    created_at: datetime
    finished_at: datetime | None


class CreateRadioCheck(BaseModel):
    seed_song_id: SongId
    songs_per_radio: Annotated[int, Field(ge=1, le=20)] = 20
    tester_id: UUID | None = Field(
        default=None,
        description="A tester's check (from POST /dev/radio-checks/testers): always the "
        "same two methods, 10 songs each, made without the owner's playlists, likes or "
        "bans; songs_per_radio is ignored.",
    )


class TesterConsent(BaseModel):
    """A tester accepted the consent text. The name is kept only in the consent file."""

    first_name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    last_name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    consent_text: str = Field(
        min_length=1,
        description="The text the tester accepted; its SHA-256 is saved with the consent.",
    )


class Tester(BaseModel):
    id: UUID = Field(description="The tester's random ID; their checks carry it, not the name.")


class CheckRadio(BaseModel):
    label: str = Field(description='"Radio 1", "Radio 2", ...: which method made it is hidden.')
    tracks: list[Song]
    short_by: int = Field(description="How many songs this radio couldn't find.")


class RadioCheck(BaseModel):
    """A blind comparison of radio methods from one seed (dev tools only)."""

    id: UUID
    seed_song: Song
    songs_per_radio: int
    radios: list[CheckRadio]
    votes: dict[SongId, bool] = Field(
        description="Similar to the seed, per song; one vote counts in every radio with it."
    )


class Vote(BaseModel):
    similar: bool
