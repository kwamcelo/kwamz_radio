from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Read from the environment (and `.env` at the repo root when run from there)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://kwamz:kwamz@localhost:54322/kwamz_radio"

    # Supabase Auth. Tokens are verified against the project's JWKS.
    supabase_url: str = ""

    # Apple Music developer token (ES256, signed with the MusicKit .p8 key).
    apple_team_id: str = ""
    apple_musickit_key_id: str = ""
    apple_musickit_private_key_path: Path | None = None
    apple_music_storefront: str = "ca"

    # Which RadioGenerator builds radios: "dummy" (default), "item2vec" (tuned with
    # ITEM2VEC_* variables, see kwamz_api.generators.item2vec), "package.module:factory",
    # or "" for none.
    radio_generator: str = "dummy"

    # Export uploads (C2). The web upload page signs in with Supabase in the browser.
    supabase_publishable_key: str = ""
    # Where uploads, plays and sessions go: R2 when configured, else `imports_store_dir`
    # (local dev). With neither, uploads are refused.
    r2_endpoint: str = ""
    r2_access_key_id: str = ""
    r2_secret_access_key: str = ""
    r2_bucket: str = ""
    imports_store_dir: Path | None = None
    # Same key as B1, so app users and ListenBrainz users are hashed alike.
    listenbrainz_user_hash_key: str = ""
    max_upload_mb: int = 1024

    # Dev tools: radio checks (/dev/radio-checks), results saved in `radio_checks_dir`.
    # Off unless DEV_TOOLS=1: the routes answer 404.
    dev_tools: bool = False
    radio_checks_dir: Path = Path("data/radio-checks")

    @field_validator("imports_store_dir", mode="before")
    @classmethod
    def _empty_is_unset(cls, value: object) -> object:
        # `IMPORTS_STORE_DIR=` in .env means "not set", not the current directory.
        return None if value == "" else value

    @property
    def supabase_issuer(self) -> str:
        return f"{self.supabase_url.rstrip('/')}/auth/v1"

    @property
    def supabase_jwks_url(self) -> str:
        return f"{self.supabase_issuer}/.well-known/jwks.json"


@lru_cache
def get_settings() -> Settings:
    return Settings()
