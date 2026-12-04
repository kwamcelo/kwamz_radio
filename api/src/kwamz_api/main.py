from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from psycopg_pool import ConnectionPool

from kwamz_api.apple import AppleMusicClient, DeveloperTokenProvider
from kwamz_api.auth import TokenVerifier
from kwamz_api.db import create_pool
from kwamz_api.generators import load_generator
from kwamz_api.generators.item2vec import close_searches
from kwamz_api.generators.methods import METHODS
from kwamz_api.imports import ImportJobs, ThreadImportJobs, store_from_settings
from kwamz_api.radio_checks import RadioChecks
from kwamz_api.routes import (
    events,
    feedback,
    imports,
    me,
    operation_id,
    radio_checks,
    radios,
    search,
)
from kwamz_api.routes.upload_page import render_upload_page
from kwamz_api.routes.upload_page import router as upload_page_router
from kwamz_api.settings import Settings, get_settings
from kwamz_core.radio import GeneratorDeps, RadioGenerator
from kwamz_core.resolver import SongResolver
from kwamz_pipeline.r2 import ObjectStore


def create_app(
    settings: Settings | None = None,
    *,
    token_verifier: TokenVerifier | None = None,
    apple: AppleMusicClient | None = None,
    generator: RadioGenerator | None = None,
    radio_checks_service: RadioChecks | None = None,
    import_store: ObjectStore | None = None,
    import_jobs: ImportJobs | None = None,
) -> FastAPI:
    """Build the app. Collaborators default to ones built from settings; tests pass fakes."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.pool.open()
        jobs: ImportJobs | None = app.state.import_jobs
        try:
            if jobs is not None:
                jobs.resume()
            yield
        finally:
            if jobs is not None:
                jobs.close()
            close_searches()
            app.state.pool.close()

    app = FastAPI(
        title="kwamz_radio API",
        version="0.1.0",
        lifespan=lifespan,
        generate_unique_id_function=operation_id,
    )
    app.state.pool = create_pool(settings.database_url)
    app.state.token_verifier = token_verifier or (
        TokenVerifier.from_jwks(settings.supabase_jwks_url, settings.supabase_issuer)
        if settings.supabase_url
        else TokenVerifier.unconfigured()
    )
    app.state.apple = apple or _apple_from_settings(settings)
    deps = GeneratorDeps(pool=app.state.pool, catalog=app.state.apple)
    app.state.generator = generator or load_generator(settings.radio_generator, deps)
    app.state.radio_checks = radio_checks_service or (
        RadioChecks(settings.radio_checks_dir, deps, METHODS) if settings.dev_tools else None
    )

    app.state.import_store = import_store or store_from_settings(settings)
    app.state.import_jobs = import_jobs or _import_jobs_from_settings(
        settings, app.state.pool, app.state.import_store, app.state.apple
    )
    app.state.max_upload_bytes = settings.max_upload_mb * 1024**2
    app.state.upload_page = render_upload_page(settings)

    @app.get("/health", tags=["health"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    for module in (search, radios, events, feedback, me, imports, radio_checks):
        app.include_router(module.router)
    app.include_router(upload_page_router)
    return app


def _import_jobs_from_settings(
    settings: Settings,
    pool: ConnectionPool,
    store: ObjectStore | None,
    apple: AppleMusicClient | None,
) -> ImportJobs | None:
    """Imports need somewhere to store files, Apple Music (to resolve songs) and the
    user hash key; without any of them uploads are refused."""
    if store is None or apple is None or not settings.listenbrainz_user_hash_key:
        return None
    catalog = apple
    return ThreadImportJobs(
        pool,
        store,
        lambda conn: SongResolver(conn, catalog),
        settings.listenbrainz_user_hash_key.encode(),
    )


def _apple_from_settings(settings: Settings) -> AppleMusicClient | None:
    key_path = settings.apple_musickit_private_key_path
    if not (settings.apple_team_id and settings.apple_musickit_key_id and key_path):
        return None
    tokens = DeveloperTokenProvider(
        settings.apple_team_id, settings.apple_musickit_key_id, key_path.read_text()
    )
    return AppleMusicClient(tokens, settings.apple_music_storefront)


app = create_app()
