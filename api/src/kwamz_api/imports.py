"""Background processing of uploaded exports.

Uploads are processed one at a time in a single worker thread inside the API process
(the resolver is rate-limited by MusicBrainz anyway). On startup, imports left
`pending` or `processing` by a restart are queued again. This assumes one API instance;
several would need a proper job queue.
"""

import logging
import tempfile
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Protocol
from uuid import UUID

import psycopg
from psycopg_pool import ConnectionPool

from kwamz_api.settings import Settings
from kwamz_pipeline.imports.job import Resolver, run_import
from kwamz_pipeline.r2 import DirStore, ObjectStore, R2Uploader

log = logging.getLogger(__name__)


class ImportJobs(Protocol):
    def submit(self, import_id: UUID) -> object: ...

    def resume(self) -> None:
        """Queue imports interrupted by a restart."""
        ...

    def close(self) -> None: ...


def store_from_settings(settings: Settings) -> ObjectStore | None:
    if settings.r2_bucket and settings.r2_endpoint:
        return R2Uploader.connect(
            endpoint=settings.r2_endpoint,
            access_key_id=settings.r2_access_key_id,
            secret_access_key=settings.r2_secret_access_key,
            bucket=settings.r2_bucket,
        )
    if settings.imports_store_dir is not None:
        return DirStore(settings.imports_store_dir)
    return None


class ThreadImportJobs:
    def __init__(
        self,
        pool: ConnectionPool,
        store: ObjectStore,
        make_resolver: Callable[[psycopg.Connection], Resolver],
        user_key: bytes,
    ) -> None:
        self._pool = pool
        self._store = store
        self._make_resolver = make_resolver
        self._user_key = user_key
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="imports")

    def submit(self, import_id: UUID) -> Future[None]:
        return self._executor.submit(self._run, import_id)

    def resume(self) -> None:
        with self._pool.connection() as conn:
            rows = conn.execute(
                "select id from imports where status in ('pending', 'processing')"
                " and r2_key is not null order by created_at"
            ).fetchall()
        for (import_id,) in rows:
            self.submit(import_id)

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _run(self, import_id: UUID) -> None:
        try:
            with (
                self._pool.connection() as conn,
                tempfile.TemporaryDirectory(prefix="kwamz-import-") as tmp,
            ):
                status = run_import(
                    conn,
                    import_id,
                    None,
                    resolver=self._make_resolver(conn),
                    user_key=self._user_key,
                    store=self._store,
                    workdir=Path(tmp),
                )
            log.info("import %s: %s", import_id, status)
        except Exception:
            log.exception("import %s crashed", import_id)
