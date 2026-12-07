"""Listening-history export uploads (C2). The web page at /upload uses these."""

import tempfile
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID

from fastapi import File, Form, HTTPException, Request, UploadFile, status

from kwamz_api.auth import UserId
from kwamz_api.db import Conn
from kwamz_api.imports import ImportJobs
from kwamz_api.routes import make_router
from kwamz_api.schemas import Import, ImportProgress
from kwamz_core.resolver import MatchReport
from kwamz_pipeline.imports.archive import ExportError, find_export_files, write_minimal_zip
from kwamz_pipeline.imports.job import upload_key
from kwamz_pipeline.r2 import ObjectStore

router = make_router("imports")

IMPORT_COLUMNS = (
    "id, source, status, total_rows, matched_rows, playable_rows, error, stats,"
    " created_at, finished_at"
)
_CHUNK = 1024 * 1024


def _to_import(row: tuple[Any, ...]) -> Import:
    id_, source, status_, total, matched, playable, error, stats, created, finished = row
    summary = None
    if status_ == "done" and total is not None:
        summary = MatchReport(total=total, matched=matched or 0, on_apple=playable or 0).summary()
    progress = stats.get("progress") if status_ == "processing" else None
    return Import(
        id=id_,
        source=source,
        status=status_,
        total_rows=total,
        matched_rows=matched,
        playable_rows=playable,
        summary=summary,
        progress=ImportProgress.model_validate(progress) if progress else None,
        error=error if status_ == "failed" else None,
        created_at=created,
        finished_at=finished,
    )


def _save_upload(file: UploadFile, dest: Path, max_bytes: int) -> None:
    size = 0
    with dest.open("wb") as out:
        while chunk := file.file.read(_CHUNK):
            size += len(chunk)
            if size > max_bytes:
                raise HTTPException(
                    status.HTTP_413_CONTENT_TOO_LARGE,
                    f"The file is larger than {max_bytes // 1024**2} MB.",
                )
            out.write(chunk)


@router.post(
    "/imports",
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        400: {"description": "No consent, or not a Spotify / Apple export"},
        413: {"description": "Too large"},
        503: {"description": "Uploads are not configured"},
    },
)
def create_import(
    request: Request,
    conn: Conn,
    user_id: UserId,
    file: Annotated[UploadFile, File(description="The export ZIP as downloaded.")],
    consent: Annotated[
        bool, Form(description="The uploader agreed to the consent text on the upload page.")
    ],
) -> Import:
    """Upload a Spotify Extended Streaming History or Apple Media Services ZIP.

    Only the listening-history files are kept from the ZIP; it is processed in the
    background (poll `GET /imports/{import_id}`)."""
    if not consent:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, "Please agree to the consent text to upload."
        )
    store: ObjectStore | None = request.app.state.import_store
    jobs: ImportJobs | None = request.app.state.import_jobs
    if store is None or jobs is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Uploads are not configured")
    max_bytes = request.app.state.max_upload_bytes

    with tempfile.TemporaryDirectory(prefix="kwamz-upload-") as tmp:
        raw = Path(tmp) / "upload.zip"
        _save_upload(file, raw, max_bytes)
        try:
            found = find_export_files(raw)
        except ExportError as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
        finally:
            raw.unlink(missing_ok=True)  # the rest of the export is never kept
        if not found.sources:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                "No Spotify Extended Streaming History or Apple Music Play Activity was found"
                " in that ZIP.",
            )
        if len(found.sources) > 1:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                "That ZIP has both Spotify and Apple history; please upload them one at a time.",
            )
        [source] = found.sources
        minimal = Path(tmp) / "history.zip"
        try:
            write_minimal_zip(found, source, minimal)
        except ExportError as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc

        row = conn.execute(
            "insert into imports (user_id, source, consent_at) values (%s, %s, now()) returning id",
            (user_id, str(source)),
        ).fetchone()
        assert row is not None
        import_id: UUID = row[0]
        key = upload_key(import_id)
        store.upload(minimal, key)

    created = conn.execute(
        f"update imports set r2_key = %s where id = %s returning {IMPORT_COLUMNS}",
        (key, import_id),
    ).fetchone()
    assert created is not None
    conn.commit()  # the worker reads the row on its own connection
    jobs.submit(import_id)
    return _to_import(created)


@router.get("/imports")
def list_imports(conn: Conn, user_id: UserId) -> list[Import]:
    """The user's uploads, newest first."""
    rows = conn.execute(
        f"select {IMPORT_COLUMNS} from imports where user_id = %s order by created_at desc",
        (user_id,),
    ).fetchall()
    return [_to_import(r) for r in rows]


@router.get("/imports/{import_id}", responses={404: {"description": "Not found"}})
def get_import(conn: Conn, user_id: UserId, import_id: UUID) -> Import:
    row = conn.execute(
        f"select {IMPORT_COLUMNS} from imports where id = %s and user_id = %s",
        (import_id, user_id),
    ).fetchone()
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Import not found")
    return _to_import(row)
