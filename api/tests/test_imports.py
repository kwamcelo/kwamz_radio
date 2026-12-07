import json
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast
from uuid import UUID

import httpx
import psycopg
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from kwamz_api.db import create_pool
from kwamz_api.imports import ThreadImportJobs
from kwamz_pipeline.imports.job import run_import, upload_key
from kwamz_pipeline.r2 import DirStore
from kwamz_pipeline.testing.exports import (
    APPLE_DIR,
    SPOTIFY_DIR,
    USER_KEY,
    FakeResolver,
    apple_zip,
    spotify_zip,
)

from .conftest import User


@dataclass
class FakeJobs:
    submitted: list[UUID] = field(default_factory=list)
    resumed: int = 0

    def submit(self, import_id: UUID) -> None:
        self.submitted.append(import_id)

    def resume(self) -> None:
        self.resumed += 1

    def close(self) -> None:
        pass


@pytest.fixture
def store(tmp_path: Path) -> DirStore:
    return DirStore(tmp_path / "store")


@pytest.fixture
def jobs() -> FakeJobs:
    return FakeJobs()


@pytest.fixture
def uploads(make_client: Callable[..., TestClient], store: DirStore, jobs: FakeJobs) -> TestClient:
    return make_client(import_store=store, import_jobs=jobs)


def upload(client: TestClient, user: User, path: Path, consent: str = "true") -> httpx.Response:
    with path.open("rb") as f:
        return client.post(
            "/imports",
            headers=user.headers,
            files={"file": (path.name, f, "application/zip")},
            data={"consent": consent},
        )


def test_upload_stores_only_the_history_and_queues_a_job(
    uploads: TestClient, user: User, store: DirStore, jobs: FakeJobs, tmp_path: Path
) -> None:
    response = upload(uploads, user, apple_zip(tmp_path))
    assert response.status_code == 202, response.text
    body = response.json()
    assert (body["source"], body["status"], body["summary"]) == ("apple", "pending", None)
    import_id = UUID(body["id"])
    assert jobs.submitted == [import_id]

    assert store.list_keys("exports/uploads/") == [upload_key(import_id)]
    with zipfile.ZipFile(store.root / upload_key(import_id)) as z:
        names = sorted(z.namelist())
    # Play Activity, and Daily Tracks to fill in its artists; nothing else.
    assert [n.rsplit("/", 1)[-1] for n in names] == [
        "Apple Music - Play History Daily Tracks.csv",
        "Apple Music Play Activity.csv",
    ]


def test_status_after_processing(
    uploads: TestClient,
    user: User,
    store: DirStore,
    jobs: FakeJobs,
    db_url: str,
    tmp_path: Path,
) -> None:
    body = upload(uploads, user, spotify_zip(tmp_path)).json()
    import_id = UUID(body["id"])
    with psycopg.connect(db_url) as conn:
        run_import(
            conn,
            import_id,
            None,
            resolver=FakeResolver(),
            user_key=USER_KEY,
            store=store,
            workdir=tmp_path / "work",
        )
    status = uploads.get(f"/imports/{import_id}", headers=user.headers).json()
    assert status["status"] == "done"
    assert status["summary"] == "8 plays, 88% matched, 88% playable"
    assert (status["total_rows"], status["matched_rows"], status["playable_rows"]) == (8, 7, 7)
    assert status["error"] is None and status["finished_at"] is not None
    assert store.list_keys("exports/uploads/") == []

    listed = uploads.get("/imports", headers=user.headers).json()
    assert [i["id"] for i in listed] == [str(import_id)]


def test_consent_is_required(
    uploads: TestClient, user: User, jobs: FakeJobs, tmp_path: Path
) -> None:
    response = upload(uploads, user, spotify_zip(tmp_path), consent="false")
    assert response.status_code == 400
    assert "consent" in response.json()["detail"]
    assert jobs.submitted == []


def test_not_an_export(uploads: TestClient, user: User, tmp_path: Path) -> None:
    junk = tmp_path / "junk.zip"
    junk.write_text("not a zip")
    assert upload(uploads, user, junk).status_code == 400

    other = tmp_path / "other.zip"
    with zipfile.ZipFile(other, "w") as z:
        z.writestr("photos/cat.jpg", b"meow")
    response = upload(uploads, user, other)
    assert response.status_code == 400
    assert "No Spotify" in response.json()["detail"]


def test_mixed_export_must_be_split(uploads: TestClient, user: User, tmp_path: Path) -> None:
    both = tmp_path / "both.zip"
    with zipfile.ZipFile(both, "w") as z:
        for root in (SPOTIFY_DIR, APPLE_DIR):
            for file in root.rglob("*"):
                if file.is_file():
                    z.write(file, file.relative_to(root).as_posix())
    response = upload(uploads, user, both)
    assert response.status_code == 400
    assert "one at a time" in response.json()["detail"]


def test_too_large(uploads: TestClient, user: User, store: DirStore, tmp_path: Path) -> None:
    cast(FastAPI, uploads.app).state.max_upload_bytes = 100
    assert upload(uploads, user, spotify_zip(tmp_path)).status_code == 413
    assert store.list_keys("") == []


def test_uploads_off_without_storage(
    make_client: Callable[..., TestClient], user: User, tmp_path: Path
) -> None:
    client = make_client(settings={"r2_bucket": "", "imports_store_dir": None})
    assert upload(client, user, spotify_zip(tmp_path)).status_code == 503


def test_imports_need_a_token_and_are_private(
    uploads: TestClient, new_user: Callable[[], User], tmp_path: Path
) -> None:
    owner, other = new_user(), new_user()
    assert uploads.get("/imports").status_code == 401
    assert uploads.post("/imports").status_code == 401
    import_id = upload(uploads, owner, spotify_zip(tmp_path)).json()["id"]
    assert uploads.get(f"/imports/{import_id}", headers=other.headers).status_code == 404
    assert uploads.get("/imports", headers=other.headers).json() == []


def test_interrupted_jobs_are_resumed_on_startup(jobs: FakeJobs, uploads: TestClient) -> None:
    assert jobs.resumed == 1


def test_upload_page(make_client: Callable[..., TestClient]) -> None:
    client = make_client(
        settings={
            "supabase_url": "https://test.supabase.co",
            "supabase_publishable_key": "sb_publishable_</script>x",
        }
    )
    response = client.get("/upload")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    page = response.text
    assert "I agree" in page
    # Same sign-in options as the app; no email links.
    assert 'for (const provider of ["apple", "google"])' in page
    assert "signInWithOtp" not in page
    assert "__CONFIG__" not in page
    config = page.split("const CONFIG = ", 1)[1].split(";\n", 1)[0]
    assert "</script>" not in config
    assert json.loads(config)["supabaseUrl"] == "https://test.supabase.co"
    assert "/upload" not in client.get("/openapi.json").json()["paths"]


def test_thread_worker_processes_an_upload(
    uploads: TestClient, user: User, store: DirStore, db_url: str, tmp_path: Path
) -> None:
    import_id = UUID(upload(uploads, user, apple_zip(tmp_path)).json()["id"])
    with create_pool(db_url) as pool:
        worker = ThreadImportJobs(pool, store, lambda _conn: FakeResolver(), USER_KEY)
        worker.submit(import_id).result(timeout=30)
        worker.close()
    status = uploads.get(f"/imports/{import_id}", headers=user.headers).json()
    assert (status["status"], status["summary"]) == ("done", "6 plays, 100% matched, 83% playable")
