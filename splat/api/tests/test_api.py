import io
from pathlib import Path
from typing import Any
import pytest
from httpx import ASGITransport, AsyncClient

from app.config import get_settings
from app.database import Base, engine
from app.main import app
from app.queue import TaskQueue, get_queue
from app.storage import LocalFileStorage, get_storage
from app.webhooks import sign_payload


class DummyQueue(TaskQueue):
    def __init__(self) -> None:
        self.enqueued: list[dict[str, Any]] = []
        self.revoked: list[str] = []

    def enqueue_splat_task(self, payload: dict[str, Any]) -> str:
        self.enqueued.append(payload)
        return f"celery-job-{len(self.enqueued)}"

    def revoke_task(self, celery_task_id: str) -> None:
        self.revoked.append(celery_task_id)


@pytest.fixture
async def client(tmp_path: Path):
    storage = LocalFileStorage(str(tmp_path / "storage"))
    queue = DummyQueue()
    app.dependency_overrides[get_storage] = lambda: storage
    app.dependency_overrides[get_queue] = lambda: queue

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)

    headers = {"X-API-Key": get_settings().api_key}
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test", headers=headers) as ac:
        yield ac, storage, queue

    app.dependency_overrides.clear()


async def test_health_and_auth(client):
    ac, _, _ = client
    r = await ac.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}

    r_unauth = await ac.get("/api/v1/projects", headers={"X-API-Key": "wrong"})
    assert r_unauth.status_code == 401


async def test_full_task_lifecycle_and_assets(client):
    ac, storage, queue = client

    # 1. Create project (idempotent by external_id)
    p1 = await ac.post("/api/v1/projects", json={"name": "Mission Alpha", "external_id": "sky-42"})
    assert p1.status_code == 201
    project_id = p1.json()["id"]

    p2 = await ac.post("/api/v1/projects", json={"name": "Mission Alpha", "external_id": "sky-42"})
    assert p2.json()["id"] == project_id

    # 2. Create task with default 8GB VRAM profile and gsplat trainer
    t_resp = await ac.post(
        "/api/v1/tasks",
        json={
            "project_id": project_id,
            "name": "North Roof Orbit",
            "preset": "balanced",
            "vram_profile": "standard_8gb",
            "trainer_backend": "gsplat",
        },
    )
    assert t_resp.status_code == 201
    task = t_resp.json()
    task_id = task["id"]
    assert task["vram_profile"] == "standard_8gb"
    assert task["trainer_backend"] == "gsplat"

    # 3. Commit fails before 3 images are uploaded
    bad_commit = await ac.post(f"/api/v1/tasks/{task_id}/commit")
    assert bad_commit.status_code == 400

    # 4. Upload 3 drone photos (JPG + DNG)
    files = [
        ("files", ("DJI_0001.JPG", io.BytesIO(b"\xff\xd8\xff\xd9"), "image/jpeg")),
        ("files", ("DJI_0002.JPG", io.BytesIO(b"\xff\xd8\xff\xd9"), "image/jpeg")),
        ("files", ("DJI_0003.DNG", io.BytesIO(b"II*\x00"), "image/x-adobe-dng")),
    ]
    up = await ac.post(f"/api/v1/tasks/{task_id}/upload", files=files)
    assert up.status_code == 200
    assert up.json()["image_count"] == 3

    # 5. Commit task -> enqueued to GPU worker
    commit = await ac.post(f"/api/v1/tasks/{task_id}/commit")
    assert commit.status_code == 200
    assert commit.json()["status"] == "queued"
    assert len(queue.enqueued) == 1
    assert queue.enqueued[0]["vram_profile"] == "standard_8gb"

    # 6. Worker reports progress & registers an asset
    storage.put_fileobj(f"tasks/{task_id}/outputs/scene.spz", io.BytesIO(b"SPZDATA"))
    reg = await ac.post(
        f"/api/v1/tasks/{task_id}/internal/assets",
        json={
            "kind": "spz",
            "filename": "scene.spz",
            "s3_key": f"tasks/{task_id}/outputs/scene.spz",
            "size_bytes": 7,
        },
    )
    assert reg.status_code == 200

    prog = await ac.post(
        f"/api/v1/tasks/{task_id}/internal/progress",
        json={"status": "completed", "progress": 100.0, "splat_count": 420000},
    )
    assert prog.status_code == 200
    assert prog.json()["splat_count"] == 420000

    # 7. Download asset
    dl = await ac.get(f"/api/v1/tasks/{task_id}/assets/scene.spz")
    assert dl.status_code == 200
    assert dl.content == b"SPZDATA"


def test_webhook_hmac_signature():
    sig = sign_payload(b'{"event":"task.completed"}', "top-secret")
    assert sig.startswith("sha256=")
    assert len(sig) == len("sha256=") + 64
