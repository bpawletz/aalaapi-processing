import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncGenerator

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Response, UploadFile, status
from fastapi.responses import StreamingResponse
import redis.asyncio as aioredis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.auth import verify_api_key
from app.config import get_settings
from app.database import get_db
from app.models import Project, Task, TaskAsset, TaskStatus
from app.queue import TaskQueue, event_channel, get_queue
from app.schemas import (
    InternalAssetRegister,
    InternalProgressUpdate,
    PresignedUploadItem,
    TaskAssetOut,
    TaskCreate,
    TaskOut,
    UploadUrlRequest,
    UploadUrlResponse,
)
from app.storage import ALLOWED_IMAGE_EXTENSIONS, StorageBackend, get_storage, sanitize_filename
from app.webhooks import deliver_webhook

router = APIRouter(
    prefix="/api/v1/tasks",
    tags=["tasks"],
    dependencies=[Depends(verify_api_key)],
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _serialize_task(task: Task) -> TaskOut:
    settings = get_settings()
    try:
        options = json.loads(task.options_json or "{}")
    except json.JSONDecodeError:
        options = {}

    assets = [
        TaskAssetOut(
            id=a.id,
            kind=a.kind,
            filename=a.filename,
            size_bytes=a.size_bytes,
            sha256=a.sha256,
            download_url=f"/api/v1/tasks/{task.id}/assets/{a.filename}",
        )
        for a in (task.assets or [])
    ]

    return TaskOut(
        id=task.id,
        project_id=task.project_id,
        name=task.name,
        preset=task.preset,
        vram_profile=task.vram_profile,
        trainer_backend=task.trainer_backend,
        options=options,
        status=task.status,
        stage_message=task.stage_message,
        progress=task.progress,
        image_count=task.image_count,
        registered_images=task.registered_images,
        splat_count=task.splat_count,
        webhook_url=task.webhook_url,
        error_message=task.error_message,
        viewer_url=f"{settings.viewer_base_url.rstrip('/')}/viewer/{task.id}",
        assets=assets,
        created_at=task.created_at,
        started_at=task.started_at,
        completed_at=task.completed_at,
    )


async def _load_task(db: AsyncSession, task_id: str) -> Task:
    stmt = select(Task).options(selectinload(Task.assets)).where(Task.id == task_id)
    task = await db.scalar(stmt)
    if not task:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found")
    return task


@router.post("", response_model=TaskOut, status_code=status.HTTP_201_CREATED)
async def create_task(
    body: TaskCreate,
    db: AsyncSession = Depends(get_db),
) -> TaskOut:
    project = await db.get(Project, body.project_id)
    if not project:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found")

    task = Task(
        project_id=body.project_id,
        name=body.name,
        preset=body.preset,
        vram_profile=body.vram_profile,
        trainer_backend=body.trainer_backend,
        options_json=json.dumps(body.options),
        webhook_url=body.webhook_url,
        status=TaskStatus.CREATED,
    )
    db.add(task)
    await db.commit()
    loaded = await _load_task(db, task.id)
    return _serialize_task(loaded)


@router.get("", response_model=list[TaskOut])
async def list_tasks(
    project_id: str | None = None,
    db: AsyncSession = Depends(get_db),
) -> list[TaskOut]:
    stmt = select(Task).options(selectinload(Task.assets)).order_by(Task.created_at.desc())
    if project_id:
        stmt = stmt.where(Task.project_id == project_id)
    result = await db.scalars(stmt)
    return [_serialize_task(t) for t in result.all()]


@router.get("/{task_id}", response_model=TaskOut)
async def get_task(task_id: str, db: AsyncSession = Depends(get_db)) -> TaskOut:
    task = await _load_task(db, task_id)
    return _serialize_task(task)


@router.post("/{task_id}/upload-urls", response_model=UploadUrlResponse)
async def request_upload_urls(
    task_id: str,
    body: UploadUrlRequest,
    db: AsyncSession = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
) -> UploadUrlResponse:
    task = await _load_task(db, task_id)
    if task.status not in {TaskStatus.CREATED, TaskStatus.UPLOADING}:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot upload images while task is in state '{task.status.value}'",
        )

    uploads: list[PresignedUploadItem] = []
    for raw_name in body.filenames:
        clean = sanitize_filename(raw_name)
        ext = Path(clean).suffix.lower()
        if ext not in ALLOWED_IMAGE_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported file extension for {clean!r}. Allowed: {sorted(ALLOWED_IMAGE_EXTENSIONS)}",
            )
        s3_key = f"tasks/{task.id}/images/{clean}"
        url = storage.create_presigned_put_url(s3_key)
        uploads.append(PresignedUploadItem(filename=clean, s3_key=s3_key, upload_url=url))

    task.status = TaskStatus.UPLOADING
    await db.commit()
    return UploadUrlResponse(task_id=task.id, uploads=uploads)


@router.post("/{task_id}/upload", response_model=TaskOut)
async def upload_images_direct(
    task_id: str,
    files: list[UploadFile] = File(...),
    db: AsyncSession = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
) -> TaskOut:
    task = await _load_task(db, task_id)
    if task.status not in {TaskStatus.CREATED, TaskStatus.UPLOADING}:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Cannot upload images while task is in state '{task.status.value}'",
        )

    uploaded = 0
    for f in files:
        if not f.filename:
            continue
        clean = sanitize_filename(f.filename)
        ext = Path(clean).suffix.lower()
        if ext not in ALLOWED_IMAGE_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported file extension for {clean!r}",
            )
        s3_key = f"tasks/{task.id}/images/{clean}"
        storage.put_fileobj(s3_key, f.file)
        uploaded += 1

    keys = storage.list_keys(f"tasks/{task.id}/images/")
    task.image_count = len(keys)
    task.status = TaskStatus.UPLOADING
    await db.commit()
    loaded = await _load_task(db, task.id)
    return _serialize_task(loaded)


@router.post("/{task_id}/commit", response_model=TaskOut)
async def commit_task(
    task_id: str,
    db: AsyncSession = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
    queue: TaskQueue = Depends(get_queue),
) -> TaskOut:
    task = await _load_task(db, task_id)
    if task.status not in {TaskStatus.CREATED, TaskStatus.UPLOADING}:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Task cannot be committed from state '{task.status.value}'",
        )

    keys = storage.list_keys(f"tasks/{task.id}/images/")
    if len(keys) < 3:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"At least 3 drone photos are required to reconstruct a splat (found {len(keys)}).",
        )

    task.image_count = len(keys)
    task.status = TaskStatus.QUEUED
    task.stage_message = "Queued for GPU processing"
    task.progress = 0.0

    payload = {
        "task_id": task.id,
        "preset": task.preset.value,
        "vram_profile": task.vram_profile.value,
        "trainer_backend": task.trainer_backend,
        "options": json.loads(task.options_json or "{}"),
        "image_keys": keys,
    }
    task.celery_task_id = queue.enqueue_splat_task(payload)
    await db.commit()
    loaded = await _load_task(db, task.id)
    return _serialize_task(loaded)


@router.post("/{task_id}/cancel", response_model=TaskOut)
async def cancel_task(
    task_id: str,
    db: AsyncSession = Depends(get_db),
    queue: TaskQueue = Depends(get_queue),
) -> TaskOut:
    task = await _load_task(db, task_id)
    if task.status in {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELED}:
        return _serialize_task(task)

    if task.celery_task_id:
        queue.revoke_task(task.celery_task_id)

    task.status = TaskStatus.CANCELED
    task.stage_message = "Canceled by user"
    task.completed_at = _utcnow()
    await db.commit()
    loaded = await _load_task(db, task.id)
    return _serialize_task(loaded)


@router.delete("/{task_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_task(
    task_id: str,
    db: AsyncSession = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
    queue: TaskQueue = Depends(get_queue),
) -> Response:
    task = await _load_task(db, task_id)
    if task.celery_task_id and task.status not in {
        TaskStatus.COMPLETED,
        TaskStatus.FAILED,
        TaskStatus.CANCELED,
    }:
        queue.revoke_task(task.celery_task_id)

    storage.delete_prefix(f"tasks/{task.id}/")
    await db.delete(task)
    await db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{task_id}/assets/{filename}")
async def download_asset(
    task_id: str,
    filename: str,
    db: AsyncSession = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
) -> Response:
    task = await _load_task(db, task_id)
    asset = next((a for a in task.assets if a.filename == filename), None)
    if not asset:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Asset not found")

    data = storage.get_bytes(asset.s3_key)
    media_type = "application/octet-stream"
    if filename.endswith(".json"):
        media_type = "application/json"
    elif filename.endswith(".jpg") or filename.endswith(".jpeg"):
        media_type = "image/jpeg"
    elif filename.endswith(".zip"):
        media_type = "application/zip"

    return Response(
        content=data,
        media_type=media_type,
        headers={
            "Content-Disposition": f'inline; filename="{filename}"',
            "Cache-Control": "public, max-age=3600",
        },
    )


@router.get("/{task_id}/events")
async def stream_task_events(
    task_id: str,
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    task = await _load_task(db, task_id)
    settings = get_settings()

    async def event_generator() -> AsyncGenerator[str, None]:
        initial = {
            "type": "snapshot",
            "status": task.status.value,
            "progress": task.progress,
            "stage_message": task.stage_message,
        }
        yield f"data: {json.dumps(initial)}\n\n"

        if task.status in {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELED}:
            return

        client = aioredis.from_url(settings.redis_url, decode_responses=True)
        pubsub = client.pubsub()
        await pubsub.subscribe(event_channel(task_id))
        try:
            while True:
                msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=15.0)
                if msg and msg.get("type") == "message":
                    data_str = msg["data"]
                    yield f"data: {data_str}\n\n"
                    try:
                        parsed = json.loads(data_str)
                        if parsed.get("status") in {"completed", "failed", "canceled"}:
                            break
                    except json.JSONDecodeError:
                        pass
                else:
                    yield ": keepalive\n\n"
                    await asyncio.sleep(0.1)
        finally:
            await pubsub.unsubscribe(event_channel(task_id))
            await pubsub.aclose()
            await client.aclose()

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.post("/{task_id}/internal/progress", response_model=TaskOut, include_in_schema=False)
async def internal_update_progress(
    task_id: str,
    body: InternalProgressUpdate,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
) -> TaskOut:
    task = await _load_task(db, task_id)
    prev_status = task.status

    task.status = body.status
    task.progress = body.progress
    if body.stage_message is not None:
        task.stage_message = body.stage_message
    if body.registered_images is not None:
        task.registered_images = body.registered_images
    if body.splat_count is not None:
        task.splat_count = body.splat_count
    if body.error_message is not None:
        task.error_message = body.error_message

    if task.started_at is None and body.status in {
        TaskStatus.INGESTING,
        TaskStatus.SFM,
        TaskStatus.TRAINING,
        TaskStatus.EXPORTING,
    }:
        task.started_at = _utcnow()

    if body.status in {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELED}:
        task.completed_at = _utcnow()

    await db.commit()
    loaded = await _load_task(db, task.id)
    serialized = _serialize_task(loaded)

    if task.webhook_url and prev_status != body.status:
        event_type = (
            "task.completed"
            if body.status == TaskStatus.COMPLETED
            else "task.failed"
            if body.status == TaskStatus.FAILED
            else "task.stage_changed"
        )
        background_tasks.add_task(
            deliver_webhook,
            task.webhook_url,
            event_type,
            serialized.model_dump(mode="json"),
        )

    return serialized


@router.post("/{task_id}/internal/assets", response_model=TaskAssetOut, include_in_schema=False)
async def internal_register_asset(
    task_id: str,
    body: InternalAssetRegister,
    db: AsyncSession = Depends(get_db),
) -> TaskAssetOut:
    task = await _load_task(db, task_id)
    asset = TaskAsset(
        task_id=task.id,
        kind=body.kind,
        filename=body.filename,
        s3_key=body.s3_key,
        size_bytes=body.size_bytes,
        sha256=body.sha256,
    )
    db.add(asset)
    await db.commit()
    await db.refresh(asset)
    return TaskAssetOut(
        id=asset.id,
        kind=asset.kind,
        filename=asset.filename,
        size_bytes=asset.size_bytes,
        sha256=asset.sha256,
        download_url=f"/api/v1/tasks/{task.id}/assets/{asset.filename}",
    )
