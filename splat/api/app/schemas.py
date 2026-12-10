from datetime import datetime
from typing import Any
from pydantic import BaseModel, Field

from app.models import AssetKind, QualityPreset, TaskStatus, VramProfile


class ProjectCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    external_id: str | None = Field(default=None, max_length=200)


class ProjectOut(BaseModel):
    id: str
    name: str
    external_id: str | None
    created_at: datetime

    model_config = {"from_attributes": True}


class TaskCreate(BaseModel):
    project_id: str
    name: str = Field(..., min_length=1, max_length=200)
    preset: QualityPreset = QualityPreset.BALANCED
    vram_profile: VramProfile = VramProfile.STANDARD_8GB
    trainer_backend: str = Field(default="gsplat", pattern="^(gsplat|opensplat)$")
    options: dict[str, Any] = Field(default_factory=dict)
    webhook_url: str | None = None


class UploadUrlRequest(BaseModel):
    filenames: list[str] = Field(..., min_length=1, max_length=5000)


class PresignedUploadItem(BaseModel):
    filename: str
    s3_key: str
    upload_url: str


class UploadUrlResponse(BaseModel):
    task_id: str
    uploads: list[PresignedUploadItem]


class TaskAssetOut(BaseModel):
    id: str
    kind: AssetKind
    filename: str
    size_bytes: int
    sha256: str | None
    download_url: str


class TaskOut(BaseModel):
    id: str
    project_id: str
    name: str
    preset: QualityPreset
    vram_profile: VramProfile
    trainer_backend: str
    options: dict[str, Any]
    status: TaskStatus
    stage_message: str | None
    progress: float
    image_count: int
    registered_images: int | None
    splat_count: int | None
    webhook_url: str | None
    error_message: str | None
    viewer_url: str
    assets: list[TaskAssetOut]
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None


class InternalProgressUpdate(BaseModel):
    status: TaskStatus
    progress: float = Field(..., ge=0.0, le=100.0)
    stage_message: str | None = None
    registered_images: int | None = None
    splat_count: int | None = None
    error_message: str | None = None


class InternalAssetRegister(BaseModel):
    kind: AssetKind
    filename: str
    s3_key: str
    size_bytes: int = Field(..., ge=0)
    sha256: str | None = None
