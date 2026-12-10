import enum
import uuid
from datetime import datetime, timezone
from sqlalchemy import DateTime, Enum, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _uuid() -> str:
    return str(uuid.uuid4())


class TaskStatus(str, enum.Enum):
    CREATED = "created"
    UPLOADING = "uploading"
    QUEUED = "queued"
    INGESTING = "ingesting"
    SFM = "sfm"
    TRAINING = "training"
    EXPORTING = "exporting"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"


class QualityPreset(str, enum.Enum):
    FAST = "fast"
    BALANCED = "balanced"
    HIGH = "high"


class VramProfile(str, enum.Enum):
    LOW_4GB = "low_4gb"
    LOW_6GB = "low_6gb"
    STANDARD_8GB = "standard_8gb"
    HIGH_16GB = "high_16gb"
    ULTRA_24GB = "ultra_24gb"


class AssetKind(str, enum.Enum):
    PLY = "ply"
    SPZ = "spz"
    SPLAT = "splat"
    CAMERAS = "cameras"
    TRAINING_ZIP = "training_zip"
    THUMBNAIL = "thumbnail"
    METADATA = "metadata"


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    external_id: Mapped[str | None] = mapped_column(String(200), unique=True, nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    tasks: Mapped[list["Task"]] = relationship(
        back_populates="project", cascade="all, delete-orphan"
    )


class Task(Base):
    __tablename__ = "tasks"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    project_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    preset: Mapped[QualityPreset] = mapped_column(
        Enum(QualityPreset), default=QualityPreset.BALANCED, nullable=False
    )
    vram_profile: Mapped[VramProfile] = mapped_column(
        Enum(VramProfile), default=VramProfile.STANDARD_8GB, nullable=False
    )
    trainer_backend: Mapped[str] = mapped_column(String(64), default="gsplat", nullable=False)
    options_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)

    status: Mapped[TaskStatus] = mapped_column(
        Enum(TaskStatus), default=TaskStatus.CREATED, nullable=False, index=True
    )
    stage_message: Mapped[str | None] = mapped_column(String(500), nullable=True)
    progress: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)

    image_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    registered_images: Mapped[int | None] = mapped_column(Integer, nullable=True)
    splat_count: Mapped[int | None] = mapped_column(Integer, nullable=True)

    celery_task_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    webhook_url: Mapped[str | None] = mapped_column(String(1024), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    project: Mapped[Project] = relationship(back_populates="tasks")
    assets: Mapped[list["TaskAsset"]] = relationship(
        back_populates="task", cascade="all, delete-orphan"
    )


class TaskAsset(Base):
    __tablename__ = "task_assets"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    task_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False, index=True
    )
    kind: Mapped[AssetKind] = mapped_column(Enum(AssetKind), nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    s3_key: Mapped[str] = mapped_column(String(1024), nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    task: Mapped[Task] = relationship(back_populates="assets")
