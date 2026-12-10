import json
import os
from pathlib import Path
import shutil
from typing import Any
import boto3
from botocore.client import Config
from celery import Celery
import httpx
import redis

from worker.pipeline.config import resolve_pipeline_config
from worker.pipeline.export import export_all_assets
from worker.pipeline.ingest import run_ingest
from worker.pipeline.sfm import run_sfm
from worker.pipeline.train import get_trainer

REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
API_BASE_URL = os.getenv("API_BASE_URL", "http://api:8000").rstrip("/")
API_KEY = os.getenv("API_KEY", "change-me-local-dev-key")
STORAGE_BACKEND = os.getenv("STORAGE_BACKEND", "s3").strip().lower()
LOCAL_STORAGE_DIR = Path(os.getenv("LOCAL_STORAGE_DIR", "/data/storage")).resolve()
S3_ENDPOINT = os.getenv("S3_ENDPOINT", "http://minio:9000")
S3_BUCKET = os.getenv("S3_BUCKET", "splat-assets")
S3_ACCESS_KEY = os.getenv("S3_ACCESS_KEY", "minioadmin")
S3_SECRET_KEY = os.getenv("S3_SECRET_KEY", "minioadmin")
S3_REGION = os.getenv("S3_REGION", "us-east-1")
WORK_ROOT = Path(os.getenv("WORKER_WORK_DIR", "/tmp/splat-tasks"))

celery_app = Celery("splat_worker", broker=REDIS_URL, backend=REDIS_URL)
celery_app.conf.task_acks_late = True
celery_app.conf.worker_prefetch_multiplier = 1


def _s3_client():
    return boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=S3_ACCESS_KEY,
        aws_secret_access_key=S3_SECRET_KEY,
        region_name=S3_REGION,
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )


def _local_storage_path(key: str, root: Path | None = None) -> Path:
    base = (root or LOCAL_STORAGE_DIR).resolve()
    target = (base / key).resolve()
    if not str(target).startswith(str(base)):
        raise ValueError(f"Path traversal blocked: {key}")
    return target


def _download_storage_key(key: str, dest: Path, s3=None, backend: str | None = None, local_root: Path | None = None) -> None:
    mode = (backend or STORAGE_BACKEND).strip().lower()
    if mode == "local":
        src = _local_storage_path(key, local_root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        return
    client = s3 or _s3_client()
    client.download_file(S3_BUCKET, key, str(dest))


def _upload_storage_key(src: Path, key: str, s3=None, backend: str | None = None, local_root: Path | None = None) -> None:
    mode = (backend or STORAGE_BACKEND).strip().lower()
    if mode == "local":
        dest = _local_storage_path(key, local_root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        return
    client = s3 or _s3_client()
    client.upload_file(str(src), S3_BUCKET, key)


class TaskReporter:
    """Publishes live logs/progress to Redis PubSub and persists state via Control Plane API."""

    def __init__(self, task_id: str) -> None:
        self.task_id = task_id
        self.redis = redis.Redis.from_url(REDIS_URL, decode_responses=True)
        self.channel = f"splat:task:{task_id}:events"
        self.headers = {"X-API-Key": API_KEY}

    def log(self, message: str) -> None:
        self.redis.publish(self.channel, json.dumps({"type": "log", "message": message}))

    def update(
        self,
        status: str,
        progress: float,
        stage_message: str | None = None,
        registered_images: int | None = None,
        splat_count: int | None = None,
        error_message: str | None = None,
    ) -> None:
        body: dict[str, Any] = {
            "status": status,
            "progress": round(float(progress), 2),
        }
        if stage_message is not None:
            body["stage_message"] = stage_message
        if registered_images is not None:
            body["registered_images"] = registered_images
        if splat_count is not None:
            body["splat_count"] = splat_count
        if error_message is not None:
            body["error_message"] = error_message

        self.redis.publish(self.channel, json.dumps({"type": "progress", **body}))
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(
                f"{API_BASE_URL}/api/v1/tasks/{self.task_id}/internal/progress",
                json=body,
                headers=self.headers,
            )
            resp.raise_for_status()

    def register_asset(
        self,
        kind: str,
        filename: str,
        s3_key: str,
        size_bytes: int,
        sha256: str,
    ) -> None:
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(
                f"{API_BASE_URL}/api/v1/tasks/{self.task_id}/internal/assets",
                json={
                    "kind": kind,
                    "filename": filename,
                    "s3_key": s3_key,
                    "size_bytes": size_bytes,
                    "sha256": sha256,
                },
                headers=self.headers,
            )
            resp.raise_for_status()


@celery_app.task(name="worker.tasks.run_splat_pipeline", bind=True)
def run_splat_pipeline(self, payload: dict[str, Any]) -> dict[str, Any]:
    task_id = payload["task_id"]
    image_keys: list[str] = payload["image_keys"]
    cfg = resolve_pipeline_config(
        preset_name=payload.get("preset", "balanced"),
        vram_profile=payload.get("vram_profile", os.getenv("DEFAULT_VRAM_PROFILE", "standard_8gb")),
        trainer_backend=payload.get("trainer_backend", os.getenv("TRAINER_BACKEND", "gsplat")),
        options=payload.get("options"),
    )

    reporter = TaskReporter(task_id)
    s3 = None if STORAGE_BACKEND == "local" else _s3_client()
    task_dir = WORK_ROOT / task_id
    raw_dir = task_dir / "raw"
    processed_dir = task_dir / "processed"
    output_dir = task_dir / "outputs"

    try:
        raw_dir.mkdir(parents=True, exist_ok=True)
        reporter.update("ingesting", 5.0, f"Loading {len(image_keys)} drone photos ({STORAGE_BACKEND})")

        for key in image_keys:
            dest = raw_dir / Path(key).name
            _download_storage_key(key, dest, s3=s3)

        # Stage 1: Ingest (JPG/DNG -> sRGB JPG, EXIF GPS, blur filter, VRAM-aware resize)
        ingest_res = run_ingest(
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            max_image_dim=cfg.effective_max_image_dim,
            blur_threshold=cfg.blur_threshold,
            log=reporter.log,
        )
        reporter.update(
            "sfm",
            15.0,
            f"Running COLMAP/GLOMAP SfM on {len(ingest_res.images)} images (GPS coverage {ingest_res.gps_coverage:.0%})",
        )

        # Stage 2: Structure-from-Motion
        sfm_res = run_sfm(
            images_dir=ingest_res.processed_dir,
            work_dir=task_dir,
            image_count=len(ingest_res.images),
            gps_coverage=ingest_res.gps_coverage,
            log=reporter.log,
        )
        reporter.update(
            "training",
            40.0,
            f"Training 3DGS ({cfg.trainer_backend}, {cfg.vram.name}, {cfg.iterations:,} iters)",
            registered_images=sfm_res.registered_images,
        )

        # Stage 3: 3DGS Training (gsplat by default; pluggable via TrainerBackend)
        trainer = get_trainer(cfg.trainer_backend)
        output_ply = output_dir / "scene.ply"

        def _on_train_progress(step: int, total: int, loss: float, gaussians: int) -> None:
            pct = 40.0 + (45.0 * step / max(total, 1))
            reporter.update(
                "training",
                pct,
                f"Step {step:,}/{total:,} | loss={loss:.4f} | {gaussians:,} Gaussians",
                splat_count=gaussians,
            )

        train_res = trainer.train(
            undistorted_dir=sfm_res.undistorted_dir,
            output_ply=output_ply,
            config=cfg,
            on_progress=_on_train_progress,
            log=reporter.log,
        )

        # Stage 4: Export (.ply, .spz, .splat, cameras.json, training.zip, thumbnail.jpg, metadata.json)
        reporter.update("exporting", 88.0, "Compressing .spz / .splat and uploading assets")
        assets, splat_count = export_all_assets(
            ply_path=train_res.ply_path,
            undistorted_dir=sfm_res.undistorted_dir,
            training_zip=sfm_res.training_zip,
            ingested_images=ingest_res.images,
            config=cfg,
            output_dir=output_dir,
            log=reporter.log,
        )

        for asset in assets:
            s3_key = f"tasks/{task_id}/outputs/{asset.filename}"
            _upload_storage_key(asset.path, s3_key, s3=s3)
            reporter.register_asset(
                kind=asset.kind,
                filename=asset.filename,
                s3_key=s3_key,
                size_bytes=asset.size_bytes,
                sha256=asset.sha256,
            )

        reporter.update(
            "completed",
            100.0,
            f"Completed ({splat_count:,} Gaussians, {sfm_res.registered_images} cameras)",
            registered_images=sfm_res.registered_images,
            splat_count=splat_count,
        )
        return {"task_id": task_id, "splat_count": splat_count, "assets": [a.filename for a in assets]}

    except Exception as exc:
        reporter.log(f"[error] Pipeline failed: {exc}")
        reporter.update("failed", 0.0, "Pipeline failed", error_message=str(exc))
        raise
    finally:
        shutil.rmtree(task_dir, ignore_errors=True)
