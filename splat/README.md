# Aalaapi-Sky Splat Service

A standalone, WebODM-inspired **3D Gaussian Splatting (3DGS)** processing service designed for integration with the **Aalaapi-Sky** application.

## Architecture

| Component | Directory | Responsibility |
| :--- | :--- | :--- |
| **Control Plane API** | `api/` | FastAPI REST & SSE service for projects, tasks, presigned S3 uploads, webhooks, and asset serving. |
| **GPU Worker** | `worker/` | Dockerized NVIDIA CUDA Celery worker executing Ingest (JPG/DNG + EXIF GPS) -> SfM (COLMAP + GLOMAP) -> 3DGS Training (`gsplat`, Apache-2.0) -> Export (`.ply`, `.spz`, `.splat`, `cameras.json`, `training.zip`, `thumbnail.jpg`). |
| **Web Console & Viewer** | `web/` | Vite + TypeScript WebODM-style task console and iframe-embeddable `/viewer/:taskId` 3DGS viewer. |
| **TypeScript SDK** | `sdk/` | Zero-dependency client (`sdk/client.ts`) for Aalaapi-Sky to submit drone photo sets, track live SSE progress, and embed the viewer. |

## Quickstart (Docker + NVIDIA GPU Host)

```bash
cp .env.example .env
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

- **Web Console & Viewer**: `http://localhost:3100` *(offset from NodeODM `3000`)*
- **API Docs (Swagger)**: `http://localhost:8100/docs` *(offset from WebODM `8000`)*
- **MinIO Console**: `http://localhost:9101` *(S3 API on `9100`, Redis on `6380`)*

## Quality Presets & VRAM Profiles

Defaults target **8 GB VRAM** (`standard_8gb`), with profiles for lower (4–6 GB) and higher (16–24 GB+) GPUs:

| VRAM Profile | Max Image Dim | Max Gaussians | SH Degree | Packed Mode |
| :--- | :---: | :---: | :---: | :---: |
| `low_4gb` | 1024 px | 300k | 2 | Yes |
| `low_6gb` | 1280 px | 500k | 2 | Yes |
| `standard_8gb` *(default)* | 1600 px | 1.0M | 3 | Yes |
| `high_16gb` | 2400 px | 2.5M | 3 | Yes |
| `ultra_24gb` | 3840 px | 5.0M | 3 | No |

| Preset | Training Iterations | Best For |
| :--- | :---: | :--- |
| `fast` | 7,000 | Rapid site preview |
| `balanced` *(default)* | 15,000 | Standard drone missions |
| `high` | 30,000 | Maximum architectural/terrain detail |

## Pluggable Trainer Backends

`gsplat` (Apache-2.0) is the default trainer so the service remains permissively licensed for commercial deployment. To add or switch trainers in the future, implement `TrainerBackend` in `worker/pipeline/train.py` and set `TRAINER_BACKEND`.
