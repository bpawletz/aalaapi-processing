# Aalaapi Processing (WebODM / NodeODM + 3DGS Splat Service)

Unified local NVIDIA GPU processing stack for **Aalaapi-Sky**, combining **WebODM / NodeODM** photogrammetry (`:8000` / `:3000`) and the **3D Gaussian Splatting (3DGS) Splat Service** (`:8100` / `:3100`) under one Docker Compose project (`-p webodm`) and one WSL2 Debian keepalive.

## Zero-Risk Consolidations
- **Shared Broker (`valkey`):** WebODM uses Redis DB `/0` and Splat uses Redis DB `/1` — no duplicate Redis container.
- **Shared Local Volume (`STORAGE_BACKEND=local`):** `splat-api` and `splat-worker` share `/data/storage` directly — no MinIO container and no duplicated S3 photo copies. (`STORAGE_BACKEND=s3` remains supported for remote cloud GPU deployments.)
- **Independent CUDA Images:** `splat-worker` stays on its own `nvidia/cuda:12.4.1-devel-ubuntu22.04` image so upstream WebODM/NodeODX updates never break PyTorch/`gsplat`.

## Quick Start

```powershell
# Launch BOTH WebODM/NodeODM + 3DGS Splat Service:
.\start.ps1 -Profile all

# Launch ONLY 3DGS Splat Service (broker + splat-api + splat-web + splat-worker):
.\start.ps1 -Profile splat

# Launch ONLY WebODM + NodeODM:
.\start.ps1 -Profile webodm

# Launch ONLY GPU NodeODM (:3000):
.\start.ps1 -Profile nodeonly

# Check all endpoints & GPU status:
.\status.ps1

# Stop all containers cleanly:
.\stop.ps1
```

## Service Ports
| Service | Port | URL |
| :--- | :---: | :--- |
| NodeODM / NodeODX API | `3000` | `http://127.0.0.1:3000/info` |
| WebODM Web UI | `8000` | `http://localhost:8000` |
| 3DGS Splat API | `8100` | `http://127.0.0.1:8100/docs` |
| 3DGS Splat Viewer | `3100` | `http://127.0.0.1:3100` |
