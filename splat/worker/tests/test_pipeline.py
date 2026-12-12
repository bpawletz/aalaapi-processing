from pathlib import Path
import numpy as np
from PIL import Image
import pytest

from worker.pipeline.config import resolve_pipeline_config
from worker.pipeline.export import convert_ply_to_splat
from worker.pipeline.ingest import compute_sharpness, run_ingest
from worker.pipeline.train import _write_3dgs_ply, get_trainer


def test_vram_profiles_and_8gb_default():
    cfg_default = resolve_pipeline_config()
    assert cfg_default.vram.name == "standard_8gb"
    assert cfg_default.effective_max_image_dim == 1600
    assert cfg_default.max_gaussians == 1_000_000
    assert cfg_default.packed is True
    assert cfg_default.trainer_backend == "gsplat"

    cfg_4gb = resolve_pipeline_config(preset_name="fast", vram_profile="low_4gb")
    assert cfg_4gb.effective_max_image_dim == 768
    assert cfg_4gb.max_gaussians == 300_000
    assert cfg_4gb.sh_degree == 2

    cfg_24gb = resolve_pipeline_config(preset_name="high", vram_profile="ultra_24gb")
    assert cfg_24gb.effective_max_image_dim == 3840
    assert cfg_24gb.max_gaussians == 5_000_000
    assert cfg_24gb.packed is False


def test_trainer_registry():
    assert get_trainer("gsplat").name == "gsplat"
    assert get_trainer("opensplat").name == "opensplat"
    with pytest.raises(ValueError):
        get_trainer("nonexistent")


def test_ingest_resizing_and_blur_filter(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    proc_dir = tmp_path / "processed"
    raw_dir.mkdir()

    # Create 3 sharp high-frequency images and 1 completely flat/blurry image
    rng = np.random.default_rng(123)
    for i in range(3):
        arr = rng.integers(0, 255, size=(600, 800, 3), dtype=np.uint8)
        Image.fromarray(arr).save(raw_dir / f"DJI_{i:04d}.jpg")

    flat = np.full((600, 800, 3), 128, dtype=np.uint8)
    assert compute_sharpness(flat) == 0.0
    Image.fromarray(flat).save(raw_dir / "DJI_BLURRY.jpg")

    res = run_ingest(raw_dir, proc_dir, max_image_dim=400, blur_threshold=20.0, log=lambda _: None)
    assert len(res.images) == 3
    assert "DJI_BLURRY.jpg" in res.rejected_files
    assert all(max(m.width, m.height) == 400 for m in res.images)


def test_ply_to_splat_conversion_roundtrip(tmp_path: Path):
    ply_path = tmp_path / "test.ply"
    splat_path = tmp_path / "test.splat"

    n = 12
    means = np.linspace(-1.0, 1.0, n * 3, dtype=np.float32).reshape(n, 3)
    scales = np.full((n, 3), -2.0, dtype=np.float32)
    quats = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n, 1))
    opacities = np.linspace(-1.0, 2.0, n, dtype=np.float32)
    sh0 = np.zeros((n, 1, 3), dtype=np.float32)
    shN = np.zeros((n, 0, 3), dtype=np.float32)

    _write_3dgs_ply(ply_path, means, scales, quats, opacities, sh0, shN)
    count = convert_ply_to_splat(ply_path, splat_path)
    assert count == n
    assert splat_path.stat().st_size == n * 32


def test_layer2_nodeodm_gpu_guard(monkeypatch):
    from worker import tasks

    # 1. Standalone mode (unreachable URL) returns immediately without blocking
    waited = tasks._wait_for_nodeodm_idle(None, nodeodm_url="http://127.0.0.1:1", poll_interval=0.1, max_wait_seconds=1.0)
    assert waited == 0.0

    # 2. Busy once, then idle on second check -> waits one poll interval and logs
    calls = {"n": 0}
    logs = []
    updates = []

    class DummyReporter:
        def log(self, msg):
            logs.append(msg)

        def update(self, status, progress, stage_message=None, **kwargs):
            updates.append((status, progress, stage_message))

    def fake_busy(_url):
        calls["n"] += 1
        return (True, "task-odm-12345678") if calls["n"] == 1 else (False, None)

    monkeypatch.setattr(tasks, "_is_nodeodm_busy", fake_busy)
    waited2 = tasks._wait_for_nodeodm_idle(
        DummyReporter(),
        nodeodm_url="http://node-odx-1:3000",
        poll_interval=0.1,
        max_wait_seconds=2.0,
    )
    assert waited2 >= 0.1
    assert calls["n"] == 2
    assert any("Waiting for active NodeODM GPU task" in m for m in logs)
    assert any(u[0] == "queued" for u in updates)

