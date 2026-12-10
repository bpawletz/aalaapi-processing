"""Export trained 3DGS .ply into .spz (Niantic), .splat (32-byte web), cameras.json, metadata.json, and thumbnail.jpg."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Callable
import numpy as np
from PIL import Image
from plyfile import PlyData

from worker.pipeline.colmap_io import load_colmap_scene, qvec_to_rotmat
from worker.pipeline.config import EffectivePipelineConfig
from worker.pipeline.ingest import ImageMetadata

SH_C0 = 0.28209479177387814


@dataclass
class ExportedAsset:
    kind: str
    filename: str
    path: Path
    size_bytes: int
    sha256: str


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def convert_ply_to_splat(ply_path: Path, splat_path: Path) -> int:
    """Convert standard 3DGS .ply into sorted 32-byte-per-splat .splat binary format."""
    ply = PlyData.read(str(ply_path))
    v = ply["vertex"].data
    n = len(v)
    if n == 0:
        raise ValueError("PLY file contains 0 Gaussians")

    xyz = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float32)
    scales = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=-1).astype(np.float32))
    opacity_logits = v["opacity"].astype(np.float32)
    opacities = 1.0 / (1.0 + np.exp(-np.clip(opacity_logits, -30.0, 30.0)))

    # Sort descending by visual importance (volume * opacity) for progressive web streaming
    importance = np.prod(scales, axis=-1) * opacities
    order = np.argsort(-importance)

    xyz = xyz[order]
    scales = scales[order]
    opacities = opacities[order]

    f_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=-1).astype(np.float32)[order]
    rgb = np.clip(0.5 + SH_C0 * f_dc, 0.0, 1.0)
    rgba = np.empty((n, 4), dtype=np.uint8)
    rgba[:, :3] = np.round(rgb * 255.0).astype(np.uint8)
    rgba[:, 3] = np.round(np.clip(opacities, 0.0, 1.0) * 255.0).astype(np.uint8)

    rot = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=-1).astype(np.float32)[order]
    rot_norm = np.linalg.norm(rot, axis=-1, keepdims=True)
    rot = rot / np.maximum(rot_norm, 1e-8)
    rot_u8 = np.clip(np.round(rot * 128.0 + 128.0), 0, 255).astype(np.uint8)

    # Pack 32 bytes per splat: xyz (12B) + scales (12B) + rgba (4B) + rot (4B)
    splat_dtype = np.dtype(
        [
            ("pos", "<f4", (3,)),
            ("scale", "<f4", (3,)),
            ("color", "u1", (4,)),
            ("rot", "u1", (4,)),
        ]
    )
    buf = np.empty(n, dtype=splat_dtype)
    buf["pos"] = xyz
    buf["scale"] = scales
    buf["color"] = rgba
    buf["rot"] = rot_u8

    splat_path.parent.mkdir(parents=True, exist_ok=True)
    splat_path.write_bytes(buf.tobytes())
    return n


def convert_ply_to_spz(ply_path: Path, spz_path: Path, log: Callable[[str], None] = print) -> bool:
    """Convert .ply to Niantic compressed .spz (~10x smaller for web streaming)."""
    try:
        import spz
    except ImportError:
        log("[export] Niantic 'spz' package not installed; skipping .spz export")
        return False

    try:
        if hasattr(spz, "load_splat_from_ply"):
            cloud = spz.load_splat_from_ply(str(ply_path))
        elif hasattr(spz, "load_ply"):
            cloud = spz.load_ply(str(ply_path))
        else:
            log("[export] Unsupported 'spz' API (no load_splat_from_ply/load_ply); skipping .spz export")
            return False

        spz_path.parent.mkdir(parents=True, exist_ok=True)
        spz.save_spz(cloud, spz.PackOptions(), str(spz_path)) if hasattr(spz, "PackOptions") else spz.save_spz(str(spz_path), cloud)
        return spz_path.exists()
    except TypeError:
        try:
            spz.save_spz(str(spz_path), cloud)
            return spz_path.exists()
        except Exception as exc:
            log(f"[export] .spz export failed ({exc}); falling back to .splat/.ply")
            return False
    except Exception as exc:
        log(f"[export] .spz export failed ({exc}); falling back to .splat/.ply")
        return False


def export_cameras_json(sparse_dir: Path, out_path: Path) -> list[dict]:
    scene = load_colmap_scene(sparse_dir)
    cameras_out = []
    for idx, img in enumerate(scene.images):
        cam = scene.cameras[img.camera_id]
        R = qvec_to_rotmat(img.qvec)
        # Camera center in world coordinates: C = -R^T * t
        pos = (-R.T @ img.tvec).tolist()
        cameras_out.append(
            {
                "id": idx,
                "img_name": img.name,
                "width": cam.width,
                "height": cam.height,
                "position": [round(float(x), 5) for x in pos],
                "rotation": [[round(float(c), 6) for c in row] for row in R.T.tolist()],
                "fx": round(cam.fx, 3),
                "fy": round(cam.fy, 3),
            }
        )
    out_path.write_text(json.dumps(cameras_out, indent=2), encoding="utf-8")
    return cameras_out


def export_all_assets(
    ply_path: Path,
    undistorted_dir: Path,
    training_zip: Path,
    ingested_images: list[ImageMetadata],
    config: EffectivePipelineConfig,
    output_dir: Path,
    log: Callable[[str], None] = print,
) -> tuple[list[ExportedAsset], int]:
    output_dir.mkdir(parents=True, exist_ok=True)
    assets: list[ExportedAsset] = []

    def _register(kind: str, path: Path) -> None:
        assets.append(
            ExportedAsset(
                kind=kind,
                filename=path.name,
                path=path,
                size_bytes=path.stat().st_size,
                sha256=sha256_file(path),
            )
        )

    # 1. Full precision .ply
    _register("ply", ply_path)

    # 2. Compressed .spz (primary web format)
    spz_path = output_dir / "scene.spz"
    if convert_ply_to_spz(ply_path, spz_path, log=log):
        _register("spz", spz_path)
        ratio = ply_path.stat().st_size / max(spz_path.stat().st_size, 1)
        log(f"[export] Wrote {spz_path.name} ({spz_path.stat().st_size / 1e6:.2f} MB, {ratio:.1f}x smaller than .ply)")

    # 3. Standard 32-byte .splat (universal fallback web format)
    splat_path = output_dir / "scene.splat"
    splat_count = convert_ply_to_splat(ply_path, splat_path)
    _register("splat", splat_path)
    log(f"[export] Wrote {splat_path.name} ({splat_count:,} Gaussians)")

    # 4. cameras.json
    cameras_path = output_dir / "cameras.json"
    cameras = export_cameras_json(undistorted_dir / "sparse" / "0", cameras_path)
    _register("cameras", cameras_path)

    # 5. training.zip (WebODM-compatible COLMAP archive)
    if training_zip.exists():
        _register("training_zip", training_zip)

    # 6. Preview thumbnail from middle registered drone view
    if cameras:
        mid_img = undistorted_dir / "images" / cameras[len(cameras) // 2]["img_name"]
        if mid_img.exists():
            thumb_path = output_dir / "thumbnail.jpg"
            with Image.open(mid_img) as im:
                im.thumbnail((640, 360), Image.Resampling.LANCZOS)
                im.convert("RGB").save(thumb_path, format="JPEG", quality=85)
            _register("thumbnail", thumb_path)

    # 7. metadata.json (bounding box, GPS centroid, pipeline configuration)
    ply = PlyData.read(str(ply_path))
    v = ply["vertex"].data
    gps_lats = [m.gps_lat for m in ingested_images if m.gps_lat is not None]
    gps_lons = [m.gps_lon for m in ingested_images if m.gps_lon is not None]
    gps_alts = [m.gps_alt for m in ingested_images if m.gps_alt is not None]

    metadata = {
        "splat_count": splat_count,
        "registered_cameras": len(cameras),
        "preset": config.preset.name,
        "vram_profile": config.vram.name,
        "trainer_backend": config.trainer_backend,
        "bounds": {
            "min": [float(v["x"].min()), float(v["y"].min()), float(v["z"].min())],
            "max": [float(v["x"].max()), float(v["y"].max()), float(v["z"].max())],
        },
        "gps_centroid": {
            "lat": sum(gps_lats) / len(gps_lats) if gps_lats else None,
            "lon": sum(gps_lons) / len(gps_lons) if gps_lons else None,
            "alt": sum(gps_alts) / len(gps_alts) if gps_alts else None,
        },
    }
    meta_path = output_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    _register("metadata", meta_path)

    return assets, splat_count
