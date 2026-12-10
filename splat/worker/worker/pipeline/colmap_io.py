"""Minimal binary reader for COLMAP undistorted PINHOLE sparse reconstructions."""

from dataclasses import dataclass
from pathlib import Path
import struct
import numpy as np


CAMERA_MODEL_PARAMS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
}


@dataclass
class ColmapCamera:
    camera_id: int
    model: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float


@dataclass
class ColmapImage:
    image_id: int
    camera_id: int
    name: str
    qvec: np.ndarray  # [qw, qx, qy, qz] world-to-camera
    tvec: np.ndarray  # [tx, ty, tz] world-to-camera


@dataclass
class ColmapScene:
    cameras: dict[int, ColmapCamera]
    images: list[ColmapImage]
    points_xyz: np.ndarray  # (N, 3) float32
    points_rgb: np.ndarray  # (N, 3) float32 in [0, 1]


def qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    w, x, y, z = qvec
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
            [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
            [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
        ],
        dtype=np.float32,
    )


def read_cameras_binary(path: Path) -> dict[int, ColmapCamera]:
    cameras: dict[int, ColmapCamera] = {}
    with path.open("rb") as f:
        (num_cameras,) = struct.unpack("<Q", f.read(8))
        for _ in range(num_cameras):
            cam_id, model_id, width, height = struct.unpack("<iiQQ", f.read(24))
            model_name, num_params = CAMERA_MODEL_PARAMS.get(model_id, ("UNKNOWN", 4))
            params = struct.unpack(f"<{num_params}d", f.read(8 * num_params))
            if model_name == "PINHOLE":
                fx, fy, cx, cy = params[0], params[1], params[2], params[3]
            elif model_name in {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"}:
                fx = fy = params[0]
                cx, cy = params[1], params[2]
            else:
                fx, fy, cx, cy = params[0], params[1], params[2], params[3]
            cameras[cam_id] = ColmapCamera(
                camera_id=cam_id,
                model=model_name,
                width=int(width),
                height=int(height),
                fx=float(fx),
                fy=float(fy),
                cx=float(cx),
                cy=float(cy),
            )
    return cameras


def read_images_binary(path: Path) -> list[ColmapImage]:
    images: list[ColmapImage] = []
    with path.open("rb") as f:
        (num_images,) = struct.unpack("<Q", f.read(8))
        for _ in range(num_images):
            header = struct.unpack("<idddddddi", f.read(64))
            image_id = header[0]
            qvec = np.array(header[1:5], dtype=np.float32)
            tvec = np.array(header[5:8], dtype=np.float32)
            camera_id = header[8]

            name_bytes = bytearray()
            while True:
                ch = f.read(1)
                if ch == b"\x00" or not ch:
                    break
                name_bytes.extend(ch)
            name = name_bytes.decode("utf-8")

            (num_points2d,) = struct.unpack("<Q", f.read(8))
            f.seek(num_points2d * 24, 1)  # skip (x, y, point3d_id)
            images.append(
                ColmapImage(
                    image_id=image_id,
                    camera_id=camera_id,
                    name=name,
                    qvec=qvec,
                    tvec=tvec,
                )
            )
    return images


def read_points3d_binary(path: Path) -> tuple[np.ndarray, np.ndarray]:
    xyz_list = []
    rgb_list = []
    with path.open("rb") as f:
        (num_points,) = struct.unpack("<Q", f.read(8))
        for _ in range(num_points):
            _, x, y, z, r, g, b, _ = struct.unpack("<QdddBBBd", f.read(43))
            (track_len,) = struct.unpack("<Q", f.read(8))
            f.seek(track_len * 8, 1)
            xyz_list.append((x, y, z))
            rgb_list.append((r / 255.0, g / 255.0, b / 255.0))
    return (
        np.asarray(xyz_list, dtype=np.float32),
        np.asarray(rgb_list, dtype=np.float32),
    )


def load_colmap_scene(sparse_dir: Path) -> ColmapScene:
    cameras = read_cameras_binary(sparse_dir / "cameras.bin")
    images = read_images_binary(sparse_dir / "images.bin")
    xyz, rgb = read_points3d_binary(sparse_dir / "points3D.bin")
    return ColmapScene(cameras=cameras, images=images, points_xyz=xyz, points_rgb=rgb)
