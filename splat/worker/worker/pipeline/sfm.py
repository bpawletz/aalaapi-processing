from dataclasses import dataclass
import shutil
import subprocess
from pathlib import Path
from typing import Callable
import zipfile


@dataclass
class SfmResult:
    undistorted_dir: Path
    sparse_dir: Path
    training_zip: Path
    registered_images: int


def _run_cmd(cmd: list[str], log: Callable[[str], None]) -> None:
    log(f"[sfm] Running: {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        stripped = line.rstrip()
        if stripped:
            log(f"[sfm] {stripped}")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (exit {rc}): {' '.join(cmd)}")


def _count_registered_images(sparse_model_dir: Path) -> int:
    images_bin = sparse_model_dir / "images.bin"
    if not images_bin.exists():
        return 0
    import struct

    with images_bin.open("rb") as f:
        (num_reg,) = struct.unpack("<Q", f.read(8))
    return int(num_reg)


def _package_training_zip(undistorted_dir: Path, zip_path: Path) -> Path:
    """Create a WebODM-compatible COLMAP training bundle (images/ + sparse/0/)."""
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for sub in ("images", "sparse"):
            base = undistorted_dir / sub
            if not base.exists():
                continue
            for file_path in base.rglob("*"):
                if file_path.is_file():
                    zf.write(file_path, arcname=file_path.relative_to(undistorted_dir).as_posix())
    return zip_path


def _count_pose_priors(db_path: Path) -> int:
    if not db_path.exists():
        return 0
    import sqlite3

    try:
        with sqlite3.connect(str(db_path)) as conn:
            cur = conn.execute("SELECT COUNT(*) FROM pose_priors")
            row = cur.fetchone()
            return int(row[0]) if row else 0
    except Exception:
        return 0


def run_sfm(
    images_dir: Path,
    work_dir: Path,
    image_count: int,
    gps_coverage: float,
    log: Callable[[str], None] = print,
) -> SfmResult:
    if not shutil.which("colmap"):
        raise RuntimeError(
            "COLMAP binary not found on PATH. Run the worker inside the Docker GPU image (Dockerfile.gpu)."
        )

    sfm_dir = work_dir / "sfm"
    db_path = sfm_dir / "database.db"
    raw_sparse = sfm_dir / "sparse_raw"
    undistorted_dir = work_dir / "undistorted"
    sfm_dir.mkdir(parents=True, exist_ok=True)
    raw_sparse.mkdir(parents=True, exist_ok=True)
    undistorted_dir.mkdir(parents=True, exist_ok=True)

    # 1. GPU SIFT Feature Extraction
    _run_cmd(
        [
            "colmap",
            "feature_extractor",
            "--database_path",
            str(db_path),
            "--image_path",
            str(images_dir),
            "--ImageReader.camera_model",
            "OPENCV",
            "--ImageReader.single_camera_per_folder",
            "1",
            "--SiftExtraction.use_gpu",
            "1",
        ],
        log,
    )

    # 2. Feature Matching:
    # Always use GPU exhaustive_matcher for <= 250 images (fast ~2-5s on GPU and handles oblique/night captures best),
    # and only use spatial_matcher when database.db actually contains pose_priors.
    pose_prior_count = _count_pose_priors(db_path)
    if image_count > 250 and gps_coverage >= 0.8 and pose_prior_count >= 3:
        log(f"[sfm] Using GPS spatial_matcher ({pose_prior_count} pose priors, EXIF GPS coverage: {gps_coverage:.0%})")
        _run_cmd(
            [
                "colmap",
                "spatial_matcher",
                "--database_path",
                str(db_path),
                "--SiftMatching.use_gpu",
                "1",
            ],
            log,
        )
    else:
        log(
            f"[sfm] Using GPU exhaustive_matcher ({image_count} images, {pose_prior_count} DB pose priors, EXIF GPS: {gps_coverage:.0%})"
        )
        _run_cmd(
            [
                "colmap",
                "exhaustive_matcher",
                "--database_path",
                str(db_path),
                "--SiftMatching.use_gpu",
                "1",
            ],
            log,
        )

    # 3. Mapping: prefer GLOMAP (fast global SfM), fall back to incremental COLMAP mapper
    used_glomap = False
    if shutil.which("glomap"):
        try:
            _run_cmd(
                [
                    "glomap",
                    "mapper",
                    "--database_path",
                    str(db_path),
                    "--image_path",
                    str(images_dir),
                    "--output_path",
                    str(raw_sparse),
                ],
                log,
            )
            used_glomap = True
        except Exception as exc:
            log(f"[sfm] GLOMAP failed ({exc}); falling back to COLMAP incremental mapper")

    best_model = raw_sparse / "0"
    reg_count = _count_registered_images(best_model) if best_model.exists() else 0

    if not used_glomap or reg_count < max(3, int(0.6 * image_count)):
        if used_glomap:
            log(
                f"[sfm] GLOMAP registered {reg_count}/{image_count} images; retrying with COLMAP mapper"
            )
            shutil.rmtree(raw_sparse, ignore_errors=True)
            raw_sparse.mkdir(parents=True, exist_ok=True)
        _run_cmd(
            [
                "colmap",
                "mapper",
                "--database_path",
                str(db_path),
                "--image_path",
                str(images_dir),
                "--output_path",
                str(raw_sparse),
            ],
            log,
        )
        best_model = raw_sparse / "0"
        reg_count = _count_registered_images(best_model)

    if reg_count < 3:
        raise RuntimeError(
            f"SfM reconstruction registered only {reg_count}/{image_count} images. "
            "Ensure drone photos have sufficient overlap (70%+) and oblique/orbit angles."
        )

    # 4. Undistort to PINHOLE camera model for 3DGS training
    _run_cmd(
        [
            "colmap",
            "image_undistorter",
            "--image_path",
            str(images_dir),
            "--input_path",
            str(best_model),
            "--output_path",
            str(undistorted_dir),
            "--output_type",
            "COLMAP",
        ],
        log,
    )

    # COLMAP image_undistorter writes sparse directly into undistorted/sparse; normalize to sparse/0
    sparse_root = undistorted_dir / "sparse"
    sparse_zero = sparse_root / "0"
    if not sparse_zero.exists():
        sparse_zero.mkdir(parents=True, exist_ok=True)
        for fname in ("cameras.bin", "images.bin", "points3D.bin"):
            src = sparse_root / fname
            if src.exists():
                shutil.move(str(src), str(sparse_zero / fname))

    training_zip = _package_training_zip(undistorted_dir, work_dir / "training.zip")
    log(f"[sfm] Registered {reg_count}/{image_count} images; packaged {training_zip.name}")

    return SfmResult(
        undistorted_dir=undistorted_dir,
        sparse_dir=sparse_zero,
        training_zip=training_zip,
        registered_images=reg_count,
    )
