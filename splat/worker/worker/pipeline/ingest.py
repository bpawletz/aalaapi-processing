from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable
import cv2
import exifread
import numpy as np
from PIL import Image, ImageOps


@dataclass
class ImageMetadata:
    filename: str
    width: int
    height: int
    gps_lat: float | None = None
    gps_lon: float | None = None
    gps_alt: float | None = None
    camera_make: str | None = None
    camera_model: str | None = None
    focal_length_mm: float | None = None
    sharpness: float = 0.0


@dataclass
class IngestResult:
    processed_dir: Path
    images: list[ImageMetadata]
    rejected_files: list[str]
    gps_coverage: float


def _ratio_to_float(ratio) -> float:
    return float(ratio.num) / float(ratio.den) if ratio.den else 0.0


def _dms_to_decimal(values, ref: str) -> float:
    deg = _ratio_to_float(values[0])
    minutes = _ratio_to_float(values[1])
    seconds = _ratio_to_float(values[2])
    decimal = deg + (minutes / 60.0) + (seconds / 3600.0)
    if ref.upper() in {"S", "W"}:
        decimal = -decimal
    return decimal


def extract_exif_metadata(image_path: Path) -> dict:
    meta: dict = {
        "gps_lat": None,
        "gps_lon": None,
        "gps_alt": None,
        "camera_make": None,
        "camera_model": None,
        "focal_length_mm": None,
    }
    try:
        with image_path.open("rb") as f:
            tags = exifread.process_file(f, details=False)
    except Exception:
        return meta

    lat_tag = tags.get("GPS GPSLatitude")
    lat_ref = tags.get("GPS GPSLatitudeRef")
    lon_tag = tags.get("GPS GPSLongitude")
    lon_ref = tags.get("GPS GPSLongitudeRef")
    alt_tag = tags.get("GPS GPSAltitude")
    alt_ref = tags.get("GPS GPSAltitudeRef")

    if lat_tag and lat_ref and lon_tag and lon_ref:
        try:
            meta["gps_lat"] = _dms_to_decimal(lat_tag.values, str(lat_ref.values))
            meta["gps_lon"] = _dms_to_decimal(lon_tag.values, str(lon_ref.values))
        except Exception:
            pass

    if alt_tag:
        try:
            alt = _ratio_to_float(alt_tag.values[0])
            if alt_ref and str(alt_ref.values) == "1":
                alt = -alt
            meta["gps_alt"] = alt
        except Exception:
            pass

    if "Image Make" in tags:
        meta["camera_make"] = str(tags["Image Make"]).strip()
    if "Image Model" in tags:
        meta["camera_model"] = str(tags["Image Model"]).strip()
    if "EXIF FocalLength" in tags:
        try:
            meta["focal_length_mm"] = _ratio_to_float(tags["EXIF FocalLength"].values[0])
        except Exception:
            pass

    return meta


def compute_sharpness(rgb_array: np.ndarray) -> float:
    """Laplacian variance sharpness score; lower values indicate motion blur."""
    gray = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _load_image_rgb(path: Path) -> Image.Image:
    if path.suffix.lower() == ".dng":
        import rawpy

        with rawpy.imread(str(path)) as raw:
            rgb = raw.postprocess(
                use_camera_wb=True,
                output_bps=8,
                no_auto_bright=False,
            )
        return Image.fromarray(rgb, mode="RGB")

    with Image.open(path) as img:
        oriented = ImageOps.exif_transpose(img)
        return oriented.convert("RGB")


def run_ingest(
    raw_dir: Path,
    processed_dir: Path,
    max_image_dim: int,
    blur_threshold: float = 35.0,
    log: Callable[[str], None] = print,
) -> IngestResult:
    processed_dir.mkdir(parents=True, exist_ok=True)
    candidates = sorted(
        p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".dng", ".png"}
    )
    if not candidates:
        raise ValueError(f"No supported drone photos found in {raw_dir}")

    accepted: list[ImageMetadata] = []
    rejected: list[str] = []

    for idx, src in enumerate(candidates, start=1):
        exif = extract_exif_metadata(src)
        try:
            img = _load_image_rgb(src)
        except Exception as exc:
            log(f"[ingest] Skipping unreadable image {src.name}: {exc}")
            rejected.append(src.name)
            continue

        # Resize preserving aspect ratio so long edge <= max_image_dim
        w, h = img.size
        long_edge = max(w, h)
        if long_edge > max_image_dim:
            scale = max_image_dim / float(long_edge)
            img = img.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)

        rgb_np = np.asarray(img)
        sharpness = compute_sharpness(rgb_np)
        if blur_threshold > 0 and sharpness < blur_threshold:
            log(f"[ingest] Rejecting blurry image {src.name} (sharpness={sharpness:.1f} < {blur_threshold})")
            rejected.append(src.name)
            continue

        out_name = f"{src.stem}.jpg"
        out_path = processed_dir / out_name
        img.save(out_path, format="JPEG", quality=95, subsampling=0)

        accepted.append(
            ImageMetadata(
                filename=out_name,
                width=img.width,
                height=img.height,
                gps_lat=exif["gps_lat"],
                gps_lon=exif["gps_lon"],
                gps_alt=exif["gps_alt"],
                camera_make=exif["camera_make"],
                camera_model=exif["camera_model"],
                focal_length_mm=exif["focal_length_mm"],
                sharpness=sharpness,
            )
        )
        if idx % 25 == 0 or idx == len(candidates):
            log(f"[ingest] Processed {idx}/{len(candidates)} images ({len(accepted)} accepted)")

    if len(accepted) < 3:
        raise RuntimeError(
            f"Only {len(accepted)} usable images remained after ingest (need at least 3)."
        )

    gps_count = sum(1 for m in accepted if m.gps_lat is not None and m.gps_lon is not None)
    gps_coverage = gps_count / float(len(accepted))

    priors_path = processed_dir.parent / "gps_priors.json"
    priors_path.write_text(
        json.dumps([m.__dict__ for m in accepted], indent=2),
        encoding="utf-8",
    )

    return IngestResult(
        processed_dir=processed_dir,
        images=accepted,
        rejected_files=rejected,
        gps_coverage=gps_coverage,
    )
