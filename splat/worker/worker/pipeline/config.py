from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class VramConfig:
    name: str
    max_image_dim: int
    max_gaussians: int
    sh_degree: int
    packed: bool
    empty_cache_every: int


@dataclass(frozen=True)
class PresetConfig:
    name: str
    iterations: int
    densify_until_iter: int
    densify_every: int
    image_scale_multiplier: float


VRAM_PROFILES: dict[str, VramConfig] = {
    "low_4gb": VramConfig(
        name="low_4gb",
        max_image_dim=1024,
        max_gaussians=300_000,
        sh_degree=2,
        packed=True,
        empty_cache_every=250,
    ),
    "low_6gb": VramConfig(
        name="low_6gb",
        max_image_dim=1280,
        max_gaussians=500_000,
        sh_degree=2,
        packed=True,
        empty_cache_every=500,
    ),
    "standard_8gb": VramConfig(
        name="standard_8gb",
        max_image_dim=1600,
        max_gaussians=1_000_000,
        sh_degree=3,
        packed=True,
        empty_cache_every=500,
    ),
    "high_16gb": VramConfig(
        name="high_16gb",
        max_image_dim=2400,
        max_gaussians=2_500_000,
        sh_degree=3,
        packed=True,
        empty_cache_every=1000,
    ),
    "ultra_24gb": VramConfig(
        name="ultra_24gb",
        max_image_dim=3840,
        max_gaussians=5_000_000,
        sh_degree=3,
        packed=False,
        empty_cache_every=2000,
    ),
}

QUALITY_PRESETS: dict[str, PresetConfig] = {
    "fast": PresetConfig(
        name="fast",
        iterations=7_000,
        densify_until_iter=4_000,
        densify_every=100,
        image_scale_multiplier=0.75,
    ),
    "balanced": PresetConfig(
        name="balanced",
        iterations=15_000,
        densify_until_iter=9_000,
        densify_every=100,
        image_scale_multiplier=1.0,
    ),
    "high": PresetConfig(
        name="high",
        iterations=30_000,
        densify_until_iter=15_000,
        densify_every=100,
        image_scale_multiplier=1.0,
    ),
}


@dataclass(frozen=True)
class EffectivePipelineConfig:
    preset: PresetConfig
    vram: VramConfig
    effective_max_image_dim: int
    iterations: int
    max_gaussians: int
    sh_degree: int
    packed: bool
    blur_threshold: float
    trainer_backend: str


def resolve_pipeline_config(
    preset_name: str = "balanced",
    vram_profile: str = "standard_8gb",
    trainer_backend: str = "gsplat",
    options: dict[str, Any] | None = None,
) -> EffectivePipelineConfig:
    opts = options or {}
    preset = QUALITY_PRESETS.get(preset_name, QUALITY_PRESETS["balanced"])
    vram = VRAM_PROFILES.get(vram_profile, VRAM_PROFILES["standard_8gb"])

    scaled_dim = int(round(vram.max_image_dim * preset.image_scale_multiplier))
    effective_dim = int(opts.get("max_image_dim", max(512, scaled_dim)))
    iterations = int(opts.get("iterations", preset.iterations))
    max_gaussians = int(opts.get("max_gaussians", vram.max_gaussians))
    sh_degree = int(opts.get("sh_degree", vram.sh_degree))
    packed = bool(opts.get("packed", vram.packed))
    blur_threshold = float(opts.get("blur_threshold", 35.0))

    return EffectivePipelineConfig(
        preset=preset,
        vram=vram,
        effective_max_image_dim=effective_dim,
        iterations=iterations,
        max_gaussians=max_gaussians,
        sh_degree=sh_degree,
        packed=packed,
        blur_threshold=blur_threshold,
        trainer_backend=trainer_backend,
    )
