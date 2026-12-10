"""Pluggable 3D Gaussian Splatting trainer backends (default: gsplat, Apache-2.0)."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from pathlib import Path
import shutil
import subprocess
from typing import Callable
import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement

from worker.pipeline.colmap_io import load_colmap_scene, qvec_to_rotmat
from worker.pipeline.config import EffectivePipelineConfig


SH_C0 = 0.28209479177387814


@dataclass
class TrainResult:
    ply_path: Path
    splat_count: int
    final_loss: float
    trainer_name: str


class TrainerBackend(ABC):
    name: str

    @abstractmethod
    def train(
        self,
        undistorted_dir: Path,
        output_ply: Path,
        config: EffectivePipelineConfig,
        on_progress: Callable[[int, int, float, int], None] | None = None,
        log: Callable[[str], None] = print,
    ) -> TrainResult: ...


def _write_3dgs_ply(
    output_ply: Path,
    means: np.ndarray,
    scales: np.ndarray,
    quats: np.ndarray,
    opacities: np.ndarray,
    sh0: np.ndarray,
    shN: np.ndarray,
) -> None:
    """Save standard 3DGS .ply compatible with SuperSplat, Spark, Niantic SPZ, and WebODM."""
    n = means.shape[0]
    f_dc = sh0.reshape(n, 3)
    f_rest = shN.reshape(n, -1) if shN.size > 0 else np.zeros((n, 0), dtype=np.float32)

    dtype_fields = [
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
        ("f_dc_0", "f4"), ("f_dc_1", "f4"), ("f_dc_2", "f4"),
    ]
    for i in range(f_rest.shape[1]):
        dtype_fields.append((f"f_rest_{i}", "f4"))
    dtype_fields.extend([
        ("opacity", "f4"),
        ("scale_0", "f4"), ("scale_1", "f4"), ("scale_2", "f4"),
        ("rot_0", "f4"), ("rot_1", "f4"), ("rot_2", "f4"), ("rot_3", "f4"),
    ])

    elements = np.empty(n, dtype=dtype_fields)
    elements["x"], elements["y"], elements["z"] = means[:, 0], means[:, 1], means[:, 2]
    elements["nx"] = elements["ny"] = elements["nz"] = 0.0
    elements["f_dc_0"], elements["f_dc_1"], elements["f_dc_2"] = f_dc[:, 0], f_dc[:, 1], f_dc[:, 2]
    for i in range(f_rest.shape[1]):
        elements[f"f_rest_{i}"] = f_rest[:, i]
    elements["opacity"] = opacities.reshape(n)
    elements["scale_0"], elements["scale_1"], elements["scale_2"] = scales[:, 0], scales[:, 1], scales[:, 2]
    elements["rot_0"], elements["rot_1"], elements["rot_2"], elements["rot_3"] = (
        quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    )

    output_ply.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(elements, "vertex")]).write(str(output_ply))


class GsplatTrainer(TrainerBackend):
    """Apache-2.0 CUDA trainer powered by nerfstudio-project/gsplat with VRAM-aware budgets."""

    name = "gsplat"

    def train(
        self,
        undistorted_dir: Path,
        output_ply: Path,
        config: EffectivePipelineConfig,
        on_progress: Callable[[int, int, float, int], None] | None = None,
        log: Callable[[str], None] = print,
    ) -> TrainResult:
        import torch
        import torch.nn.functional as F
        from gsplat import DefaultStrategy, rasterization

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA GPU is required for 3DGS training with gsplat. "
                "Start the worker on an NVIDIA GPU host using docker-compose.gpu.yml."
            )

        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        log(
            f"[train:gsplat] GPU={gpu_name} ({total_vram_gb:.1f} GB) | "
            f"profile={config.vram.name} | preset={config.preset.name} | "
            f"iters={config.iterations} | max_gaussians={config.max_gaussians:,} | packed={config.packed}"
        )

        scene = load_colmap_scene(undistorted_dir / "sparse" / "0")
        images_dir = undistorted_dir / "images"

        # Preload camera extrinsics/intrinsics; keep RGB images on CPU RAM to protect 4-8 GB VRAM
        views = []
        for img_meta in scene.images:
            img_path = images_dir / img_meta.name
            if not img_path.exists():
                continue
            cam = scene.cameras[img_meta.camera_id]
            R = qvec_to_rotmat(img_meta.qvec)
            viewmat = np.eye(4, dtype=np.float32)
            viewmat[:3, :3] = R
            viewmat[:3, 3] = img_meta.tvec
            K = np.array([[cam.fx, 0.0, cam.cx], [0.0, cam.fy, cam.cy], [0.0, 0.0, 1.0]], dtype=np.float32)
            rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.float32) / 255.0
            views.append((viewmat, K, cam.width, cam.height, rgb))

        if len(views) < 3:
            raise RuntimeError(f"Expected >=3 undistorted views, found {len(views)}")

        # Initialize 3D Gaussians from COLMAP sparse point cloud
        pts = scene.points_xyz
        cols = scene.points_rgb
        if len(pts) > config.max_gaussians:
            idx = np.random.default_rng(42).choice(len(pts), size=config.max_gaussians, replace=False)
            pts, cols = pts[idx], cols[idx]

        n_pts = len(pts)
        # Robust scene extent (5th-95th percentile) so outlier COLMAP points don't distort LR/scales
        p_lo = np.percentile(pts, 5, axis=0)
        p_hi = np.percentile(pts, 95, axis=0)
        scene_extent = max(float(np.linalg.norm(p_hi - p_lo)), 1.0)

        means_t = torch.from_numpy(pts).to(device)

        # Per-point kNN scale initialization on GPU (much crisper than a single global blob scale)
        with torch.no_grad():
            if n_pts >= 4:
                k = min(4, n_pts)
                knn_dists = torch.empty(n_pts, device=device, dtype=torch.float32)
                chunk = 4096
                for start in range(0, n_pts, chunk):
                    end = min(start + chunk, n_pts)
                    d = torch.cdist(means_t[start:end], means_t)
                    vals, _ = torch.topk(d, k=k, largest=False, dim=1)
                    knn_dists[start:end] = vals[:, 1:].mean(dim=1)
                init_scales_t = torch.clamp(knn_dists, min=1e-4, max=scene_extent * 0.05)
                log_scales_t = torch.log(init_scales_t).unsqueeze(1).repeat(1, 3)
            else:
                init_scale = max(scene_extent / max(math.sqrt(n_pts), 1.0) * 0.5, 1e-4)
                log_scales_t = torch.full((n_pts, 3), math.log(init_scale), device=device)

        sh_rest_dim = (config.sh_degree + 1) ** 2 - 1
        params = {
            "means": torch.nn.Parameter(means_t),
            "scales": torch.nn.Parameter(log_scales_t),
            "quats": torch.nn.Parameter(
                torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).repeat(n_pts, 1)
            ),
            "opacities": torch.nn.Parameter(torch.logit(torch.full((n_pts,), 0.15, device=device))),
            "sh0": torch.nn.Parameter(((torch.from_numpy(cols).to(device) - 0.5) / SH_C0).unsqueeze(1)),
            "shN": torch.nn.Parameter(torch.zeros((n_pts, sh_rest_dim, 3), device=device)),
        }

        lr_means_init = 1.6e-4 * scene_extent
        lr_means_final = 1.6e-6 * scene_extent
        optimizers = {
            "means": torch.optim.Adam([params["means"]], lr=lr_means_init),
            "scales": torch.optim.Adam([params["scales"]], lr=5e-3),
            "quats": torch.optim.Adam([params["quats"]], lr=1e-3),
            "opacities": torch.optim.Adam([params["opacities"]], lr=5e-2),
            "sh0": torch.optim.Adam([params["sh0"]], lr=2.5e-3),
            "shN": torch.optim.Adam([params["shN"]], lr=2.5e-3 / 20.0),
        }

        base_grow_grad2d = 0.0008
        strategy = DefaultStrategy(
            refine_start_iter=500,
            refine_stop_iter=config.preset.densify_until_iter,
            refine_every=config.preset.densify_every,
            grow_grad2d=base_grow_grad2d,
            prune_scale3d=0.08,
            absgrad=True,
        )
        strategy_state = strategy.initialize_state(scene_scale=scene_extent)

        def _dssim_loss(pred_hwc: torch.Tensor, target_hwc: torch.Tensor) -> torch.Tensor:
            # Fast GPU 11x11 structural similarity loss (0.0 = identical, 1.0 = max diff)
            x = pred_hwc.permute(2, 0, 1).unsqueeze(0)
            y = target_hwc.permute(2, 0, 1).unsqueeze(0)
            mu_x = F.avg_pool2d(x, 11, 1, 5)
            mu_y = F.avg_pool2d(y, 11, 1, 5)
            sigma_x = F.avg_pool2d(x * x, 11, 1, 5) - mu_x * mu_x
            sigma_y = F.avg_pool2d(y * y, 11, 1, 5) - mu_y * mu_y
            sigma_xy = F.avg_pool2d(x * y, 11, 1, 5) - mu_x * mu_y
            c1 = 0.01 ** 2
            c2 = 0.03 ** 2
            ssim_map = ((2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)) / (
                (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2) + 1e-8
            )
            return torch.clamp((1.0 - ssim_map) * 0.5, 0.0, 1.0).mean()

        rng = np.random.default_rng(42)
        last_loss = 0.0

        for step in range(1, config.iterations + 1):
            # Exponential LR decay on Gaussian positions so edges lock in sharply
            t = step / max(config.iterations, 1)
            lr_means = math.exp(math.log(lr_means_init) * (1.0 - t) + math.log(lr_means_final) * t)
            for pg in optimizers["means"].param_groups:
                pg["lr"] = lr_means

            viewmat_np, K_np, width, height, gt_np = views[int(rng.integers(0, len(views)))]
            viewmat = torch.from_numpy(viewmat_np).unsqueeze(0).to(device)
            K = torch.from_numpy(K_np).unsqueeze(0).to(device)
            gt = torch.from_numpy(gt_np).to(device)

            sh_degree_active = min(step // 1000, config.sh_degree)
            colors = torch.cat([params["sh0"], params["shN"]], dim=1)

            renders, _, info = rasterization(
                means=params["means"],
                quats=F.normalize(params["quats"], dim=-1),
                scales=torch.exp(params["scales"]),
                opacities=torch.sigmoid(params["opacities"]),
                colors=colors,
                viewmats=viewmat,
                Ks=K,
                width=width,
                height=height,
                sh_degree=sh_degree_active,
                packed=config.packed,
                absgrad=True,
            )

            strategy.step_pre_backward(params=params, optimizers=optimizers, state=strategy_state, step=step, info=info)
            l1 = F.l1_loss(renders[0], gt)
            dssim = _dssim_loss(renders[0], gt)
            # Mild opacity & higher-order SH regularization suppresses dark-sky floaters and rainbow siding drift
            opacity_reg = 5e-4 * torch.sigmoid(params["opacities"]).mean()
            sh_reg = 1e-3 * (params["shN"] ** 2).mean() if params["shN"].numel() > 0 else 0.0
            loss = 0.8 * l1 + 0.2 * dssim + opacity_reg + sh_reg
            loss.backward()

            for opt in optimizers.values():
                opt.step()
                opt.zero_grad(set_to_none=True)

            # Enforce VRAM Gaussian budget without ever disabling needle pruning or opacity resets
            strategy.grow_grad2d = 1e9 if params["means"].shape[0] >= config.max_gaussians else base_grow_grad2d
            strategy.step_post_backward(
                params=params,
                optimizers=optimizers,
                state=strategy_state,
                step=step,
                info=info,
                packed=config.packed,
            )

            last_loss = float(loss.item())
            if step % config.vram.empty_cache_every == 0:
                torch.cuda.empty_cache()

            if step % 500 == 0 or step == config.iterations:
                n_cur = int(params["means"].shape[0])
                log(f"[train:gsplat] step {step}/{config.iterations} | loss={last_loss:.4f} | gaussians={n_cur:,}")
                if on_progress:
                    on_progress(step, config.iterations, last_loss, n_cur)

        with torch.no_grad():
            _write_3dgs_ply(
                output_ply=output_ply,
                means=params["means"].detach().cpu().numpy(),
                scales=params["scales"].detach().cpu().numpy(),
                quats=F.normalize(params["quats"], dim=-1).detach().cpu().numpy(),
                opacities=params["opacities"].detach().cpu().numpy(),
                sh0=params["sh0"].detach().cpu().numpy(),
                shN=params["shN"].detach().cpu().numpy(),
            )

        return TrainResult(
            ply_path=output_ply,
            splat_count=int(params["means"].shape[0]),
            final_loss=last_loss,
            trainer_name=self.name,
        )


class OpenSplatTrainer(TrainerBackend):
    """Optional adapter for OpenSplat CLI (note: OpenSplat is AGPL-3.0)."""

    name = "opensplat"

    def train(
        self,
        undistorted_dir: Path,
        output_ply: Path,
        config: EffectivePipelineConfig,
        on_progress: Callable[[int, int, float, int], None] | None = None,
        log: Callable[[str], None] = print,
    ) -> TrainResult:
        exe = shutil.which("opensplat")
        if not exe:
            raise RuntimeError("opensplat binary not found on PATH.")

        cmd = [
            exe,
            str(undistorted_dir),
            "-n",
            str(config.iterations),
            "--sh-degree",
            str(config.sh_degree),
            "--center",
            "-o",
            str(output_ply),
        ]
        log(f"[train:opensplat] Running: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        ply = PlyData.read(str(output_ply))
        splat_count = len(ply["vertex"].data)
        return TrainResult(
            ply_path=output_ply,
            splat_count=splat_count,
            final_loss=0.0,
            trainer_name=self.name,
        )


_TRAINERS: dict[str, type[TrainerBackend]] = {
    "gsplat": GsplatTrainer,
    "opensplat": OpenSplatTrainer,
}


def get_trainer(name: str) -> TrainerBackend:
    cls = _TRAINERS.get(name)
    if cls is None:
        raise ValueError(f"Unknown trainer backend {name!r}. Available: {sorted(_TRAINERS)}")
    return cls()
