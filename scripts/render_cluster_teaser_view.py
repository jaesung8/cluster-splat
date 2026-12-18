#!/usr/bin/env python3
"""Render teaser-ready RGB and cluster-colored camera views.

Given a Gaussian checkpoint and per-Gaussian cluster labels, this script writes
same-view qualitative images useful for paper figures:

- ``rgb_render.png``: normal 3DGS RGB render from the selected camera.
- ``camera_image.png``: the dataset camera image, when available.
- ``cluster_color_render.png``: every Gaussian rendered with its cluster color on a white background.
- ``cluster_highlight_*.png``: optional target-cluster highlight render on a white background.
- ``target_cluster_*_mask_*.png``: optional selected-cluster 2D mask render.
- ``target_cluster_*_mask_overlay_white.png``: optional selected-cluster mask overlay on a white-background render.
- ``target_cluster_*_rgb_on_white.png``: optional selected-cluster original-color render on white.

The cluster color view is different from ``render_labeled_clusters_2d.py``:
that script renders isolated clusters one by one, while this script renders the
whole scene once with a stable per-cluster color palette.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import shutil
import sys
from argparse import ArgumentParser
from pathlib import Path
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchvision

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import setup_paths  # noqa: F401

from arguments import ModelParams, PipelineParams
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.dataset_readers import sceneLoadTypeCallbacks
from utils.camera_utils import cameraList_from_camInfos
from utils.general_utils import safe_state
from utils.graphics_utils import getProjectionMatrix


class SyntheticCamera:
    """Minimal camera object compatible with the local rasterizer wrapper."""

    def __init__(
        self,
        world_view_transform: torch.Tensor,
        fovx: float,
        fovy: float,
        width: int,
        height: int,
        image_name: str = "synthetic_overview",
        znear: float = 0.01,
        zfar: float = 100.0,
    ):
        self.uid = -1
        self.colmap_id = -1
        self.image_name = image_name
        self.FoVx = float(fovx)
        self.FoVy = float(fovy)
        self.image_width = int(width)
        self.image_height = int(height)
        self.znear = float(znear)
        self.zfar = float(zfar)
        self.world_view_transform = world_view_transform.cuda()
        self.projection_matrix = getProjectionMatrix(
            znear=self.znear,
            zfar=self.zfar,
            fovX=self.FoVx,
            fovY=self.FoVy,
        ).transpose(0, 1).cuda()
        self.full_proj_transform = (
            self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))
        ).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]


def _extract_model_params(checkpoint_obj):
    if isinstance(checkpoint_obj, tuple) and len(checkpoint_obj) == 2:
        return checkpoint_obj[0]
    if isinstance(checkpoint_obj, dict) and "gaussian_params" in checkpoint_obj:
        return checkpoint_obj["gaussian_params"]
    raise ValueError("Unsupported checkpoint format; expected tuple or dict with gaussian_params")


def _load_gaussian_tensors(checkpoint_path: str, device: str = "cuda") -> dict:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    params = _extract_model_params(ckpt)
    if len(params) < 7:
        raise ValueError(f"Unexpected Gaussian checkpoint format len={len(params)}")
    return {
        "active_sh_degree": int(params[0]),
        "xyz": params[1].to(device),
        "features_dc": params[2].to(device),
        "features_rest": params[3].to(device),
        "scaling": params[4].to(device),
        "rotation": params[5].to(device),
        "opacity": params[6].to(device),
    }


def _load_cameras(args, dataset) -> tuple[list, list]:
    if os.path.exists(os.path.join(args.source_path, "transforms_train.json")):
        print("Found transforms_train.json file, assuming Blender/NeRF-style data set!")
        # The Blender/ScanRefer loader in scene.dataset_readers currently fixes
        # train/test annotation mask roots internally, so it does not accept a
        # mask_type argument like the Colmap/Ref-LERF loader.
        scene_info = sceneLoadTypeCallbacks["Blender"](
            args.source_path,
            args.white_background,
            args.eval,
        )
    elif os.path.exists(os.path.join(args.source_path, "sparse")):
        print("Found sparse directory, assuming Colmap data set!")
        scene_info = sceneLoadTypeCallbacks["Colmap"](
            args.source_path,
            args.images,
            args.eval,
            mask_type=args.mask_type,
        )
    else:
        raise FileNotFoundError(f"Could not recognize scene type under {args.source_path}")

    train_cameras = cameraList_from_camInfos(scene_info.train_cameras, 1.0, dataset)
    test_cameras = cameraList_from_camInfos(scene_info.test_cameras, 1.0, dataset)
    return train_cameras, test_cameras


def _camera_pool(train_cameras: Sequence, test_cameras: Sequence, split: str) -> list:
    if split == "train":
        return list(train_cameras)
    if split == "test":
        cams = list(test_cameras)
        if not cams:
            print("⚠️ No test cameras found; falling back to train cameras.")
            cams = list(train_cameras)
        return cams
    if split == "both":
        return list(test_cameras) + list(train_cameras)
    raise ValueError(f"Unknown camera split: {split}")


def _select_camera(cameras: Sequence, view_index: int, image_name: Optional[str]):
    if image_name:
        image_name_no_ext = os.path.splitext(image_name)[0]
        for idx, cam in enumerate(cameras):
            cam_name = str(getattr(cam, "image_name", ""))
            if cam_name == image_name or cam_name == image_name_no_ext or os.path.basename(cam_name) == image_name:
                return idx, cam
        raise ValueError(f"Could not find image_name={image_name!r} in selected camera split")
    if not cameras:
        raise ValueError("No cameras available")
    idx = int(view_index)
    if idx < 0 or idx >= len(cameras):
        raise IndexError(f"view_index={idx} out of range for {len(cameras)} cameras")
    return idx, cameras[idx]


def _look_at_world_view(
    eye: np.ndarray,
    target: np.ndarray,
    up_hint: np.ndarray = np.array([0.0, 0.0, 1.0], dtype=np.float32),
) -> torch.Tensor:
    """Build the transposed world-view matrix expected by diff-gaussian-rasterization.

    The Gaussian Splatting code uses COLMAP-style camera axes: x right, y down,
    z forward.  ``getProjectionMatrix`` uses positive camera z as depth, so the
    third row of the row-major world-to-camera matrix must point from the camera
    to the look-at target.
    """

    eye = np.asarray(eye, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    up_hint = np.asarray(up_hint, dtype=np.float32)

    forward = target - eye
    forward_norm = np.linalg.norm(forward)
    if forward_norm < 1e-6:
        raise ValueError("Synthetic camera eye and target are too close.")
    z_axis = forward / forward_norm

    # If a near-top camera makes the default up vector degenerate, switch to Y.
    if abs(float(np.dot(z_axis, up_hint) / max(np.linalg.norm(up_hint), 1e-6))) > 0.98:
        up_hint = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    x_axis = np.cross(z_axis, up_hint)
    x_axis /= max(np.linalg.norm(x_axis), 1e-6)
    # COLMAP y axis points down in the image.
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= max(np.linalg.norm(y_axis), 1e-6)

    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = np.stack([x_axis, y_axis, z_axis], axis=0)
    w2c[:3, 3] = -w2c[:3, :3] @ eye
    return torch.tensor(w2c, dtype=torch.float32).transpose(0, 1)


def _make_synthetic_overview_camera(args, xyz: torch.Tensor) -> SyntheticCamera:
    xyz_np = xyz.detach().cpu().numpy().astype(np.float32)
    lo = np.percentile(xyz_np, 1.0, axis=0)
    hi = np.percentile(xyz_np, 99.0, axis=0)
    center = 0.5 * (lo + hi)
    span = np.maximum(hi - lo, 1e-3)
    radius = float(np.linalg.norm(span) * 0.5)

    fovx = np.deg2rad(float(args.overview_fov_deg))
    aspect = float(args.overview_width) / float(args.overview_height)
    fovy = 2.0 * np.arctan(np.tan(fovx * 0.5) / aspect)

    if args.overview_eye is not None or args.overview_target is not None:
        if args.overview_eye is None or args.overview_target is None:
            raise ValueError("--overview_eye and --overview_target must be provided together")
        eye = np.asarray(args.overview_eye, dtype=np.float32)
        target = np.asarray(args.overview_target, dtype=np.float32)
        look_dir = target - eye
        distance = float(np.linalg.norm(look_dir))
        if distance < 1e-6:
            raise ValueError("--overview_eye and --overview_target are too close")
        look_dir = look_dir / distance
        wv = _look_at_world_view(eye, target)
        cam = SyntheticCamera(
            world_view_transform=wv,
            fovx=fovx,
            fovy=fovy,
            width=int(args.overview_width),
            height=int(args.overview_height),
            image_name="synthetic_exact_eye_target",
            znear=0.01,
            zfar=max(100.0, distance + 4.0 * radius),
        )
        cam.synthetic_metadata = {
            "bbox_p01": lo.tolist(),
            "bbox_p99": hi.tolist(),
            "bbox_center": center.tolist(),
            "bbox_radius": radius,
            "target": target.tolist(),
            "eye": eye.tolist(),
            "look_dir": look_dir.tolist(),
            "fov_deg": float(args.overview_fov_deg),
            "width": int(args.overview_width),
            "height": int(args.overview_height),
            "exact_eye_target": True,
        }
        return cam

    yaw = np.deg2rad(float(args.overview_yaw_deg))
    elev = np.deg2rad(float(args.overview_elevation_deg))
    ground_forward = np.array([np.cos(yaw), np.sin(yaw), 0.0], dtype=np.float32)
    ground_right = np.array([-np.sin(yaw), np.cos(yaw), 0.0], dtype=np.float32)

    # Shift the target, not just the eye, so the camera keeps the same tilt while
    # looking slightly past the geometric center.  This matches the requested
    # "keep the tilt and move forward from the origin" behavior but keeps it
    # deterministic and scene-scale aware.
    target = center.copy()
    target += ground_forward * (float(args.overview_forward_shift) * radius)
    target += ground_right * (float(args.overview_right_shift) * radius)
    target[2] += float(args.overview_up_shift) * radius

    # Camera looks toward target.  Higher elevation is closer to top-down; 90 deg
    # is vertical top view, 45--65 deg gives a teaser-friendly oblique overview.
    look_dir = np.array(
        [
            np.cos(elev) * np.cos(yaw),
            np.cos(elev) * np.sin(yaw),
            -np.sin(elev),
        ],
        dtype=np.float32,
    )
    look_dir /= max(np.linalg.norm(look_dir), 1e-6)

    fit_distance = radius / max(np.sin(min(fovx, fovy) * 0.5), 1e-3)
    distance = float(args.overview_distance_scale) * fit_distance
    eye = target - look_dir * distance

    wv = _look_at_world_view(eye, target)
    cam = SyntheticCamera(
        world_view_transform=wv,
        fovx=fovx,
        fovy=fovy,
        width=int(args.overview_width),
        height=int(args.overview_height),
        image_name=(
            f"synthetic_yaw{float(args.overview_yaw_deg):.0f}_"
            f"elev{float(args.overview_elevation_deg):.0f}_"
            f"dist{float(args.overview_distance_scale):.2f}"
        ),
        znear=0.01,
        zfar=max(100.0, distance + 4.0 * radius),
    )
    cam.synthetic_metadata = {
        "bbox_p01": lo.tolist(),
        "bbox_p99": hi.tolist(),
        "bbox_center": center.tolist(),
        "bbox_radius": radius,
        "target": target.tolist(),
        "eye": eye.tolist(),
        "look_dir": look_dir.tolist(),
        "yaw_deg": float(args.overview_yaw_deg),
        "elevation_deg": float(args.overview_elevation_deg),
        "distance_scale": float(args.overview_distance_scale),
        "fov_deg": float(args.overview_fov_deg),
        "forward_shift": float(args.overview_forward_shift),
        "right_shift": float(args.overview_right_shift),
        "up_shift": float(args.overview_up_shift),
    }
    return cam


def _make_cluster_colors(num_clusters: int, palette: str = "pastel") -> np.ndarray:
    if num_clusters <= 0:
        return np.zeros((0, 3), dtype=np.float32)
    rng = np.random.default_rng()
    if palette == "tab20":
        cmap = plt.colormaps.get_cmap("tab20")
        colors = np.array([cmap(i % 20)[:3] for i in range(num_clusters)], dtype=np.float32)
    else:
        cmap = plt.colormaps.get_cmap("hsv")
        colors = np.array([cmap(i / max(num_clusters, 1))[:3] for i in range(num_clusters)], dtype=np.float32)
        colors = colors[rng.permutation(num_clusters)]
        if palette == "pastel":
            # Paper-figure friendly pastel colors: keep hue identity but avoid
            # overly saturated primitive-score heatmap appearance.
            colors = 0.70 * colors + 0.30
    return np.clip(colors, 0.0, 1.0)


@torch.no_grad()
def _render_view(
    view,
    tensors: dict,
    pipe,
    background: torch.Tensor,
    scaling_modifier: float = 1.0,
    override_color: Optional[torch.Tensor] = None,
    opacity_override: Optional[torch.Tensor] = None,
):
    xyz = tensors["xyz"]
    if opacity_override is None:
        opacity = torch.sigmoid(tensors["opacity"])
    else:
        opacity = opacity_override.to(device=xyz.device, dtype=xyz.dtype)
        if opacity.shape != tensors["opacity"].shape:
            raise ValueError(f"opacity_override must have shape {tuple(tensors['opacity'].shape)}, got {tuple(opacity.shape)}")
    scaling = torch.exp(tensors["scaling"])
    rotation = F.normalize(tensors["rotation"], dim=-1)
    screenspace_points = torch.zeros_like(xyz, dtype=xyz.dtype, requires_grad=False, device=xyz.device)

    tanfovx = math.tan(float(view.FoVx) * 0.5)
    tanfovy = math.tan(float(view.FoVy) * 0.5)
    settings_kwargs = dict(
        image_height=int(view.image_height),
        image_width=int(view.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=background,
        scale_modifier=float(scaling_modifier),
        viewmatrix=view.world_view_transform,
        projmatrix=view.full_proj_transform,
        sh_degree=int(tensors["active_sh_degree"]),
        campos=view.camera_center,
        prefiltered=False,
        debug=pipe.debug,
        include_feature=False,
    )
    if "f_count" in inspect.signature(GaussianRasterizationSettings).parameters:
        settings_kwargs["f_count"] = False
    raster_settings = GaussianRasterizationSettings(**settings_kwargs)
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    if override_color is None:
        features = torch.cat([tensors["features_dc"], tensors["features_rest"]], dim=1)
        shs = features
        colors_precomp = None
    else:
        shs = None
        colors_precomp = override_color.to(device=xyz.device, dtype=xyz.dtype)
        if colors_precomp.shape != (xyz.shape[0], 3):
            raise ValueError(f"override_color must be [N,3], got {tuple(colors_precomp.shape)}")

    render_out = rasterizer(
        means3D=xyz,
        means2D=screenspace_points,
        shs=shs,
        colors_precomp=colors_precomp,
        opacities=opacity,
        scales=scaling,
        rotations=rotation,
        cov3D_precomp=None,
    )
    return render_out[0] if isinstance(render_out, tuple) else render_out


def _format_threshold_token(threshold: float) -> str:
    return f"{float(threshold):.2f}".replace(".", "")


def _save_target_mask_images(
    mask_rgb: torch.Tensor,
    rgb: torch.Tensor,
    out_dir: Path,
    cluster_id: int,
    threshold: float,
    rgb_on_white: Optional[torch.Tensor] = None,
) -> dict:
    """Save soft/binary/overlay mask images from a white-on-black render."""
    mask = mask_rgb.detach().float().mean(dim=0, keepdim=True).clamp(0.0, 1.0).cpu()
    threshold = float(threshold)
    binary = (mask >= threshold).float()
    token = _format_threshold_token(threshold)
    soft_path = out_dir / f"target_cluster_{int(cluster_id):04d}_mask_soft.png"
    binary_path = out_dir / f"target_cluster_{int(cluster_id):04d}_mask_binary_t{token}.png"
    overlay_path = out_dir / f"target_cluster_{int(cluster_id):04d}_mask_overlay.png"
    overlay_white_path = out_dir / f"target_cluster_{int(cluster_id):04d}_mask_overlay_white.png"
    selection_contrast_overlay_path = out_dir / f"target_cluster_{int(cluster_id):04d}_selection_contrast_overlay.png"
    selection_original_color_dark_context_path = (
        out_dir / f"target_cluster_{int(cluster_id):04d}_selection_original_color_dark_context.png"
    )

    torchvision.utils.save_image(mask, soft_path)
    torchvision.utils.save_image(binary, binary_path)

    rgb_cpu = rgb.detach().float().clamp(0.0, 1.0).cpu()
    yellow = torch.tensor([1.0, 0.9, 0.0], dtype=rgb_cpu.dtype).view(3, 1, 1)
    alpha = (0.65 * mask).clamp(0.0, 0.65)
    overlay = rgb_cpu * (1.0 - alpha) + yellow * alpha
    torchvision.utils.save_image(overlay.clamp(0.0, 1.0), overlay_path)

    if rgb_on_white is None:
        rgb_white_cpu = torch.ones_like(rgb_cpu)
    else:
        rgb_white_cpu = rgb_on_white.detach().float().clamp(0.0, 1.0).cpu()
    overlay_white = rgb_white_cpu * (1.0 - alpha) + yellow * alpha
    torchvision.utils.save_image(overlay_white.clamp(0.0, 1.0), overlay_white_path)

    dim_factor = 0.34
    vivid_alpha = (0.92 * mask).clamp(0.0, 0.92)
    selection_contrast_overlay = (rgb_cpu * dim_factor) * (1.0 - vivid_alpha) + yellow * vivid_alpha
    torchvision.utils.save_image(selection_contrast_overlay.clamp(0.0, 1.0), selection_contrast_overlay_path)

    original_context_dim_factor = 0.18
    original_alpha = mask.clamp(0.0, 1.0)
    selection_original_color_dark_context = rgb_cpu * (
        original_context_dim_factor + (1.0 - original_context_dim_factor) * original_alpha
    )
    torchvision.utils.save_image(
        selection_original_color_dark_context.clamp(0.0, 1.0),
        selection_original_color_dark_context_path,
    )

    return {
        "soft_mask": str(soft_path),
        "binary_mask": str(binary_path),
        "overlay": str(overlay_path),
        "overlay_white": str(overlay_white_path),
        "selection_contrast_overlay": str(selection_contrast_overlay_path),
        "selection_original_color_dark_context": str(selection_original_color_dark_context_path),
        "threshold": threshold,
        "selection_contrast": {
            "selected_color": "yellow",
            "unselected_rgb_dim_factor": dim_factor,
            "overlay_alpha_scale": 0.92,
        },
        "selection_original_color_dark_context_meta": {
            "selected_color": "original_rgb",
            "unselected_rgb_dim_factor": original_context_dim_factor,
            "mask_alpha_scale": 1.0,
        },
        "soft_mask_mean": float(mask.mean().item()),
        "soft_mask_max": float(mask.max().item()),
        "binary_foreground_pixels": int(binary.sum().item()),
        "binary_foreground_ratio": float(binary.mean().item()),
    }


def _save_original_camera_image(view, path: Path) -> bool:
    if not hasattr(view, "original_image"):
        return False
    img = view.original_image.detach().cpu()
    torchvision.utils.save_image(img, path)
    return True


def _write_camera_manifest(cameras: Sequence, path: Path) -> None:
    rows = [
        {
            "index": idx,
            "image_name": str(getattr(cam, "image_name", f"view_{idx:05d}")),
            "width": int(getattr(cam, "image_width", -1)),
            "height": int(getattr(cam, "image_height", -1)),
        }
        for idx, cam in enumerate(cameras)
    ]
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def main() -> None:
    torch.set_default_dtype(torch.float32)
    parser = ArgumentParser(description=__doc__)
    lp = ModelParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--checkpoint", required=True, help="Stage-1/Stage-2 checkpoint containing Gaussian params")
    parser.add_argument("--labels", required=True, help="Per-Gaussian cluster_labels.npy")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--camera_split", choices=["train", "test", "both"], default="test")
    parser.add_argument("--view_index", type=int, default=0)
    parser.add_argument("--image_name", type=str, default=None, help="Camera image_name override; takes priority over --view_index")
    parser.add_argument("--synthetic_overview", action="store_true", help="Render from a scene-scale synthetic oblique overview camera instead of a dataset camera")
    parser.add_argument("--overview_yaw_deg", type=float, default=-35.0, help="Synthetic overview ground-plane yaw in degrees")
    parser.add_argument("--overview_elevation_deg", type=float, default=60.0, help="Synthetic overview elevation above horizon; 90 is top-down")
    parser.add_argument("--overview_distance_scale", type=float, default=1.15, help="Scale relative to bbox-fit camera distance")
    parser.add_argument("--overview_forward_shift", type=float, default=0.0, help="Shift synthetic look-at target along the yaw direction, in bbox-radius units")
    parser.add_argument("--overview_right_shift", type=float, default=0.0, help="Shift synthetic look-at target to camera-right, in bbox-radius units")
    parser.add_argument("--overview_up_shift", type=float, default=0.0, help="Shift synthetic look-at target upward, in bbox-radius units")
    parser.add_argument("--overview_fov_deg", type=float, default=62.0)
    parser.add_argument("--overview_width", type=int, default=1400)
    parser.add_argument("--overview_height", type=int, default=1000)
    parser.add_argument("--overview_eye", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"), help="Exact synthetic camera eye; use with --overview_target for cross-repo reproducibility")
    parser.add_argument("--overview_target", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"), help="Exact synthetic look-at target; use with --overview_eye")
    parser.add_argument("--mask_type", default="gt_mask")
    parser.add_argument("--scaling_modifier", type=float, default=1.0)
    parser.add_argument(
        "--cluster_scaling_modifier",
        type=float,
        default=None,
        help=(
            "Optional scale modifier for cluster/target teaser panels only. "
            "Use values below 1.0 to shrink Gaussian splats and sharpen cluster boundaries "
            "without changing the normal RGB render."
        ),
    )
    parser.add_argument("--palette", choices=["pastel", "hsv", "tab20"], default="pastel")
    parser.add_argument("--highlight_cluster", type=int, default=-1, help="Optional cluster id to render in yellow over blue context")
    parser.add_argument("--highlight_others_blue", action="store_true", help="If highlighting, make non-selected points blue instead of pastel")
    parser.add_argument("--save_target_mask", action="store_true", help="If highlighting, render the selected cluster alone as a 2D soft/binary mask")
    parser.add_argument("--mask_threshold", type=float, default=0.10, help="Threshold for the binary target mask saved with --save_target_mask")
    parser.add_argument("--save_target_rgb_on_white", action="store_true", help="If highlighting, render the selected cluster alone with original colors on a white background")
    parser.add_argument("--save_target_aliases", action="store_true", help="Also save paper-friendly aliases target_3d_camera_yellow.png, target_2d_mask.png, and target_2d_object_rgb.png")
    parser.add_argument("--save_camera_manifest", action="store_true", default=True)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    safe_state(args.quiet)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = lp.extract(args)
    pipe = pp.extract(args)
    tensors = _load_gaussian_tensors(args.checkpoint, device="cuda")
    train_cameras, test_cameras = _load_cameras(args, dataset)
    cameras = _camera_pool(train_cameras, test_cameras, args.camera_split)
    if args.synthetic_overview:
        cam_idx = -1
        view = _make_synthetic_overview_camera(args, tensors["xyz"])
    else:
        cam_idx, view = _select_camera(cameras, args.view_index, args.image_name)
    labels_np = np.load(args.labels).astype(np.int64).reshape(-1)
    if labels_np.shape[0] != int(tensors["xyz"].shape[0]):
        raise ValueError(f"labels N={labels_np.shape[0]} != checkpoint N={tensors['xyz'].shape[0]}")

    valid = labels_np >= 0
    num_clusters = int(labels_np[valid].max()) + 1 if np.any(valid) else 0
    counts = np.bincount(labels_np[valid], minlength=num_clusters).astype(np.int64) if num_clusters else np.zeros(0, dtype=np.int64)
    colors = _make_cluster_colors(num_clusters, palette=args.palette)
    gaussian_colors = np.full((labels_np.shape[0], 3), 0.82, dtype=np.float32)
    if num_clusters:
        gaussian_colors[valid] = colors[np.clip(labels_np[valid], 0, num_clusters - 1)]

    background = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0], dtype=torch.float32, device="cuda")
    cluster_background = torch.ones_like(background)

    rgb = _render_view(view, tensors, pipe, background, args.scaling_modifier, override_color=None)
    cluster_scaling_modifier = (
        float(args.cluster_scaling_modifier)
        if args.cluster_scaling_modifier is not None
        else float(args.scaling_modifier)
    )
    cluster_rgb = _render_view(
        view,
        tensors,
        pipe,
        cluster_background,
        cluster_scaling_modifier,
        override_color=torch.from_numpy(gaussian_colors).cuda(),
    )

    image_name = str(getattr(view, "image_name", f"view_{cam_idx:05d}"))
    torchvision.utils.save_image(rgb.detach().cpu(), out_dir / "rgb_render.png")
    torchvision.utils.save_image(cluster_rgb.detach().cpu(), out_dir / "cluster_color_render.png")
    saved_cam = _save_original_camera_image(view, out_dir / "camera_image.png")

    highlight_path = None
    target_alias_path = None
    target_mask_summary = None
    target_mask_overlay_white_alias_path = None
    target_rgb_on_white_path = None
    target_rgb_alias_path = None
    if args.highlight_cluster >= 0:
        selected = labels_np == int(args.highlight_cluster)
        highlight_colors = gaussian_colors.copy()
        if args.highlight_others_blue:
            highlight_colors[:] = np.array([0.0, 0.1, 0.6], dtype=np.float32)
        else:
            highlight_colors = 0.35 * highlight_colors + 0.55
        highlight_colors[selected] = np.array([1.0, 0.9, 0.0], dtype=np.float32)
        highlight_rgb = _render_view(
            view,
            tensors,
            pipe,
            cluster_background,
            cluster_scaling_modifier,
            override_color=torch.from_numpy(highlight_colors).cuda(),
        )
        highlight_path = out_dir / f"cluster_{int(args.highlight_cluster):04d}_highlight_yellow.png"
        torchvision.utils.save_image(highlight_rgb.detach().cpu(), highlight_path)
        if args.save_target_aliases:
            target_alias_path = out_dir / "target_3d_camera_yellow.png"
            shutil.copyfile(highlight_path, target_alias_path)

        target_opacity = None
        if args.save_target_mask or args.save_target_rgb_on_white:
            selected_t = torch.from_numpy(selected).to(device=tensors["xyz"].device)
            target_opacity = torch.sigmoid(tensors["opacity"]) * selected_t.to(tensors["opacity"].dtype).view(-1, 1)

        if args.save_target_mask:
            rgb_on_white_for_overlay = _render_view(
                view,
                tensors,
                pipe,
                cluster_background,
                args.scaling_modifier,
                override_color=None,
            )
            target_colors = torch.ones((labels_np.shape[0], 3), dtype=tensors["xyz"].dtype, device=tensors["xyz"].device)
            target_mask_rgb = _render_view(
                view,
                tensors,
                pipe,
                torch.zeros_like(background),
                cluster_scaling_modifier,
                override_color=target_colors,
                opacity_override=target_opacity,
            )
            target_mask_summary = _save_target_mask_images(
                target_mask_rgb,
                rgb,
                out_dir,
                int(args.highlight_cluster),
                float(args.mask_threshold),
                rgb_on_white=rgb_on_white_for_overlay,
            )
            if args.save_target_aliases:
                shutil.copyfile(target_mask_summary["soft_mask"], out_dir / "target_2d_mask_soft.png")
                shutil.copyfile(target_mask_summary["binary_mask"], out_dir / "target_2d_mask.png")
                target_mask_overlay_white_alias_path = out_dir / "target_2d_mask_overlay_white.png"
                shutil.copyfile(target_mask_summary["overlay_white"], target_mask_overlay_white_alias_path)
                shutil.copyfile(target_mask_summary["selection_contrast_overlay"], out_dir / "target_2d_selection_contrast_overlay.png")
                shutil.copyfile(
                    target_mask_summary["selection_original_color_dark_context"],
                    out_dir / "target_2d_selection_original_color_dark_context.png",
                )

        if args.save_target_rgb_on_white:
            target_rgb_on_white = _render_view(
                view,
                tensors,
                pipe,
                torch.ones_like(background),
                cluster_scaling_modifier,
                override_color=None,
                opacity_override=target_opacity,
            )
            target_rgb_on_white_path = out_dir / f"target_cluster_{int(args.highlight_cluster):04d}_rgb_on_white.png"
            torchvision.utils.save_image(target_rgb_on_white.detach().cpu(), target_rgb_on_white_path)
            if args.save_target_aliases:
                target_rgb_alias_path = out_dir / "target_2d_object_rgb.png"
                shutil.copyfile(target_rgb_on_white_path, target_rgb_alias_path)

    if args.save_camera_manifest:
        _write_camera_manifest(cameras, out_dir / "available_cameras.json")

    top_clusters = [
        {"rank": rank + 1, "cluster_id": int(cid), "num_gaussians": int(counts[cid])}
        for rank, cid in enumerate(np.argsort(-counts)[:50])
    ] if counts.size else []
    summary = {
        "checkpoint": args.checkpoint,
        "labels": args.labels,
        "output_dir": str(out_dir),
        "camera_split": args.camera_split,
        "camera_index": int(cam_idx),
        "image_name": image_name,
        "synthetic_overview": bool(args.synthetic_overview),
        "synthetic_camera": getattr(view, "synthetic_metadata", None),
        "normal_rgb_render": str(out_dir / "rgb_render.png"),
        "cluster_render_background": "white",
        "dataset_camera_image_saved": bool(saved_cam),
        "dataset_camera_image": str(out_dir / "camera_image.png") if saved_cam else None,
        "cluster_color_render": str(out_dir / "cluster_color_render.png"),
        "highlight_render": str(highlight_path) if highlight_path else None,
        "target_3d_camera_yellow": str(target_alias_path) if target_alias_path else None,
        "target_2d_mask_render": target_mask_summary,
        "target_2d_mask_overlay_white_alias": str(target_mask_overlay_white_alias_path) if target_mask_overlay_white_alias_path else None,
        "target_2d_selection_contrast_overlay": (
            str(out_dir / "target_2d_selection_contrast_overlay.png")
            if target_mask_summary and args.save_target_aliases
            else (target_mask_summary["selection_contrast_overlay"] if target_mask_summary else None)
        ),
        "target_2d_selection_original_color_dark_context": (
            str(out_dir / "target_2d_selection_original_color_dark_context.png")
            if target_mask_summary and args.save_target_aliases
            else (target_mask_summary["selection_original_color_dark_context"] if target_mask_summary else None)
        ),
        "target_2d_object_rgb_on_white": str(target_rgb_on_white_path) if target_rgb_on_white_path else None,
        "target_2d_object_rgb_alias": str(target_rgb_alias_path) if target_rgb_alias_path else None,
        "num_gaussians": int(labels_np.shape[0]),
        "num_clusters": int(num_clusters),
        "num_nonempty_clusters": int(np.count_nonzero(counts)),
        "palette": args.palette,
        "rgb_scaling_modifier": float(args.scaling_modifier),
        "cluster_scaling_modifier": float(cluster_scaling_modifier),
        "top_clusters_by_size": top_clusters,
    }
    (out_dir / "render_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nSaved teaser renders")
    print(f"  RGB render:      {out_dir / 'rgb_render.png'}")
    print(f"  Cluster colors:  {out_dir / 'cluster_color_render.png'}")
    if saved_cam:
        print(f"  Camera image:    {out_dir / 'camera_image.png'}")
    if highlight_path:
        print(f"  Highlight:       {highlight_path}")
    if target_alias_path:
        print(f"  3D target alias: {target_alias_path}")
    if target_mask_summary:
        print(f"  Target mask:     {target_mask_summary['soft_mask']}")
        print(f"  Binary mask:     {target_mask_summary['binary_mask']}")
        print(f"  Mask overlay:    {target_mask_summary['overlay']}")
        print(f"  Contrast overlay:{target_mask_summary['selection_contrast_overlay']}")
        print(f"  Original/dark:   {target_mask_summary['selection_original_color_dark_context']}")
    if target_rgb_on_white_path:
        print(f"  Target RGB:      {target_rgb_on_white_path}")
    if target_rgb_alias_path:
        print(f"  Target RGB alias:{target_rgb_alias_path}")
    print(f"  Summary:         {out_dir / 'render_summary.json'}")


if __name__ == "__main__":
    main()
