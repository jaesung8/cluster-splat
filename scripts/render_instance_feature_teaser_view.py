#!/usr/bin/env python3
"""Render Stage-1 instance features from teaser camera viewpoints.

This script follows the instance-learning visualization path in
``train_instance.py``:

* checkpoint instance features are L2-normalized, shifted to ``[0, 1]`` as in
  ``render_features(..., mode="instance")``;
* the 8-D feature image is rendered through the Gaussian rasterizer feature path;
* channel-triplet visualizations and a PCA color visualization are saved.

It also has a CPU-only utility for exporting every train-view SAM level mask
from ``language_features/*_s.npy`` without instantiating all training cameras on
the GPU.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import sys
from argparse import ArgumentParser, Namespace
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

import setup_paths  # noqa: F401

from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from render_cluster_teaser_view import (  # noqa: E402
    SyntheticCamera,
    _extract_model_params,
    _look_at_world_view,
    _make_synthetic_overview_camera,
    _render_view,
)
from utils.general_utils import safe_state  # noqa: E402


SCENE0000_FOCUS_CAMERA_VARIANTS = {
    "original": {
        "eye": [0.385996164083, 7.008828726709, 8.853550529131],
        "target": [4.242870153189, 4.308216420114, 1.318577384599],
    },
    "focus_d075": {
        "eye": [0.715002417564, 6.320267617702, 6.501229858398],
        "target": [3.607657909393, 4.294808387756, 0.85],
    },
    "focus_d062": {
        "eye": [1.216396036148, 5.969188017845, 5.521683349609],
        "target": [3.607657909393, 4.294808387756, 0.85],
    },
    "focus_d050": {
        "eye": [1.679220914841, 5.645114541054, 4.617486572266],
        "target": [3.607657909393, 4.294808387756, 0.85],
    },
}


@dataclass
class PCAProjector:
    mean: np.ndarray
    components: np.ndarray
    low: np.ndarray
    high: np.ndarray
    explained_variance_ratio: np.ndarray

    def transform(self, values: np.ndarray, chunk_size: int = 1_000_000) -> np.ndarray:
        """Project ``[..., D]`` values to RGB in ``[0, 1]`` using fixed PCA stats."""
        flat = values.reshape(-1, values.shape[-1]).astype(np.float32, copy=False)
        rgb = np.empty((flat.shape[0], 3), dtype=np.float32)
        denom = np.maximum(self.high - self.low, 1e-6).astype(np.float32)
        for start in range(0, flat.shape[0], chunk_size):
            end = min(start + chunk_size, flat.shape[0])
            projected = (flat[start:end] - self.mean) @ self.components.T
            rgb[start:end] = np.clip((projected - self.low) / denom, 0.0, 1.0)
        return rgb.reshape(*values.shape[:-1], 3)

    def to_json(self) -> dict:
        return {
            "mean": self.mean.tolist(),
            "components": self.components.tolist(),
            "robust_low_percentile_1": self.low.tolist(),
            "robust_high_percentile_99": self.high.tolist(),
            "explained_variance_ratio": self.explained_variance_ratio.tolist(),
        }


def _supports_f_count() -> bool:
    try:
        return "f_count" in inspect.signature(GaussianRasterizationSettings).parameters
    except (TypeError, ValueError):
        return "f_count" in getattr(GaussianRasterizationSettings, "_fields", ())


def _load_gaussian_tensors_with_instance(checkpoint_path: str, device: str = "cuda") -> dict:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    params = _extract_model_params(ckpt)
    if len(params) < 8:
        raise ValueError(f"Checkpoint has no instance feature tensor; len(params)={len(params)}")
    return {
        "active_sh_degree": int(params[0]),
        "xyz": params[1].detach().to(device),
        "features_dc": params[2].detach().to(device),
        "features_rest": params[3].detach().to(device),
        "scaling": params[4].detach().to(device),
        "rotation": params[5].detach().to(device),
        "opacity": params[6].detach().to(device),
        "ins_feat_raw": params[7].detach().to(device),
    }


def _instance_features_for_visualization(tensors: dict) -> torch.Tensor:
    # Matches train_instance.render_features: ins_feat = (pc.get_ins_feat + 1) / 2,
    # where pc.get_ins_feat is L2-normalized.
    return ((F.normalize(tensors["ins_feat_raw"], dim=1) + 1.0) * 0.5).clamp(0.0, 1.0)


def _fit_pca_projector(
    values: np.ndarray,
    max_samples: int = 250_000,
) -> PCAProjector:
    values = values.astype(np.float32, copy=False)
    rng = np.random.default_rng()
    if values.shape[0] > max_samples:
        sample_idx = rng.choice(values.shape[0], size=max_samples, replace=False)
        fit_values = values[sample_idx]
    else:
        fit_values = values

    mean = fit_values.mean(axis=0, dtype=np.float64).astype(np.float32)
    centered = fit_values - mean
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[:3].astype(np.float32)
    if components.shape[0] < 3:
        pad = np.zeros((3 - components.shape[0], values.shape[1]), dtype=np.float32)
        components = np.concatenate([components, pad], axis=0)

    projected_fit = centered @ components.T
    low = np.percentile(projected_fit, 1.0, axis=0).astype(np.float32)
    high = np.percentile(projected_fit, 99.0, axis=0).astype(np.float32)

    variances = (singular_values.astype(np.float64) ** 2) / max(fit_values.shape[0] - 1, 1)
    total = max(float(variances.sum()), 1e-12)
    explained = np.zeros(3, dtype=np.float32)
    explained[: min(3, variances.shape[0])] = (variances[:3] / total).astype(np.float32)
    return PCAProjector(mean=mean, components=components, low=low, high=high, explained_variance_ratio=explained)


def _build_exact_camera(name: str, eye: Sequence[float], target: Sequence[float], args, xyz: torch.Tensor) -> SyntheticCamera:
    xyz_np = xyz.detach().cpu().numpy().astype(np.float32)
    lo = np.percentile(xyz_np, 1.0, axis=0)
    hi = np.percentile(xyz_np, 99.0, axis=0)
    center = 0.5 * (lo + hi)
    radius = float(np.linalg.norm(np.maximum(hi - lo, 1e-3)) * 0.5)

    fovx = math.radians(float(args.overview_fov_deg))
    aspect = float(args.overview_width) / float(args.overview_height)
    fovy = 2.0 * math.atan(math.tan(fovx * 0.5) / aspect)
    eye_np = np.asarray(eye, dtype=np.float32)
    target_np = np.asarray(target, dtype=np.float32)
    distance = float(np.linalg.norm(target_np - eye_np))
    view = SyntheticCamera(
        world_view_transform=_look_at_world_view(eye_np, target_np),
        fovx=fovx,
        fovy=fovy,
        width=int(args.overview_width),
        height=int(args.overview_height),
        image_name=name,
        znear=0.01,
        zfar=max(100.0, distance + 4.0 * radius),
    )
    view.synthetic_metadata = {
        "name": name,
        "bbox_p01": lo.tolist(),
        "bbox_p99": hi.tolist(),
        "bbox_center": center.tolist(),
        "bbox_radius": radius,
        "eye": eye_np.tolist(),
        "target": target_np.tolist(),
        "look_dir": ((target_np - eye_np) / max(distance, 1e-6)).tolist(),
        "fov_deg": float(args.overview_fov_deg),
        "width": int(args.overview_width),
        "height": int(args.overview_height),
        "exact_eye_target": True,
    }
    return view


def _rasterize_feature_channels(
    rasterizer,
    means3D,
    means2D,
    shs,
    colors_precomp,
    feature_precomp,
    opacities,
    scales,
    rotations,
    cov3D_precomp,
):
    rendered_image = None
    radii = None
    rendered_channels = []
    for ch in range(feature_precomp.shape[1]):
        render_out = rasterizer(
            means3D=means3D,
            means2D=means2D,
            shs=shs,
            colors_precomp=colors_precomp,
            language_feature_precomp=feature_precomp[:, ch : ch + 1],
            opacities=opacities,
            scales=scales,
            rotations=rotations,
            cov3D_precomp=cov3D_precomp,
        )
        if not isinstance(render_out, tuple) or len(render_out) < 3:
            raise RuntimeError("Rasterizer did not return (rendered_image, feature, radii) for feature rendering")
        rendered_image_ch, feature_ch, radii_ch = render_out[:3]
        if rendered_image is None:
            rendered_image = rendered_image_ch
            radii = radii_ch
        rendered_channels.append(feature_ch[:1])
    return rendered_image, torch.cat(rendered_channels, dim=0), radii


@torch.no_grad()
def _render_instance_feature_map(
    view,
    tensors: dict,
    pipe,
    background: torch.Tensor,
    scaling_modifier: float,
):
    xyz = tensors["xyz"]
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
        include_feature=True,
    )
    if _supports_f_count():
        settings_kwargs["f_count"] = False
    rasterizer = GaussianRasterizer(raster_settings=GaussianRasterizationSettings(**settings_kwargs))

    shs = torch.cat([tensors["features_dc"], tensors["features_rest"]], dim=1)
    instance_features = _instance_features_for_visualization(tensors)
    feature_precomp = torch.cat(
        [instance_features, torch.ones_like(instance_features[:, :1])],
        dim=1,
    )

    rendered_image, rendered_feature, radii = _rasterize_feature_channels(
        rasterizer=rasterizer,
        means3D=xyz,
        means2D=screenspace_points,
        shs=shs,
        colors_precomp=None,
        feature_precomp=feature_precomp,
        opacities=torch.sigmoid(tensors["opacity"]),
        scales=torch.exp(tensors["scaling"]),
        rotations=F.normalize(tensors["rotation"], dim=-1),
        cov3D_precomp=None,
    )
    return {
        "render": rendered_image,
        "ins_feat": rendered_feature[:-1],
        "silhouette": rendered_feature[-1:],
        "radii": radii,
    }


def _save_rgb_array(rgb: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8)).save(path)


def _save_feature_channel_groups(feature_map: torch.Tensor, out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    feat = feature_map.detach().float().cpu()
    feat_min = feat.min()
    feat_max = feat.max()
    if feat_max > feat_min:
        feat = (feat - feat_min) / (feat_max - feat_min)

    paths = []
    feature_dim = int(feat.shape[0])
    for start in range(0, feature_dim, 3):
        end = min(start + 3, feature_dim)
        rgb = torch.zeros(3, feat.shape[1], feat.shape[2], dtype=feat.dtype)
        rgb[: end - start] = feat[start:end]
        path = out_dir / f"instance_feature_channels_{start}-{end - 1}.png"
        torchvision.utils.save_image(rgb, path)
        paths.append(str(path))
    return paths


def _save_instance_render_products(
    view,
    tensors: dict,
    pipe,
    background: torch.Tensor,
    projector: PCAProjector,
    gaussian_pca_colors: torch.Tensor,
    out_dir: Path,
    args,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rgb = _render_view(view, tensors, pipe, background, args.scaling_modifier, override_color=None)
    gaussian_pca = _render_view(
        view,
        tensors,
        pipe,
        background,
        args.scaling_modifier,
        override_color=gaussian_pca_colors.to(device=tensors["xyz"].device, dtype=tensors["xyz"].dtype),
    )
    feature_pkg = _render_instance_feature_map(view, tensors, pipe, background, args.scaling_modifier)
    feature_map = feature_pkg["ins_feat"]
    silhouette = feature_pkg["silhouette"].detach().float().cpu()

    rgb_path = out_dir / "rgb_render.png"
    gaussian_pca_path = out_dir / "instance_feature_gaussian_pca_color_render.png"
    feature_pca_path = out_dir / "instance_feature_pca_render.png"
    silhouette_path = out_dir / "instance_feature_silhouette.png"
    feature_rgb_path = out_dir / "instance_feature_raster_rgb.png"

    torchvision.utils.save_image(rgb.detach().cpu(), rgb_path)
    torchvision.utils.save_image(gaussian_pca.detach().cpu(), gaussian_pca_path)
    torchvision.utils.save_image(feature_pkg["render"].detach().cpu(), feature_rgb_path)
    torchvision.utils.save_image(silhouette.clamp(0.0, 1.0), silhouette_path)
    channel_paths = _save_feature_channel_groups(feature_map, out_dir)

    feat_np = feature_map.detach().float().cpu().numpy().transpose(1, 2, 0)
    valid = silhouette.squeeze(0).numpy() > float(args.silhouette_threshold)
    pca_rgb = projector.transform(feat_np)
    pca_rgb[~valid] = np.asarray(args.invalid_rgb, dtype=np.float32)
    _save_rgb_array(pca_rgb, feature_pca_path)

    summary = {
        "image_name": str(getattr(view, "image_name", "synthetic_view")),
        "camera": getattr(view, "synthetic_metadata", None),
        "rgb_render": str(rgb_path),
        "feature_raster_rgb": str(feature_rgb_path),
        "instance_feature_gaussian_pca_color_render": str(gaussian_pca_path),
        "instance_feature_pca_render": str(feature_pca_path),
        "instance_feature_channel_groups": channel_paths,
        "silhouette": str(silhouette_path),
        "silhouette_threshold": float(args.silhouette_threshold),
        "valid_pixel_count": int(valid.sum()),
        "valid_pixel_ratio": float(valid.mean()),
        "scaling_modifier": float(args.scaling_modifier),
        "feature_dim": int(feature_map.shape[0]),
        "render_size": [int(view.image_width), int(view.image_height)],
    }
    (out_dir / "render_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _make_contact_sheet(image_paths: Sequence[Path], labels: Sequence[str], output_path: Path, cols: int = 2) -> Optional[str]:
    existing = [(p, label) for p, label in zip(image_paths, labels) if p.exists()]
    if not existing:
        return None

    thumbs = []
    thumb_w = 520
    label_h = 30
    for path, label in existing:
        img = Image.open(path).convert("RGB")
        scale = thumb_w / img.width
        thumb_h = max(1, int(round(img.height * scale)))
        img = img.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (thumb_w, thumb_h + label_h), "white")
        canvas.paste(img, (0, label_h))
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 7), label, fill=(0, 0, 0))
        thumbs.append(canvas)

    rows = int(math.ceil(len(thumbs) / cols))
    cell_w = max(t.width for t in thumbs)
    cell_h = max(t.height for t in thumbs)
    sheet = Image.new("RGB", (cell_w * cols, cell_h * rows), "white")
    for idx, thumb in enumerate(thumbs):
        x = (idx % cols) * cell_w
        y = (idx // cols) * cell_h
        sheet.paste(thumb, (x, y))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)
    return str(output_path)


def _sam_palette(num_colors: int = 300) -> np.ndarray:
    rng = np.random.default_rng()
    colors = rng.integers(100, 256, size=(num_colors, 3), dtype=np.uint8)
    colors[0] = np.array([0, 0, 0], dtype=np.uint8)
    return colors


def _save_train_sam_level_masks(
    source_path: str,
    out_dir: Path,
    level: int = 3,
    filter_th: int = 50,
    montage_count: int = 24,
) -> dict:
    source = Path(source_path)
    transforms_path = source / "transforms_train.json"
    if not transforms_path.exists():
        raise FileNotFoundError(f"Missing {transforms_path}")
    with transforms_path.open("r", encoding="utf-8") as f:
        transforms = json.load(f)

    root = out_dir / f"train_gt_sam_level{int(level)}"
    raw_dir = root / "raw_ids_npy"
    label_dir = root / "label_png_uint16"
    color_dir = root / "color_png"
    for d in (raw_dir, label_dir, color_dir):
        d.mkdir(parents=True, exist_ok=True)

    colors = _sam_palette()
    entries = []
    color_paths = []
    labels = []
    frames = transforms.get("frames", [])
    for idx, frame in enumerate(frames):
        image_name = Path(frame["file_path"]).stem
        sam_path = source / "language_features" / f"{image_name}_s.npy"
        if not sam_path.exists():
            raise FileNotFoundError(f"Missing SAM mask file: {sam_path}")
        sam = np.load(sam_path)
        if sam.ndim != 3 or level < 0 or level >= sam.shape[0]:
            raise ValueError(f"Unexpected SAM shape {sam.shape} for {sam_path}; requested level={level}")
        mask_id = sam[level].astype(np.int32, copy=False)
        prefix = f"{idx:05d}_{image_name}"

        raw_path = raw_dir / f"{prefix}.npy"
        np.save(raw_path, mask_id)

        # Exact IDs are preserved in .npy. For PNG labels, reserve 0 for -1/background.
        label_png = np.where(mask_id < 0, 0, mask_id + 1).astype(np.uint16)
        label_path = label_dir / f"{prefix}.png"
        Image.fromarray(label_png, mode="I;16").save(label_path)

        color = np.zeros((*mask_id.shape, 3), dtype=np.uint8)
        valid = mask_id >= 0
        if valid.any():
            color[valid] = colors[np.mod(mask_id[valid], len(colors))]
        color_path = color_dir / f"{prefix}.png"
        Image.fromarray(color).save(color_path)
        if len(color_paths) < montage_count:
            color_paths.append(color_path)
            labels.append(f"{idx:03d} {image_name}")

        unique_ids, counts = np.unique(mask_id, return_counts=True)
        fg = unique_ids >= 0
        valid_counts = counts[fg]
        num_valid_after_filter = int((valid_counts >= filter_th).sum()) if valid_counts.size else 0
        entries.append(
            {
                "index": idx,
                "image_name": image_name,
                "sam_path": str(sam_path),
                "raw_ids_npy": str(raw_path),
                "label_png_uint16": str(label_path),
                "color_png": str(color_path),
                "height": int(mask_id.shape[0]),
                "width": int(mask_id.shape[1]),
                "min_id": int(mask_id.min()),
                "max_id": int(mask_id.max()),
                "num_unique_ids_including_background": int(unique_ids.shape[0]),
                "num_foreground_ids": int(fg.sum()),
                "num_foreground_ids_after_filter_th": num_valid_after_filter,
            }
        )

    montage_path = _make_contact_sheet(
        color_paths,
        labels,
        root / f"sam_level{int(level)}_first{len(color_paths)}_montage.png",
        cols=4,
    )
    summary = {
        "source_path": str(source),
        "transforms_train": str(transforms_path),
        "sam_level": int(level),
        "filter_th_reference": int(filter_th),
        "num_train_views": int(len(frames)),
        "raw_ids_dir": str(raw_dir),
        "label_png_uint16_dir": str(label_dir),
        "color_png_dir": str(color_dir),
        "montage": montage_path,
        "entries": entries,
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _build_views(args, tensors: dict) -> list[tuple[str, SyntheticCamera]]:
    if args.scene0000_focus_variants:
        return [
            (name, _build_exact_camera(name, spec["eye"], spec["target"], args, tensors["xyz"]))
            for name, spec in SCENE0000_FOCUS_CAMERA_VARIANTS.items()
        ]
    if args.overview_eye is not None or args.overview_target is not None:
        if args.overview_eye is None or args.overview_target is None:
            raise ValueError("--overview_eye and --overview_target must be provided together")
        return [
            (
                "synthetic_exact_eye_target",
                _build_exact_camera("synthetic_exact_eye_target", args.overview_eye, args.overview_target, args, tensors["xyz"]),
            )
        ]
    return [("synthetic_overview", _make_synthetic_overview_camera(args, tensors["xyz"]))]


def main() -> None:
    torch.set_default_dtype(torch.float32)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--source_path", required=True, help="Scene root containing transforms_train.json and language_features")
    parser.add_argument("--checkpoint", required=True, help="Stage-1 checkpoint with Gaussian instance features")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--white_background", action="store_true", help="Use white render background")
    parser.add_argument("--scaling_modifier", type=float, default=1.0)
    parser.add_argument("--silhouette_threshold", type=float, default=0.03)
    parser.add_argument("--invalid_rgb", type=float, nargs=3, default=[1.0, 1.0, 1.0], metavar=("R", "G", "B"))
    parser.add_argument("--quiet", action="store_true")

    parser.add_argument("--scene0000_focus_variants", action="store_true", help="Render the four established scene0000_00 teaser cameras")
    parser.add_argument("--overview_fov_deg", type=float, default=75.0)
    parser.add_argument("--overview_width", type=int, default=1400)
    parser.add_argument("--overview_height", type=int, default=1000)
    parser.add_argument("--overview_eye", type=float, nargs=3, default=None)
    parser.add_argument("--overview_target", type=float, nargs=3, default=None)
    # Defaults used only by _make_synthetic_overview_camera fallback.
    parser.add_argument("--overview_yaw_deg", type=float, default=-35.0)
    parser.add_argument("--overview_elevation_deg", type=float, default=60.0)
    parser.add_argument("--overview_distance_scale", type=float, default=1.15)
    parser.add_argument("--overview_forward_shift", type=float, default=0.0)
    parser.add_argument("--overview_right_shift", type=float, default=0.0)
    parser.add_argument("--overview_up_shift", type=float, default=0.0)

    parser.add_argument("--save_train_sam_level3", action="store_true")
    parser.add_argument("--sam_level", type=int, default=3)
    parser.add_argument("--sam_filter_th", type=int, default=50)
    parser.add_argument("--sam_montage_count", type=int, default=24)
    args = parser.parse_args()

    safe_state(args.quiet)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe = Namespace(debug=False)

    tensors = _load_gaussian_tensors_with_instance(args.checkpoint, device="cuda")
    instance_features = _instance_features_for_visualization(tensors).detach().cpu().numpy().astype(np.float32)
    projector = _fit_pca_projector(instance_features)
    gaussian_pca_colors_np = projector.transform(instance_features)
    gaussian_pca_colors = torch.from_numpy(gaussian_pca_colors_np).float().cuda()
    (out_dir / "instance_feature_pca_fit.json").write_text(json.dumps(projector.to_json(), indent=2), encoding="utf-8")

    background = torch.tensor(
        [1.0, 1.0, 1.0] if args.white_background else [0.0, 0.0, 0.0],
        dtype=torch.float32,
        device="cuda",
    )

    render_summaries = []
    for name, view in _build_views(args, tensors):
        print(f"Rendering instance features: {name}")
        render_summaries.append(
            _save_instance_render_products(
                view=view,
                tensors=tensors,
                pipe=pipe,
                background=background,
                projector=projector,
                gaussian_pca_colors=gaussian_pca_colors,
                out_dir=out_dir / "instance_feature" / name,
                args=args,
            )
        )

    contact_feature = _make_contact_sheet(
        [Path(s["instance_feature_pca_render"]) for s in render_summaries],
        [s["image_name"] for s in render_summaries],
        out_dir / "comparison_sheets" / "instance_feature_pca_render_compare.png",
        cols=2,
    )
    contact_gaussian = _make_contact_sheet(
        [Path(s["instance_feature_gaussian_pca_color_render"]) for s in render_summaries],
        [s["image_name"] for s in render_summaries],
        out_dir / "comparison_sheets" / "instance_feature_gaussian_pca_color_render_compare.png",
        cols=2,
    )

    sam_summary = None
    if args.save_train_sam_level3:
        print(f"Saving all train-view GT SAM level {args.sam_level} masks")
        sam_summary = _save_train_sam_level_masks(
            source_path=args.source_path,
            out_dir=out_dir,
            level=int(args.sam_level),
            filter_th=int(args.sam_filter_th),
            montage_count=int(args.sam_montage_count),
        )

    summary = {
        "source_path": str(Path(args.source_path).resolve()),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "output_dir": str(out_dir),
        "num_gaussians": int(tensors["xyz"].shape[0]),
        "instance_feature_dim": int(tensors["ins_feat_raw"].shape[1]),
        "feature_visualization_matches_train_instance": {
            "normalization": "F.normalize(ins_feat_raw, dim=1), then (x + 1) / 2",
            "rasterizer_feature_path": True,
            "channel_triplets_saved": True,
            "pca_projector_fit_scope": "per-Gaussian instance features, reused for all rendered views",
        },
        "render_summaries": render_summaries,
        "comparison_sheets": {
            "rendered_feature_pca": contact_feature,
            "gaussian_pca_color_render": contact_gaussian,
        },
        "train_sam_level_summary": {
            "summary_json": str(out_dir / f"train_gt_sam_level{int(args.sam_level)}" / "summary.json")
            if sam_summary
            else None,
            "num_train_views": sam_summary["num_train_views"] if sam_summary else None,
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nSaved instance feature visualization")
    print(f"  Output: {out_dir}")
    print(f"  Summary: {out_dir / 'summary.json'}")
    if contact_feature:
        print(f"  Rendered feature PCA comparison: {contact_feature}")
    if sam_summary:
        print(f"  Train SAM level {args.sam_level} masks: {out_dir / f'train_gt_sam_level{int(args.sam_level)}'}")


if __name__ == "__main__":
    main()
