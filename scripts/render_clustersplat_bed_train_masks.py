#!/usr/bin/env python3
"""Render ClusterSplat selected-cluster masks against GT object masks.

For the scene0000_00 teaser case this selects train views where the bed GT
object mask is largest/most visible, then renders the corresponding predicted
2D mask by rasterizing the selected ClusterSplat cluster.
"""

from __future__ import annotations

import json
import math
import os
import sys
from argparse import ArgumentParser
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
import torchvision
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

import setup_paths  # noqa: F401

from arguments import ModelParams, PipelineParams  # noqa: E402
from render_cluster_teaser_view import _load_gaussian_tensors, _render_view  # noqa: E402
from utils.general_utils import safe_state  # noqa: E402
from utils.graphics_utils import focal2fov, fov2focal, getProjectionMatrix, getWorld2View2  # noqa: E402


class LightweightCamera:
    """Camera object compatible with the local Gaussian rasterizer.

    This intentionally avoids ``scene.Camera`` so batch visualization does not
    load every train-view SAM tensor to CUDA.
    """

    def __init__(
        self,
        uid: int,
        image_name: str,
        R: np.ndarray,
        T: np.ndarray,
        fovx: float,
        fovy: float,
        image: torch.Tensor,
    ):
        self.uid = int(uid)
        self.colmap_id = int(uid)
        self.image_name = image_name
        self.R = R
        self.T = T
        self.FoVx = float(fovx)
        self.FoVy = float(fovy)
        self.original_image = image.clamp(0.0, 1.0)
        self.image_height = int(image.shape[1])
        self.image_width = int(image.shape[2])
        self.znear = 0.01
        self.zfar = 100.0
        self.world_view_transform = torch.tensor(
            getWorld2View2(R, T, np.array([0.0, 0.0, 0.0]), 1.0),
            dtype=torch.float32,
            device="cuda",
        ).transpose(0, 1)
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


def _camera_name_map(cameras: Sequence) -> dict[str, tuple[int, object]]:
    mapping = {}
    for idx, cam in enumerate(cameras):
        name = str(getattr(cam, "image_name", f"view_{idx:05d}"))
        mapping[name] = (idx, cam)
        mapping[Path(name).stem] = (idx, cam)
    return mapping


def _load_train_transform_frames(source_path: Path) -> tuple[dict, list[dict]]:
    transforms_path = source_path / "transforms_train.json"
    if not transforms_path.exists():
        raise FileNotFoundError(f"Missing {transforms_path}")
    with transforms_path.open("r", encoding="utf-8") as f:
        contents = json.load(f)
    frames = contents.get("frames", [])
    if not frames:
        raise ValueError(f"No train frames in {transforms_path}")
    return contents, frames


def _frame_image_name(frame: dict) -> str:
    return Path(frame["file_path"]).stem


def _resolve_image_path(source_path: Path, file_path: str) -> Path:
    candidate = source_path / file_path
    if candidate.suffix and candidate.exists():
        return candidate
    if file_path.startswith("color/"):
        images_candidate = source_path / file_path.replace("color/", "images/", 1)
        if images_candidate.suffix and images_candidate.exists():
            return images_candidate
    search_bases = [source_path / file_path]
    if file_path.startswith("color/"):
        search_bases.append(source_path / file_path.replace("color/", "images/", 1))
    for base in search_bases:
        if base.suffix:
            continue
        for ext in (".jpg", ".png", ".jpeg"):
            p = base.with_suffix(ext)
            if p.exists():
                return p
    raise FileNotFoundError(f"Could not resolve image path for frame file_path={file_path!r}")


def _pil_to_tensor_rgb(image_path: Path, white_background: bool) -> torch.Tensor:
    with Image.open(image_path) as img:
        if img.mode == "RGBA":
            arr = np.array(img).astype(np.float32) / 255.0
            bg = np.array([1.0, 1.0, 1.0], dtype=np.float32) if white_background else np.array([0.0, 0.0, 0.0], dtype=np.float32)
            rgb = arr[..., :3] * arr[..., 3:4] + bg * (1.0 - arr[..., 3:4])
        else:
            rgb = np.array(img.convert("RGB")).astype(np.float32) / 255.0
    return torch.from_numpy(rgb).permute(2, 0, 1).contiguous()


def _load_selected_train_cameras(source_path: Path, image_names: Sequence[str], white_background: bool) -> list[LightweightCamera]:
    contents, frames = _load_train_transform_frames(source_path)
    selected = set(str(name) for name in image_names)

    if "camera_angle_x" in contents:
        fovx_global = float(contents["camera_angle_x"])
        use_fov = True
        fl_x = fl_y = None
        w = h = None
    elif "fl_x" in contents:
        use_fov = False
        fl_x = float(contents["fl_x"])
        fl_y = float(contents.get("fl_y", fl_x))
        w = contents.get("w")
        h = contents.get("h")
    else:
        raise ValueError("transforms_train.json must contain either camera_angle_x or fl_x/fl_y")

    cameras = []
    for idx, frame in enumerate(frames):
        image_name = _frame_image_name(frame)
        if image_name not in selected:
            continue

        image_path = _resolve_image_path(source_path, frame["file_path"])
        image = _pil_to_tensor_rgb(image_path, white_background=white_background)

        c2w = np.array(frame["transform_matrix"], dtype=np.float32)
        c2w[:3, 1:3] *= -1
        w2c = np.linalg.inv(c2w)
        R = np.transpose(w2c[:3, :3])
        T = w2c[:3, 3]

        if use_fov:
            fovx = fovx_global
            fovy = focal2fov(fov2focal(fovx, int(image.shape[2])), int(image.shape[1]))
        else:
            frame_fl_x = float(frame.get("fl_x", fl_x))
            frame_fl_y = float(frame.get("fl_y", fl_y))
            frame_w = int(frame.get("w", w if w else int(image.shape[2])))
            frame_h = int(frame.get("h", h if h else int(image.shape[1])))
            fovx = focal2fov(frame_fl_x, frame_w)
            fovy = focal2fov(frame_fl_y, frame_h)

        cameras.append(
            LightweightCamera(
                uid=idx,
                image_name=image_name,
                R=R,
                T=T,
                fovx=fovx,
                fovy=fovy,
                image=image,
            )
        )

    missing = selected.difference({cam.image_name for cam in cameras})
    if missing:
        raise ValueError(f"Selected image names not found in transforms_train.json: {sorted(missing)}")
    order = {name: i for i, name in enumerate(image_names)}
    cameras.sort(key=lambda cam: order[cam.image_name])
    return cameras


def _load_rgb_from_camera(view) -> torch.Tensor:
    if not hasattr(view, "original_image"):
        raise ValueError(f"Camera {getattr(view, 'image_name', '<unknown>')} has no original_image")
    return view.original_image.detach().float().cpu().clamp(0.0, 1.0)


def _load_gt_mask(mask_path: Path, height: int, width: int) -> torch.Tensor:
    mask_img = Image.open(mask_path).convert("L")
    if mask_img.size != (width, height):
        mask_img = mask_img.resize((width, height), Image.Resampling.NEAREST)
    mask = torch.from_numpy((np.array(mask_img) > 127).astype(np.float32)).unsqueeze(0)
    return mask


def _save_mask(mask: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torchvision.utils.save_image(mask.detach().float().cpu().clamp(0.0, 1.0), path)


def _overlay_binary(rgb: torch.Tensor, mask: torch.Tensor, color: Sequence[float], alpha: float, dim: float = 0.55) -> torch.Tensor:
    rgb = rgb.detach().float().cpu().clamp(0.0, 1.0)
    mask = mask.detach().float().cpu().clamp(0.0, 1.0)
    color_t = torch.tensor(color, dtype=rgb.dtype).view(3, 1, 1)
    base = rgb * dim
    return (base * (1.0 - alpha * mask) + color_t * (alpha * mask)).clamp(0.0, 1.0)


def _overlay_soft(rgb: torch.Tensor, mask: torch.Tensor, color: Sequence[float], alpha_scale: float, dim: float = 0.55) -> torch.Tensor:
    rgb = rgb.detach().float().cpu().clamp(0.0, 1.0)
    mask = mask.detach().float().cpu().clamp(0.0, 1.0)
    color_t = torch.tensor(color, dtype=rgb.dtype).view(3, 1, 1)
    alpha = (alpha_scale * mask).clamp(0.0, alpha_scale)
    base = rgb * dim
    return (base * (1.0 - alpha) + color_t * alpha).clamp(0.0, 1.0)


def _overlay_gt_pred(rgb: torch.Tensor, gt: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
    """Combined overlay: GT-only green, pred-only yellow, overlap cyan."""
    rgb = rgb.detach().float().cpu().clamp(0.0, 1.0)
    gt = gt.detach().bool().cpu()
    pred = pred.detach().bool().cpu()
    out = (rgb * 0.38).clone()

    gt_only = gt & ~pred
    pred_only = pred & ~gt
    overlap = gt & pred
    colors = {
        "gt_only": torch.tensor([0.0, 1.0, 0.0]).view(3, 1, 1),
        "pred_only": torch.tensor([1.0, 0.9, 0.0]).view(3, 1, 1),
        "overlap": torch.tensor([0.0, 0.85, 1.0]).view(3, 1, 1),
    }
    for mask, color in [(gt_only, colors["gt_only"]), (pred_only, colors["pred_only"]), (overlap, colors["overlap"])]:
        mask_f = mask.float()
        out = out * (1.0 - 0.78 * mask_f) + color * (0.78 * mask_f)
    return out.clamp(0.0, 1.0)


def _tensor_to_pil(img: torch.Tensor) -> Image.Image:
    arr = img.detach().float().cpu().clamp(0.0, 1.0)
    if arr.ndim == 3 and arr.shape[0] in (1, 3):
        arr = arr.permute(1, 2, 0)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr.repeat(1, 1, 3)
    return Image.fromarray((arr.numpy() * 255.0).round().astype(np.uint8))


def _make_grid(
    rows: list[dict],
    output_path: Path,
    columns: Sequence[tuple[str, str]],
    thumb_w: int = 260,
) -> str:
    label_h = 34
    header_h = 30
    cells: list[list[Image.Image]] = []
    for row in rows:
        row_imgs = []
        for key, header in columns:
            img = Image.open(row[key]).convert("RGB")
            scale = thumb_w / img.width
            thumb_h = max(1, int(round(img.height * scale)))
            img = img.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (thumb_w, thumb_h + label_h), "white")
            canvas.paste(img, (0, label_h))
            draw = ImageDraw.Draw(canvas)
            if key == columns[0][0]:
                text = f"rank {row['rank']:02d} view {row['image_name']} area {row['gt_area']}"
            else:
                text = header
            draw.text((6, 9), text, fill=(0, 0, 0))
            row_imgs.append(canvas)
        cells.append(row_imgs)

    cell_w = thumb_w
    cell_h = max(cell.height for row in cells for cell in row)
    sheet = Image.new("RGB", (cell_w * len(columns), header_h + cell_h * len(cells)), "white")
    draw = ImageDraw.Draw(sheet)
    for col_idx, (_, header) in enumerate(columns):
        draw.text((col_idx * cell_w + 6, 8), header, fill=(0, 0, 0))
    for row_idx, row_imgs in enumerate(cells):
        for col_idx, img in enumerate(row_imgs):
            sheet.paste(img, (col_idx * cell_w, header_h + row_idx * cell_h))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)
    return str(output_path)


def _select_visible_views(
    source_path: Path,
    object_id: int,
    available_frame_names: dict[str, int],
    num_views: int,
    min_gt_area: int,
) -> list[dict]:
    mask_dir = source_path / "frame_train" / f"obj{int(object_id):03d}" / "masks"
    if not mask_dir.exists():
        raise FileNotFoundError(f"Missing GT object mask directory: {mask_dir}")
    candidates = []
    for mask_path in sorted(mask_dir.glob("*.png")):
        image_name = mask_path.stem
        if image_name not in available_frame_names:
            continue
        with Image.open(mask_path).convert("L") as img:
            arr = np.array(img)
        binary = arr > 127
        area = int(binary.sum())
        if area < int(min_gt_area):
            continue
        ys, xs = np.nonzero(binary)
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if area > 0 else None
        candidates.append(
            {
                "image_name": image_name,
                "view_index": int(available_frame_names[image_name]),
                "gt_mask_path": str(mask_path),
                "gt_area": area,
                "gt_area_ratio": float(area / max(binary.size, 1)),
                "gt_bbox_xyxy": bbox,
            }
        )

    candidates.sort(key=lambda row: row["gt_area"], reverse=True)
    if len(candidates) < num_views:
        print(f"⚠️ Requested {num_views} views but only found {len(candidates)} candidates with min_gt_area={min_gt_area}")
    selected = candidates[: int(num_views)]
    for rank, row in enumerate(selected, 1):
        row["rank"] = rank
    return selected


def _compute_metrics(gt: torch.Tensor, pred: torch.Tensor) -> dict:
    gt_b = gt.bool()
    pred_b = pred.bool()
    inter = int((gt_b & pred_b).sum().item())
    union = int((gt_b | pred_b).sum().item())
    pred_area = int(pred_b.sum().item())
    gt_area = int(gt_b.sum().item())
    return {
        "gt_pixels": gt_area,
        "pred_pixels": pred_area,
        "intersection_pixels": inter,
        "union_pixels": union,
        "iou": float(inter / union) if union else 0.0,
        "precision": float(inter / pred_area) if pred_area else 0.0,
        "recall": float(inter / gt_area) if gt_area else 0.0,
    }


def main() -> None:
    torch.set_default_dtype(torch.float32)
    parser = ArgumentParser(description=__doc__)
    lp = ModelParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--checkpoint", required=True, help="Stage-1 Gaussian checkpoint used for ClusterSplat labels")
    parser.add_argument("--labels", required=True, help="Per-Gaussian cluster_labels.npy")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--object_id", type=int, default=37, help="ScanNet/ScanRefer object id, e.g. bed obj037")
    parser.add_argument("--cluster_id", type=int, default=58, help="Selected ClusterSplat cluster id")
    parser.add_argument("--num_views", type=int, default=10)
    parser.add_argument("--min_gt_area", type=int, default=1)
    parser.add_argument("--mask_threshold", type=float, default=0.10)
    parser.add_argument("--rgb_scaling_modifier", type=float, default=1.0)
    parser.add_argument("--pred_scaling_modifier", type=float, default=0.7)
    parser.add_argument("--mask_type", default="gt_mask")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    safe_state(args.quiet)
    dataset = lp.extract(args)
    pipe = pp.extract(args)
    source_path = Path(dataset.source_path)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tensors = _load_gaussian_tensors(args.checkpoint, device="cuda")
    labels_np = np.load(args.labels).astype(np.int64).reshape(-1)
    if labels_np.shape[0] != int(tensors["xyz"].shape[0]):
        raise ValueError(f"labels N={labels_np.shape[0]} != checkpoint N={tensors['xyz'].shape[0]}")

    selected_np = labels_np == int(args.cluster_id)
    if not selected_np.any():
        raise ValueError(f"cluster_id={args.cluster_id} has no Gaussians")
    selected_t = torch.from_numpy(selected_np).to(device=tensors["xyz"].device)
    target_opacity = torch.sigmoid(tensors["opacity"]) * selected_t.to(tensors["opacity"].dtype).view(-1, 1)
    target_colors = torch.ones((labels_np.shape[0], 3), dtype=tensors["xyz"].dtype, device=tensors["xyz"].device)

    _, train_frames = _load_train_transform_frames(source_path)
    available_frame_names = {_frame_image_name(frame): idx for idx, frame in enumerate(train_frames)}
    selected_views = _select_visible_views(
        source_path=source_path,
        object_id=int(args.object_id),
        available_frame_names=available_frame_names,
        num_views=int(args.num_views),
        min_gt_area=int(args.min_gt_area),
    )
    train_cameras = _load_selected_train_cameras(
        source_path=source_path,
        image_names=[row["image_name"] for row in selected_views],
        white_background=bool(dataset.white_background),
    )
    if not train_cameras:
        raise ValueError("No selected train cameras available")
    cam_map = _camera_name_map(train_cameras)

    bg_rgb = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0], dtype=torch.float32, device="cuda")
    bg_black = torch.zeros(3, dtype=torch.float32, device="cuda")
    bg_white = torch.ones(3, dtype=torch.float32, device="cuda")

    rows = []
    for row in selected_views:
        image_name = row["image_name"]
        _, view = cam_map[image_name]
        view_dir = out_dir / f"rank_{row['rank']:02d}_view_{image_name}"
        view_dir.mkdir(parents=True, exist_ok=True)

        rgb = _load_rgb_from_camera(view)
        render_rgb = _render_view(view, tensors, pipe, bg_rgb, float(args.rgb_scaling_modifier), override_color=None)
        pred_mask_rgb = _render_view(
            view,
            tensors,
            pipe,
            bg_black,
            float(args.pred_scaling_modifier),
            override_color=target_colors,
            opacity_override=target_opacity,
        )
        pred_soft = pred_mask_rgb.detach().float().mean(dim=0, keepdim=True).cpu().clamp(0.0, 1.0)
        pred_binary = (pred_soft >= float(args.mask_threshold)).float()
        pred_object_rgb = _render_view(
            view,
            tensors,
            pipe,
            bg_white,
            float(args.pred_scaling_modifier),
            override_color=None,
            opacity_override=target_opacity,
        )
        gt = _load_gt_mask(Path(row["gt_mask_path"]), int(view.image_height), int(view.image_width))

        paths = {
            "camera_image": view_dir / "camera_image.png",
            "rgb_render": view_dir / "rgb_render.png",
            "gt_mask": view_dir / "gt_mask_obj037.png",
            "pred_mask_soft": view_dir / "pred_mask_cluster0058_soft.png",
            "pred_mask_binary": view_dir / f"pred_mask_cluster0058_binary_t{int(round(args.mask_threshold * 100)):02d}.png",
            "pred_object_rgb_on_white": view_dir / "pred_object_rgb_on_white.png",
            "gt_overlay": view_dir / "gt_mask_overlay_green.png",
            "pred_soft_overlay": view_dir / "pred_mask_soft_overlay_yellow.png",
            "pred_binary_overlay": view_dir / "pred_mask_binary_overlay_yellow.png",
            "gt_pred_overlay": view_dir / "gt_pred_comparison_overlay.png",
        }
        torchvision.utils.save_image(rgb, paths["camera_image"])
        torchvision.utils.save_image(render_rgb.detach().cpu().clamp(0.0, 1.0), paths["rgb_render"])
        _save_mask(gt, paths["gt_mask"])
        _save_mask(pred_soft, paths["pred_mask_soft"])
        _save_mask(pred_binary, paths["pred_mask_binary"])
        torchvision.utils.save_image(pred_object_rgb.detach().cpu().clamp(0.0, 1.0), paths["pred_object_rgb_on_white"])
        torchvision.utils.save_image(_overlay_binary(rgb, gt, [0.0, 1.0, 0.0], alpha=0.78), paths["gt_overlay"])
        torchvision.utils.save_image(_overlay_soft(rgb, pred_soft, [1.0, 0.9, 0.0], alpha_scale=0.88), paths["pred_soft_overlay"])
        torchvision.utils.save_image(_overlay_binary(rgb, pred_binary, [1.0, 0.9, 0.0], alpha=0.78), paths["pred_binary_overlay"])
        torchvision.utils.save_image(_overlay_gt_pred(rgb, gt, pred_binary), paths["gt_pred_overlay"])

        metrics = _compute_metrics(gt, pred_binary)
        out_row = {
            **row,
            "cluster_id": int(args.cluster_id),
            "num_cluster_gaussians": int(selected_np.sum()),
            "image_width": int(view.image_width),
            "image_height": int(view.image_height),
            "mask_threshold": float(args.mask_threshold),
            "rgb_scaling_modifier": float(args.rgb_scaling_modifier),
            "pred_scaling_modifier": float(args.pred_scaling_modifier),
            **metrics,
            **{key: str(path) for key, path in paths.items()},
        }
        rows.append(out_row)
        (view_dir / "summary.json").write_text(json.dumps(out_row, indent=2), encoding="utf-8")

    columns = [
        ("camera_image", "camera"),
        ("gt_mask", "GT mask"),
        ("pred_mask_soft", "pred soft"),
        ("pred_mask_binary", "pred binary"),
        ("gt_pred_overlay", "GT/pred overlay"),
    ]
    sheet_path = _make_grid(rows, out_dir / "comparison_sheets" / "bed_obj037_cluster0058_gt_pred_masks_top10.png", columns)
    overlay_sheet = _make_grid(
        rows,
        out_dir / "comparison_sheets" / "bed_obj037_cluster0058_overlays_top10.png",
        [
            ("camera_image", "camera"),
            ("gt_overlay", "GT green"),
            ("pred_soft_overlay", "pred soft yellow"),
            ("pred_binary_overlay", "pred binary yellow"),
            ("gt_pred_overlay", "GT/pred overlay"),
        ],
    )

    summary = {
        "source_path": str(source_path),
        "checkpoint": args.checkpoint,
        "labels": args.labels,
        "object_id": int(args.object_id),
        "cluster_id": int(args.cluster_id),
        "num_cluster_gaussians": int(selected_np.sum()),
        "selection": "top train views by GT object mask foreground area",
        "num_views_requested": int(args.num_views),
        "num_views_saved": int(len(rows)),
        "mask_threshold": float(args.mask_threshold),
        "rgb_scaling_modifier": float(args.rgb_scaling_modifier),
        "pred_scaling_modifier": float(args.pred_scaling_modifier),
        "comparison_sheet": sheet_path,
        "overlay_sheet": overlay_sheet,
        "views": rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nSaved ClusterSplat GT/pred bed masks")
    print(f"  output: {out_dir}")
    print(f"  comparison: {sheet_path}")
    print(f"  summary: {out_dir / 'summary.json'}")
    print("  selected views:", ", ".join(row["image_name"] for row in rows))


if __name__ == "__main__":
    main()
