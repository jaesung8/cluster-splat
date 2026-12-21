#!/usr/bin/env python3
"""Render per-cluster 2D RGB views from a Gaussian checkpoint and labels.

The script is designed for qualitative cluster inspection: given per-Gaussian
cluster labels, it renders each non-empty cluster as an isolated Gaussian subset
from the scene cameras.  It avoids constructing ``GaussianModel`` so no frozen
text encoder is loaded just for visualization.
"""

from __future__ import annotations

import csv
import inspect
import json
import math
import os
import sys
from argparse import ArgumentParser
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import setup_paths  # noqa: F401

from arguments import ModelParams, PipelineParams
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.dataset_readers import sceneLoadTypeCallbacks
from utils.camera_utils import cameraList_from_camInfos
from utils.general_utils import safe_state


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
        print("Found transforms_train.json file, assuming Blender/ScanNet data set!")
        scene_info = sceneLoadTypeCallbacks["Blender"](args.source_path, args.white_background, args.eval)
    elif os.path.exists(os.path.join(args.source_path, "sparse")):
        print("Found sparse directory, assuming Colmap data set!")
        scene_info = sceneLoadTypeCallbacks["Colmap"](args.source_path, args.images, args.eval, mask_type=args.mask_type)
    else:
        raise FileNotFoundError(f"Could not recognize scene type under {args.source_path}")

    train_cameras = cameraList_from_camInfos(scene_info.train_cameras, 1.0, dataset)
    test_cameras = cameraList_from_camInfos(scene_info.test_cameras, 1.0, dataset)
    return train_cameras, test_cameras


def _select_cameras(train_cameras: Sequence, test_cameras: Sequence, views: str, max_views: int) -> list:
    if views == "train":
        cams = list(train_cameras)
    elif views == "test":
        cams = list(test_cameras)
    elif views == "both":
        cams = list(test_cameras) + list(train_cameras)
    else:
        raise ValueError(f"Unknown views={views!r}")
    if not cams and views == "test":
        print("⚠️ No test cameras found; falling back to train cameras.")
        cams = list(train_cameras)
    if max_views > 0:
        cams = cams[:max_views]
    return cams


def _cluster_ids_by_size(labels: np.ndarray, min_cluster_size: int, max_clusters: int) -> tuple[list[int], np.ndarray]:
    valid = labels >= 0
    if not np.any(valid):
        return [], np.zeros((0,), dtype=np.int64)
    counts = np.bincount(labels[valid])
    ids = [int(i) for i, c in enumerate(counts) if int(c) >= int(min_cluster_size)]
    ids = sorted(ids, key=lambda i: int(counts[i]), reverse=True)
    if max_clusters > 0:
        ids = ids[:max_clusters]
    return ids, counts


@torch.no_grad()
def _render_subset(view, tensors: dict, idx: torch.Tensor, pipe, background: torch.Tensor, scaling_modifier: float):
    xyz = tensors["xyz"].index_select(0, idx)
    features = torch.cat(
        [
            tensors["features_dc"].index_select(0, idx),
            tensors["features_rest"].index_select(0, idx),
        ],
        dim=1,
    )
    opacity = torch.sigmoid(tensors["opacity"].index_select(0, idx))
    scaling = torch.exp(tensors["scaling"].index_select(0, idx))
    rotation = F.normalize(tensors["rotation"].index_select(0, idx), dim=-1)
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
    # Different local rasterizer builds expose slightly different settings.
    # The ScanRefer training path uses a build with ``f_count``; the currently
    # active Ref-LERF environment does not.  Keep this renderer compatible with
    # both without requiring a rebuild.
    if "f_count" in inspect.signature(GaussianRasterizationSettings).parameters:
        settings_kwargs["f_count"] = False
    raster_settings = GaussianRasterizationSettings(**settings_kwargs)
    rasterizer = GaussianRasterizer(raster_settings=raster_settings)
    render_out = rasterizer(
        means3D=xyz,
        means2D=screenspace_points,
        shs=features,
        colors_precomp=None,
        opacities=opacity,
        scales=scaling,
        rotations=rotation,
        cov3D_precomp=None,
    )
    rendered = render_out[0] if isinstance(render_out, tuple) else render_out
    return rendered


def _write_manifest(path: Path, rows: Iterable[dict]) -> None:
    rows = list(rows)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    torch.set_default_dtype(torch.float32)
    parser = ArgumentParser(description=__doc__)
    lp = ModelParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--checkpoint", required=True, help="Stage-1 or Stage-2 Gaussian checkpoint")
    parser.add_argument("--labels", required=True, help="Per-Gaussian label .npy")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--views", choices=["train", "test", "both"], default="test")
    parser.add_argument("--max_views", type=int, default=8, help="0 means all selected views")
    parser.add_argument("--max_clusters", type=int, default=0, help="0 means all clusters passing min size")
    parser.add_argument("--min_cluster_size", type=int, default=1)
    parser.add_argument("--scaling_modifier", type=float, default=1.0)
    parser.add_argument("--mask_type", default="gt_mask")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--save_summary_json", action="store_true", default=True)
    args = parser.parse_args()

    safe_state(args.quiet)
    dataset = lp.extract(args)
    pipe = pp.extract(args)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = np.load(args.labels).astype(np.int64).reshape(-1)
    cluster_ids, counts = _cluster_ids_by_size(labels, args.min_cluster_size, args.max_clusters)
    if not cluster_ids:
        raise ValueError(f"No clusters to render from labels={args.labels}")

    print("\n" + "=" * 80)
    print("Per-cluster 2D render")
    print("=" * 80)
    print(f"  checkpoint: {args.checkpoint}")
    print(f"  labels: {args.labels}")
    print(f"  output_dir: {args.output_dir}")
    print(f"  clusters: {len(cluster_ids)}")
    print(f"  views: {args.views}, max_views={args.max_views}")

    tensors = _load_gaussian_tensors(args.checkpoint, device="cuda")
    if labels.shape[0] != int(tensors["xyz"].shape[0]):
        raise ValueError(f"labels N={labels.shape[0]} != checkpoint N={tensors['xyz'].shape[0]}")
    train_cameras, test_cameras = _load_cameras(args, dataset)
    cameras = _select_cameras(train_cameras, test_cameras, args.views, args.max_views)
    if not cameras:
        raise ValueError("No cameras available for rendering")

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    label_t = torch.as_tensor(labels, dtype=torch.long, device="cuda")

    rows: List[dict] = []
    for rank, cluster_id in enumerate(tqdm(cluster_ids, desc="clusters"), 1):
        idx = torch.nonzero(label_t == int(cluster_id), as_tuple=False).squeeze(1)
        cluster_dir = out_dir / f"rank_{rank:03d}_cluster_{cluster_id:04d}_n{int(idx.numel())}"
        cluster_dir.mkdir(parents=True, exist_ok=True)
        for view_idx, view in enumerate(cameras):
            img = _render_subset(view, tensors, idx, pipe, background, args.scaling_modifier)
            image_name = getattr(view, "image_name", f"view_{view_idx:05d}")
            torchvision.utils.save_image(img.detach().cpu(), cluster_dir / f"{view_idx:03d}_{image_name}.png")
        rows.append(
            {
                "rank": rank,
                "cluster_id": int(cluster_id),
                "num_gaussians": int(idx.numel()),
                "num_views": len(cameras),
                "output_dir": str(cluster_dir),
            }
        )

    _write_manifest(out_dir / "render_manifest.csv", rows)
    if args.save_summary_json:
        summary = {
            "checkpoint": args.checkpoint,
            "labels": args.labels,
            "num_gaussians": int(labels.shape[0]),
            "num_clusters_in_labels": int(np.unique(labels[labels >= 0]).shape[0]),
            "num_clusters_rendered": int(len(cluster_ids)),
            "views": args.views,
            "num_views_rendered_per_cluster": int(len(cameras)),
            "max_views": int(args.max_views),
            "max_clusters": int(args.max_clusters),
            "min_cluster_size": int(args.min_cluster_size),
            "top_clusters": [
                {"rank": int(r["rank"]), "cluster_id": int(r["cluster_id"]), "num_gaussians": int(r["num_gaussians"])}
                for r in rows[:50]
            ],
        }
        (out_dir / "render_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nSaved renders: {out_dir}")
    print(f"Manifest: {out_dir / 'render_manifest.csv'}")


if __name__ == "__main__":
    main()
