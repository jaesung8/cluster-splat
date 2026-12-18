"""Train Gaussian instance features from SAM masks using the Stage 1 loss."""

import os
import sys
import setup_paths  # noqa: F401  # Adds local submodule paths for compiled extensions
import torch
from random import randint
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
from tqdm import tqdm
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, OptimizationParams
import numpy as np
import torchvision
from os import makedirs
import math
import json
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
# Import instance learning utilities
from utils.instance_utils import (
    cohesion_loss,
    separation_loss,
    mask_feature_mean,
    get_SAM_mask_and_feat
)
from utils.sh_utils import eval_sh

# Randomly initialize 300 colors for visualizing the SAM mask. [OpenGaussian]
colors_defined = np.random.default_rng().integers(100, 256, size=(300, 3))
colors_defined[0] = np.array([0, 0, 0])  # Ignore the mask ID of -1 and set it to black.
colors_defined = torch.from_numpy(colors_defined)

def _json_scalar(value):
    if torch.is_tensor(value):
        if value.numel() == 1:
            return float(value.detach().cpu().item())
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def append_training_trace(trace_path, payload):
    with open(trace_path, "a", encoding="utf-8") as f:
        json.dump({k: _json_scalar(v) for k, v in payload.items()}, f, ensure_ascii=False)
        f.write("\n")


def _rasterize_feature_channels(
    rasterizer,
    means3D,
    means2D,
    shs,
    colors_precomp,
    language_feature_precomp,
    opacities,
    scales,
    rotations,
    cov3D_precomp,
):
    """Render multi-channel features channel-by-channel when the rasterizer exposes only 1 feature channel."""
    if language_feature_precomp is None or language_feature_precomp.shape[1] <= 1:
        return rasterizer(
            means3D=means3D,
            means2D=means2D,
            shs=shs,
            colors_precomp=colors_precomp,
            language_feature_precomp=language_feature_precomp,
            opacities=opacities,
            scales=scales,
            rotations=rotations,
            cov3D_precomp=cov3D_precomp
        )

    rendered_image = None
    radii = None
    rendered_channels = []

    for ch in range(language_feature_precomp.shape[1]):
        rendered_image_ch, language_feature_ch, radii_ch = rasterizer(
            means3D=means3D,
            means2D=means2D,
            shs=shs,
            colors_precomp=colors_precomp,
            language_feature_precomp=language_feature_precomp[:, ch : ch + 1],
            opacities=opacities,
            scales=scales,
            rotations=rotations,
            cov3D_precomp=cov3D_precomp
        )
        if rendered_image is None:
            rendered_image = rendered_image_ch
            radii = radii_ch
        rendered_channels.append(language_feature_ch[:1])

    rendered_feature = torch.cat(rendered_channels, dim=0)
    return rendered_image, rendered_feature, radii


def render_features(
    viewpoint_camera,
    pc : GaussianModel,
    pipe,
    bg_color : torch.Tensor,
    scaling_modifier=1.0,
    override_color=None,
):
    """Render instance features with a silhouette in the last channel."""
    # Create zero tensor for gradients
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype,
                                         requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    # Rasterization settings
    raster_settings_kwargs = dict(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
        include_feature=True,
    )
    if "f_count" in getattr(GaussianRasterizationSettings, "_fields", ()):
        raster_settings_kwargs["f_count"] = False
    raster_settings = GaussianRasterizationSettings(**raster_settings_kwargs)

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity

    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            shs = pc.get_features
    else:
        colors_precomp = override_color

    ins_feat = (pc.get_ins_feat + 1) / 2
    ones = torch.ones_like(ins_feat[:, 0:1], device=ins_feat.device)
    feature = torch.cat((ins_feat, ones), dim=1)

    _, rendered_ins_feat, radii = _rasterize_feature_channels(
        rasterizer=rasterizer,
        means3D=means3D,
        means2D=means2D,
        shs=shs,
        colors_precomp=colors_precomp,
        language_feature_precomp=feature,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp,
    )
    silhouette = rendered_ins_feat[-1:]
    rendered_ins_feat = rendered_ins_feat[:-1]
    return {
        "ins_feat": rendered_ins_feat,
        "silhouette": silhouette,
        "viewspace_points": screenspace_points,
        "visibility_filter": radii > 0,
        "radii": radii,
    }


def save_instance_features(rendered_ins_feat, save_path, iteration, feature_dim):
    """
    Save instance features as RGB images.
    For features > 3 dims, split into multiple RGB images (3 channels each).

    Args:
        rendered_ins_feat: [C, H, W] - Rendered instance feature map
        save_path: Base path to save images
        iteration: Current iteration number
        feature_dim: Total feature dimension
    """
    if rendered_ins_feat is None:
        return

    makedirs(save_path, exist_ok=True)

    # Normalize features to [0, 1] for visualization
    feat = rendered_ins_feat.detach().cpu()
    feat_min = feat.min()
    feat_max = feat.max()
    if feat_max > feat_min:
        feat = (feat - feat_min) / (feat_max - feat_min)

    # Split into groups of 3 channels (RGB images)
    num_images = (feature_dim + 2) // 3  # Ceiling division

    for img_idx in range(num_images):
        start_ch = img_idx * 3
        end_ch = min(start_ch + 3, feature_dim)

        # Extract channels
        if end_ch - start_ch == 3:
            # Full RGB
            feat_rgb = feat[start_ch:end_ch, :, :]
        else:
            # Pad with zeros if less than 3 channels
            feat_rgb = torch.zeros(3, feat.shape[1], feat.shape[2])
            feat_rgb[:end_ch - start_ch, :, :] = feat[start_ch:end_ch, :, :]

        # Save image
        filename = f'{iteration:05d}_ch{start_ch}-{end_ch-1}.png'
        torchvision.utils.save_image(feat_rgb, os.path.join(save_path, filename))


def save_training_visualization(output_path, features, iteration, feature_dim, mask_id, sam_level):
    base_path = os.path.join(output_path, "training_vis", "stage1")
    save_instance_features(features, os.path.join(base_path, "ins_feat"), iteration, feature_dim)

    mask_ids = mask_id.detach().cpu() % len(colors_defined)
    mask_colors = colors_defined[mask_ids].to(torch.float64).permute(2, 0, 1)
    gt_sam_path = os.path.join(base_path, f"gt_sam_mask_{sam_level}")
    makedirs(gt_sam_path, exist_ok=True)
    torchvision.utils.save_image(mask_colors / 255.0, os.path.join(gt_sam_path, f"{iteration:05d}.png"))

def instance_feature_losses(features, masks, silhouette):
    prototypes = mask_feature_mean(features, masks, image_mask=silhouette)
    return cohesion_loss(features, masks, prototypes), separation_loss(prototypes)


def training(dataset, opt, pipe, checkpoint, exp_name, output_path, mask_type="pseudo_gt_mask"):

    print("\n" + "="*80)
    print("Instance Feature Learning Training Pipeline")
    print("="*80)

    # Create output directory with exp_name subdirectory
    output_path = os.path.join(output_path, exp_name)
    makedirs(output_path, exist_ok=True)
    print(f"\nOutput directory: {output_path}")
    trace_path = os.path.join(output_path, "training_trace.jsonl")
    append_training_trace(trace_path, {
        "event": "start",
        "exp_name": exp_name,
        "stage1_iterations": getattr(opt, "stage1_iterations", None),
        "ins_feat_dim": getattr(opt, "ins_feat_dim", None),
        "sam_level": getattr(opt, "sam_level", None),
        "checkpoint": checkpoint,
        "cohesion_exponent": 1,
        "separation_epsilon": 1,
        "prototype_silhouette_threshold": 0.7,
        "intra_loss_weight": getattr(opt, "intra_loss_weight", 1.0),
        "inter_loss_weight": getattr(opt, "inter_loss_weight", 1.0),
    })

    # Initialize scene and gaussians
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, mask_type=mask_type)

    # Load pre-trained checkpoint
    if not checkpoint:
        raise ValueError("Pre-trained checkpoint is required! Please provide --start_checkpoint")

    print(f"\nLoading pre-trained checkpoint: {checkpoint}")
    model_params, _ = torch.load(checkpoint, weights_only=False)

    gaussians.restore(model_params, opt)
    gaussians._ins_feat.requires_grad_(True)

    print(f"Number of Gaussians: {gaussians._xyz.shape[0]}")
    print(f"Instance feature dimension: {opt.ins_feat_dim}")

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    stage1_end = opt.stage1_iterations
    viewpoint_stack = None
    vis_freq = getattr(opt, 'vis_freq', 1000)
    sam_level = getattr(opt, 'sam_level', 3)
    intra_weight = getattr(opt, 'intra_loss_weight', 1.0)
    inter_weight = getattr(opt, 'inter_loss_weight', 1.0)

    progress_bar = tqdm(total=stage1_end, desc="Training instance features")
    for iteration in range(1, stage1_end + 1):
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()

        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))
        # Render instance feature map
        render_pkg = render_features(viewpoint_cam, gaussians, pipe, background)
        rendered_ins_feat = render_pkg["ins_feat"]  # [C, H, W]
        rendered_silhouette = render_pkg["silhouette"]  # [1, H, W]
        rendered_silhouette = (rendered_silhouette > 0.7) * 1.0

        # Get SAM masks
        if not hasattr(viewpoint_cam, 'original_sam_mask') or viewpoint_cam.original_sam_mask is None:
            print(f"\n❌ ERROR: No GT SAM mask found for view {viewpoint_cam.image_name}!")
            print("Instance learning requires SAM masks. Please ensure masks are available.")
            sys.exit(1)

        gt_sam_mask = viewpoint_cam.original_sam_mask.to("cuda")
        mask_id, mask_bool, _ = get_SAM_mask_and_feat(
            gt_sam_mask, level=sam_level, filter_th=50
        )

        # Check if any valid masks exist
        if mask_bool.shape[0] == 0:
            print(f"\n⚠️  WARNING: No valid masks found for view {viewpoint_cam.image_name}, skipping...")
            continue

        loss_intra, loss_inter = instance_feature_losses(
            rendered_ins_feat, mask_bool, rendered_silhouette.squeeze(0)
        )
        loss = inter_weight * loss_inter + intra_weight * loss_intra

        if iteration % 1000 == 0 or iteration == stage1_end:
            print(f"[ITER {iteration}] Cohesion: {loss_intra.item():.6f}, "
                  f"separation: {loss_inter.item():.6f}, total: {loss.item():.6f}",
                  flush=True)

        # Backward and optimize
        gaussians.optimizer.zero_grad()
        loss.backward()
        gaussians.optimizer.step()

        # Save visualizations periodically
        if iteration % vis_freq == 0:
            save_training_visualization(
                output_path, rendered_ins_feat, iteration, opt.ins_feat_dim, mask_id, sam_level
            )

        if iteration % 10 == 0 or iteration == stage1_end:
            progress_bar.set_postfix({
                "Stage": "1-Instance",
                "Loss": f"{loss.item():.7f}",
                "Intra": f"{loss_intra.item():.4f}",
                "Inter": f"{loss_inter.item():.4f}"
            })
            progress_bar.update(10 if iteration % 10 == 0 else iteration % 10)
            append_training_trace(trace_path, {
                "event": "train_loss",
                "iteration": iteration,
                "total_loss": loss,
                "loss_intra": loss_intra,
                "loss_inter": loss_inter,
            })

    progress_bar.close()

    # Save the Stage 1 checkpoint for scene clustering.
    print(f"\n💾 Saving clustering checkpoint...")
    clustering_checkpoint_path = os.path.join(output_path, f"checkpoint_final.pth")
    torch.save((gaussians.capture(), 0), clustering_checkpoint_path)
    append_training_trace(trace_path, {
        "event": "checkpoint",
        "iteration": stage1_end,
        "checkpoint": clustering_checkpoint_path,
    })
    print(f"\n[Stage 1] Completed! Instance features trained for {stage1_end} iterations")



if __name__ == "__main__":
    # Set up command line argument parser
    torch.set_default_dtype(torch.float32)
    parser = ArgumentParser(description="Instance Feature Learning Training")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument('--quiet', action='store_true', default=False)
    parser.add_argument("--start_checkpoint", type=str, required=True,
                       help="Path to pre-trained RGB Gaussian checkpoint")
    parser.add_argument("--exp_name", type=str, default="all_multi_pos")
    parser.add_argument("--output_path", type=str, required=True,
                       help="Directory path for saving training results and checkpoints")
    parser.add_argument("--mask_type", type=str, default="pseudo_gt_mask",
                       help="Mask type to use: 'gt_mask' or 'pseudo_gt_mask'")
    args = parser.parse_args()

    print("\nArguments:")
    print(f"  Source path: {args.source_path}")
    print(f"  Model path: {args.model_path}")
    print(f"  Checkpoint: {args.start_checkpoint}")
    print(f"  Output path: {args.output_path}")
    print(f"  Instance feature dim: {args.ins_feat_dim}")
    print(f"  Stage 1 iterations: {args.stage1_iterations}")

    print("\nOptimizing " + args.model_path)

    safe_state(args.quiet)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    opt_args = op.extract(args)
    training(lp.extract(args), opt_args, pp.extract(args), args.start_checkpoint, args.exp_name, args.output_path, mask_type=args.mask_type)

    print("\nTraining complete.")
