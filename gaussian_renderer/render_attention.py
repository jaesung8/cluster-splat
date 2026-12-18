"""Render per-Gaussian language logits using the scene opacities."""

import math
import torch
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

_GAUSSIAN_RASTERIZATION_FIELDS = set(getattr(GaussianRasterizationSettings, "_fields", ()))


def _make_raster_settings(**kwargs):
    if "f_count" not in _GAUSSIAN_RASTERIZATION_FIELDS:
        kwargs.pop("f_count", None)
    return GaussianRasterizationSettings(**kwargs)


def _rasterize_language_features(
    rasterizer,
    means3D,
    means2D,
    shs,
    colors_precomp,
    opacities,
    scales,
    rotations,
    cov3D_precomp,
    feature_precomp,
):
    """Render language features, with a per-channel fallback for rasterizers that only expose 1 feature channel."""
    if feature_precomp is None or feature_precomp.shape[1] <= 1:
        return rasterizer(
            means3D=means3D,
            means2D=means2D,
            shs=shs,
            colors_precomp=colors_precomp,
            language_feature_precomp=feature_precomp,
            opacities=opacities,
            scales=scales,
            rotations=rotations,
            cov3D_precomp=cov3D_precomp,
        )

    rendered_image = None
    radii = None
    rendered_feature_channels = []

    for ch in range(feature_precomp.shape[1]):
        rendered_image_ch, language_feature_ch, radii_ch = rasterizer(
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
        if rendered_image is None:
            rendered_image = rendered_image_ch
            radii = radii_ch
        rendered_feature_channels.append(language_feature_ch[:1])

    language_feature_image = torch.cat(rendered_feature_channels, dim=0)
    return rendered_image, language_feature_image, radii


def render_attention_features(
    viewpoint_camera,
    pc,
    pipe,
    bg_color: torch.Tensor,
    cluster_features,
    scaling_modifier=1.0,
    override_color=None,
    render_rgb=True,
):
    """
    Render cluster-based language features for segmentation.

    Args:
        viewpoint_camera: Camera viewpoint
        pc: GaussianModel
        pipe: Pipeline parameters
        bg_color: Background color
        cluster_features: [num_gaussians, 1] - Language similarity scores per Gaussian
        scaling_modifier: Scale modifier for Gaussians
        override_color: Optional override colors for rendering
        render_rgb: Whether to render RGB image (default: True). If False, skips SH projection.

    Returns:
        Dict with rendered results including language_feature_image
    """

    if cluster_features is None:
        raise ValueError("cluster_features must be provided")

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
    raster_settings = _make_raster_settings(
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
        f_count=False,
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    opacity = pc.get_opacity

    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    colors_precomp = None
    shs = None
    if not render_rgb:
        colors_precomp = torch.zeros((means3D.shape[0], 3), dtype=torch.float, device=means3D.device)
    elif override_color is None:
        shs = pc.get_features
    else:
        colors_precomp = override_color

    # Pad features to match expected dimensions (9 channels)
    feat_dim = cluster_features.shape[1]
    pad_dim = 9 - feat_dim
    if pad_dim > 0:
        zeros = torch.zeros((cluster_features.shape[0], pad_dim), device=cluster_features.device, dtype=cluster_features.dtype)
        feature_padded = torch.cat((cluster_features, zeros), dim=1)  # [N, 9]
    else:
        feature_padded = cluster_features[:, :9]  # Truncate if more than 9

    rendered_image, language_feature_image, radii = _rasterize_language_features(
        rasterizer=rasterizer,
        means3D=means3D,
        means2D=screenspace_points,
        shs=shs,
        colors_precomp=colors_precomp,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp,
        feature_precomp=feature_padded,
    )

    # Return full language feature image (9 channels)
    # Callers should slice to relevant channels:
    # - For single-channel logit rendering: [:1]
    # - For multi-channel ins_feat rendering: [:feat_dim]

    return {
        "render": rendered_image,
        "language_feature_image": language_feature_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": radii > 0,
        "radii": radii,
    }
