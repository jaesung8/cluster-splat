"""
Instance feature learning utilities adapted from OpenGaussian.
Contains loss functions and helper utilities for instance segmentation.
"""

import torch
import torch.nn.functional as F


def cohesion_loss(feat_map, gt_mask, feat_mean_stack):
    """
    Intra-mask smoothing loss. Eq.(1) in OpenGaussian paper.
    Constrain the feature of each pixel within the mask to be close to the mean feature of that mask.
    
    Args:
        feat_map: [C, H, W] - Rendered instance feature map
        gt_mask: [N, H, W] - Boolean masks for N instances
        feat_mean_stack: [N, C] - Mean features for each mask
    
    Returns:
        loss: Scalar loss value
    """
    N, H, W = gt_mask.shape
    C = feat_map.shape[0]
    
    # expand feat_map [C, H, W] to [N, C, H, W]
    feat_map_expanded = feat_map.unsqueeze(0).expand(N, C, H, W)
    # expand mean feat [N, C] to [N, C, H, W]
    feat_mean_stack_expanded = feat_mean_stack.unsqueeze(-1).unsqueeze(-1).expand(N, C, H, W)
    
    # feature distance    
    masked_feat = feat_map_expanded * gt_mask.unsqueeze(1)           # [N, C, H, W]
    dist = (masked_feat - feat_mean_stack_expanded).norm(p=2, dim=1) # [N, H, W]
    
    # per mask feature distance (loss)
    masked_dist = dist * gt_mask    # [N, H, W]
    loss_per_mask = masked_dist.sum(dim=[1, 2]) / gt_mask.sum(dim=[1, 2]).clamp(min=1)

    return loss_per_mask.mean()


def separation_loss(feat_mean_stack):
    """Weight nearby mask pairs more heavily using their within-row distance ranks."""
    n = len(feat_mean_stack)
    if n < 2:
        return feat_mean_stack.sum() * 0
    distance_sq = (feat_mean_stack[:, None] - feat_mean_stack[None, :]).square().sum(2)
    inverse = 1.0 / (distance_sq + 1.0)
    inverse = inverse.masked_fill(torch.eye(n, device=inverse.device, dtype=torch.bool), 0)
    ranks = inverse.argsort().argsort()
    weights = ranks.float() / (n - 1) * 0.9 + 0.1
    return (inverse * weights).sum() / (n * (n - 1))


def process_in_chunks(masks_expanded, masked_feats, mean_per_channel, chunk_size=5):
    result = torch.zeros_like(masked_feats)
    for i in range(0, masks_expanded.size(0), chunk_size):
        end_i = min(i + chunk_size, masks_expanded.size(0))
        for j in range(0, masks_expanded.size(1), chunk_size):
            end_j = min(j + chunk_size, masks_expanded.size(1))
            chunk_mask = masks_expanded[i:end_i, j:end_j]
            chunk_feats = masked_feats[i:end_i, j:end_j]
            chunk_mean = mean_per_channel[i:end_i, j:end_j].unsqueeze(-1).unsqueeze(-1)

            result[i:end_i, j:end_j] = torch.where(chunk_mask.bool(), chunk_feats - chunk_mean, torch.zeros_like(chunk_feats))
    return result

def calculate_variance_in_chunks(masked_for_variance, mask_counts, chunk_size=5):
    variance_per_channel = torch.zeros(masked_for_variance.size(0), masked_for_variance.size(1), device=masked_for_variance.device)
    for i in range(0, masked_for_variance.size(0), chunk_size):
        end_i = min(i + chunk_size, masked_for_variance.size(0))
        for j in range(0, masked_for_variance.size(1), chunk_size):
            end_j = min(j + chunk_size, masked_for_variance.size(1))
            chunk_masked_for_variance = masked_for_variance[i:end_i, j:end_j]

            chunk_variance = (chunk_masked_for_variance ** 2).sum(dim=[2, 3]) / mask_counts[i:end_i, j:end_j]
            variance_per_channel[i:end_i, j:end_j] = chunk_variance
    return variance_per_channel


def ele_multip_in_chunks(feat_expanded, masks_expanded, chunk_size=5):
    result = torch.zeros_like(feat_expanded)
    for i in range(0, feat_expanded.size(0), chunk_size):
        end_i = min(i + chunk_size, feat_expanded.size(0))
        for j in range(0, feat_expanded.size(1), chunk_size):
            end_j = min(j + chunk_size, feat_expanded.size(1))
            chunk_feat = feat_expanded[i:end_i, j:end_j]
            chunk_mask = masks_expanded[i:end_i, j:end_j].float()

            result[i:end_i, j:end_j] = chunk_feat * chunk_mask
    return result


def mask_feature_mean(feat_map, mask_bool, image_mask=None, return_var=False):
    """
    Compute mean features within each mask.
    
    Args:
        feat_map: [C, H, W] - Feature map
        mask_bool: [N, H, W] - Boolean masks
        image_mask: [H, W] - Optional image mask to filter invalid regions
        return_var: Whether to return variance
    
    Returns:
        feat_mean: [N, C] - Mean feature for each mask
        (Optional) feat_var: [N] - Variance for each mask
        (Optional) pix_count: [N] - Pixel count for each mask
    """
    N, H, W = mask_bool.shape
    C = feat_map.shape[0]
    
    # expand feat and masks for batch processing (OpenGaussian approach)
    feat_expanded = feat_map.unsqueeze(0).expand(N, *feat_map.shape)  # [num_mask, C, H, W]
    masks_expanded = mask_bool.unsqueeze(1).expand(-1, feat_map.shape[0], -1, -1)  # [num_mask, C, H, W]
    
    if image_mask is not None:  # image level mask
        image_mask_expanded = image_mask.unsqueeze(0).expand(N, feat_map.shape[0], -1, -1)
    
    # average features within each mask
    if image_mask is not None:
        masked_feats = feat_expanded * masks_expanded.float() * image_mask_expanded.float()
        mask_counts = (masks_expanded * image_mask_expanded.float()).sum(dim=(2, 3))
    else:
        # masked_feats = feat_expanded * masks_expanded.float()  # [num_mask, C, H, W] may cause OOM
        masked_feats = ele_multip_in_chunks(feat_expanded, masks_expanded, chunk_size=5)   # in chuck to avoid OOM
        mask_counts = masks_expanded.sum(dim=(2, 3))  # [num_mask, C]

    # the number of pixels within each mask
    mask_counts = mask_counts.clamp(min=1)

    # the mean features of each mask
    sum_per_channel = masked_feats.sum(dim=[2, 3])
    mean_per_channel = sum_per_channel / mask_counts    # [num_mask, C]

    if not return_var:
        return mean_per_channel   # [num_mask, C]
    else:
        # calculate variance
        # masked_for_variance = torch.where(masks_expanded.bool(), masked_feats - mean_per_channel.unsqueeze(-1).unsqueeze(-1), torch.zeros_like(masked_feats))
        masked_for_variance = process_in_chunks(masks_expanded, masked_feats, mean_per_channel, chunk_size=5) # in chunk to avoid OOM

        # variance_per_channel = (masked_for_variance ** 2).sum(dim=[2, 3]) / mask_counts    # [num_mask, 6]
        variance_per_channel = calculate_variance_in_chunks(masked_for_variance, mask_counts, chunk_size=5)   # in chuck to avoid OOM

        # mean and variance
        mean = mean_per_channel.mean(dim=1)          # [num_mask]，not used
        variance = variance_per_channel.mean(dim=1)  # [num_mask]

        return mean_per_channel, variance, mask_counts[:, 0]   # [num_mask, C], [num_mask], [num_mask]


def get_SAM_mask_and_feat(sam_mask, level=3, filter_th=50):
    """
    Get SAM mask boolean tensors and filter out small masks.
    
    Args:
        sam_mask: [num_levels, H, W] - SAM segmentation masks
        level: Which SAM level to use (0-3)
        filter_th: Minimum pixel count threshold
    
    Returns:
        mask_id: [H, W] - Mask ID for each pixel (-1 for background)
        mask_bool: [num_masks, H, W] - Boolean mask for each instance
        invalid_pix: [H, W] - Invalid pixels (belonging to filtered masks)
    """
    # Get the mask at specified level
    mask_id = sam_mask[level].long()  # [H, W]
    H, W = mask_id.shape
    
    # Get unique mask IDs (excluding -1 for background)
    unique_ids = torch.unique(mask_id)
    unique_ids = unique_ids[unique_ids != -1]
    
    # Create boolean masks
    mask_bool_list = []
    valid_ids = []
    
    for uid in unique_ids:
        mask = (mask_id == uid)
        pix_count = mask.sum()
        
        # Filter out small masks
        if pix_count >= filter_th:
            mask_bool_list.append(mask)
            valid_ids.append(uid)
    
    if len(mask_bool_list) == 0:
        # No valid masks, return dummy
        mask_bool = torch.zeros((1, H, W), dtype=torch.bool, device=mask_id.device)
        invalid_pix = torch.ones((H, W), dtype=torch.bool, device=mask_id.device)
        return mask_id, mask_bool, invalid_pix
    
    mask_bool = torch.stack(mask_bool_list, dim=0)  # [num_masks, H, W]
    
    # Mark invalid pixels (not in any valid mask)
    all_valid_mask = mask_bool.sum(dim=0) > 0
    invalid_pix = ~all_valid_mask
    
    return mask_id, mask_bool, invalid_pix



