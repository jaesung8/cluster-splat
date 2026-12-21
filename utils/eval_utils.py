"""Evaluation on held-out views and the corresponding Gaussian labels."""
import json
from pathlib import Path

import numpy as np
import torch


CLASSES = {
    1: 'wall', 2: 'floor', 3: 'cabinet', 4: 'bed', 5: 'chair', 6: 'sofa',
    7: 'table', 8: 'door', 9: 'window', 10: 'bookshelf', 11: 'picture',
    12: 'counter', 14: 'desk', 16: 'curtain', 24: 'refrigerator',
    28: 'showercurtain', 33: 'toilet', 34: 'sink', 36: 'bathtub',
}


def read_targets(path, dataset, scene, annotations, gaussians):
    from plyfile import PlyData

    vertex = PlyData.read(str(path))['vertex'].data
    if len(vertex) != len(gaussians.get_xyz):
        raise ValueError('Label PLY and Gaussian count differ')
    opacity = gaussians.get_opacity.detach().flatten()
    if dataset == 'scanrefer':
        ids = torch.as_tensor(vertex['object_id'].astype(np.int64), device=opacity.device)
        queries = [(int(a['object_id']), a['description'])
                   for a in json.loads(Path(annotations).read_text()) if a['scene_id'] == scene]
        valid = opacity > 0.1
        return ids[valid], valid, queries

    target = np.zeros(len(vertex), dtype=np.int64)
    for i, label in enumerate(CLASSES, 1):
        target[vertex['label'] == label] = i
    labels = torch.as_tensor(target, device=opacity.device)
    labels[opacity < 0.1] = 0
    return labels


def class_metrics(target, prediction):
    valid = target != 0
    n = len(CLASSES) + 1
    index = target[valid] * n + prediction[valid]
    counts = torch.bincount(index, minlength=n*n).reshape(n, n).float()
    intersection = counts.diag()
    actual = counts.sum(1)
    present = actual > 0
    if not present.any():
        raise ValueError('No valid ScanNet classes')
    union = actual + counts.sum(0) - intersection
    return {
        '3d_miou': (intersection[present] / union[present]).mean().item(),
        '3d_macc': (intersection[present] / actual[present]).mean().item(),
        'classes': int(present.sum()),
        'labeled_gaussians': int(valid.sum()),
    }


def referring_metrics(object_ids, labels, queries, score):
    # The target and predicted masks use the same opacity-filtered Gaussians.
    ids = set(object_ids.unique().tolist())
    ious = []
    for target, text in queries:
        if target < 0 or target not in ids:
            continue
        pred = labels == score([text])[0].argmax()
        gt = object_ids == target
        ious.append((gt & pred).sum().item() / (gt | pred).sum().item())
    if not ious:
        raise ValueError('No valid ScanRefer queries')
    values = np.array(ious, dtype=np.float32)
    return {'3d_miou': float(values.mean()), '3d_macc025': float((values >= .25).mean()),
            'queries': len(ious)}


def render_masks(camera, indices, model, head, pipe, background):
    from gaussian_renderer.render_attention import render_attention_features

    texts = [camera.sentence[i] for i in indices]
    out = head(model.get_xyz, model.get_text(texts), model, model._ins_feat)
    rendered = render_attention_features(
        camera, model, pipe, background,
        cluster_features=out['gauss_logits'].squeeze(-1).T, render_rgb=False,
    )
    logits = rendered['language_feature_image'][:len(indices)]
    masks = torch.stack([camera.gt_mask[camera.category[i]] for i in indices])
    if masks.ndim == 4:
        masks = masks.squeeze(1)
    return logits, masks.to(logits)


def view_metrics(cameras, model, head, pipe, background):
    values = []
    for camera in cameras:
        # CLIP padding depends on the full list of sentences in each view.
        texts = camera.sentence
        if not texts:
            continue
        out = head(model.get_xyz, model.get_text(texts), model, model._ins_feat)
        logits = out['gauss_logits'].squeeze(-1)
        from gaussian_renderer.render_attention import render_attention_features
        for start in range(0, len(texts), 9):
            batch = logits[start:start+9]
            result = render_attention_features(camera, model, pipe, background,
                                               cluster_features=batch.T, render_rgb=False)
            for j, image in enumerate(result['language_feature_image'][:len(batch)]):
                mask = camera.gt_mask[camera.category[start+j]].to(image).squeeze()
                if not mask.any():
                    continue
                pred = (image.sigmoid() > .5).float()
                intersection = (pred * mask).sum()
                values.append((intersection / (pred.sum() + mask.sum() - intersection)).item())
    if not values:
        raise ValueError('No valid held-out view-query pairs')
    return {'2d_miou': sum(values)/len(values), '2d_macc025': sum(v >= .25 for v in values)/len(values),
            '2d_macc050': sum(v >= .5 for v in values)/len(values),
            'views': len(cameras), 'view_query_pairs': len(values)}


@torch.no_grad()
def evaluate(scene, model, head, pipe, background, dataset, targets):
    head.eval()
    model.eval()
    try:
        result = view_metrics(scene.getTestCameras(), model, head, pipe, background)

        def score(texts):
            return head(model.get_xyz, model.get_text(texts), model, model._ins_feat,
                        return_gaussian_logits=False)['cluster_sim']

        if dataset == 'scanrefer':
            ids, valid, queries = targets
            result.update(referring_metrics(ids, head.cluster_labels[valid], queries, score))
        elif dataset == 'scannet':
            classes = score(list(CLASSES.values())).sigmoid().argmax(dim=0) + 1
            result.update(class_metrics(targets, classes[head.cluster_labels]))
        return result
    finally:
        head.train()
        model.train()
