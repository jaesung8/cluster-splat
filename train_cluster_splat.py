"""Train or evaluate the fixed-assignment ClusterSplat model for one scene."""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from arguments import ModelParams, OptimizationParams, PipelineParams
from cluster_splat_model import ClusterSplatConfig, ClusterSplatHead
from utils.eval_utils import evaluate, read_targets, render_masks

STEPS = 10_000
EVAL_PERIOD = 1_000


def mask_loss(logits, target):
    """Equal parts focal loss and soft Dice over the rendered batch."""
    p = logits.sigmoid()
    pt = p * target + (1 - p) * (1 - target)
    alpha = 0.25 * target + 0.75 * (1 - target)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    focal = (alpha * (1 - pt).square() * bce).mean()
    dice = 1 - (2 * (p * target).sum() + 1) / (p.sum() + target.sum() + 1)
    return (focal + dice) / 2


def batches(cameras):
    """Visit every annotated view and every sentence once per shuffled pass."""
    views = [i for i, camera in enumerate(cameras) if camera.sentence]
    if not views:
        raise ValueError("No annotated training cameras")
    while True:
        random.shuffle(views)
        for view in views:
            ids = list(range(len(cameras[view].sentence)))
            random.shuffle(ids)
            for start in range(0, len(ids), 9):
                yield view, ids[start:start+9]


def initialize(model, opt, stage1, label_path):
    params, _ = torch.load(stage1, map_location="cuda", weights_only=False)
    model.restore(params, opt)
    if len(model._ins_feat) != len(model.get_xyz):
        raise ValueError("Stage 1 features do not match Gaussian count")
    model._ins_feat.requires_grad_(False)
    labels = np.load(label_path, allow_pickle=False).reshape(-1)
    if labels.dtype.kind not in 'iu' or labels.min() < 0:
        raise ValueError("Expected a GMDL partition with integer labels")
    values, labels = np.unique(labels, return_inverse=True)
    cfg = ClusterSplatConfig(num_clusters=len(values))
    head = ClusterSplatHead(cfg).cuda()
    head.set_cluster_labels(torch.as_tensor(labels, dtype=torch.long), model.get_xyz)
    features = torch.randn(cfg.num_clusters, cfg.embed_dim, device="cuda")
    model.cluster_features = nn.Parameter(F.normalize(features, dim=1))
    return head


def make_optimizer(model, head, lr):
    # July applies self-attention, but does not update its projection weights.
    model.cluster_self_attention.requires_grad_(False)
    params = [model.cluster_features, *model.mlp1.parameters(),
              *model.cross_attention.parameters(), *head.scorer_mlp.parameters()]
    return torch.optim.Adam(params, lr=lr)


def save_checkpoint(path, model, head, iteration, dataset):
    if iteration != STEPS:
        raise ValueError("Only the fixed final step may be saved")
    checkpoint = {
        "iteration": iteration, "dataset": dataset, "config": head.cfg,
        "gaussian_params": model.capture(), "cluster_labels": head.cluster_labels,
        "cluster_features": model.cluster_features, "ins_feat": model._ins_feat,
        "head_state_dict": head.state_dict(), "mlp1_state_dict": model.mlp1.state_dict(),
        "cluster_self_attention_state_dict": model.cluster_self_attention.state_dict(),
        "cross_attention_state_dict": model.cross_attention.state_dict(),
        "position_embedding_state_dict": model.position_embedding.state_dict(),
    }
    temp = path.with_suffix(".partial")
    torch.save(checkpoint, temp)
    temp.replace(path)


def load_checkpoint(model, opt, path):
    checkpoint = torch.load(path, map_location="cuda", weights_only=False)
    head = ClusterSplatHead(checkpoint['config']).cuda()
    model.restore(checkpoint['gaussian_params'], opt)
    for field in ('cluster_features', 'mlp1_state_dict', 'cluster_self_attention_state_dict',
                  'cross_attention_state_dict', 'position_embedding_state_dict'):
        if field not in checkpoint:
            raise ValueError(f"Missing checkpoint field {field}")
    model.load_soft_cluster_checkpoint(checkpoint, verbose=False)
    head.load_from_checkpoint(checkpoint, model._ins_feat, model.get_xyz)
    return head, int(checkpoint['iteration'])


def record(path, **data):
    line = json.dumps(data, allow_nan=False)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


def experiment(args):
    import setup_paths  # noqa: F401
    from scene import GaussianModel, Scene

    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    parser = argparse.ArgumentParser()
    mp, op, pp = ModelParams(parser), OptimizationParams(parser), PipelineParams(parser)
    settings = parser.parse_args(["-s", str(args.source), "-m", str(output/"scene"), "--eval"])
    dataset, opt, pipe = mp.extract(settings), op.extract(settings), pp.extract(settings)
    model = GaussianModel(dataset.sh_degree, cluster_feat_dim=64)
    scene = Scene(dataset, model, mask_type="gt_mask")
    background = torch.zeros(3, device="cuda")
    trace = output/"trace.jsonl"
    name = args.source.name
    if args.checkpoint:
        head, step = load_checkpoint(model, opt, args.checkpoint)
    else:
        head = initialize(model, opt, args.stage1, args.labels)
    targets = None
    if args.dataset != 'lerf':
        targets = read_targets(args.pseudo, args.dataset, name, args.annotations, model)

    def measure():
        return evaluate(scene, model, head, pipe, background, args.dataset, targets)

    if args.checkpoint:
        record(trace, event="eval", iteration=step, **measure())
        return

    cameras = scene.getTrainCameras()
    iterator = batches(cameras)
    optimizer = make_optimizer(model, head, opt.mlp_lr)
    seen_pairs, seen_views, seen_text = set(), set(), set()
    available = sum(len(c.sentence) for c in cameras)
    record(trace, event="start", scene=name, dataset=args.dataset, pid=os.getpid(),
           gpu=os.getenv("CUDA_VISIBLE_DEVICES"), steps=STEPS, clusters=head.cfg.num_clusters,
           views=len(cameras), annotated_views=sum(bool(c.sentence) for c in cameras),
           available_view_queries=available, unique_texts=len({q for c in cameras for q in c.sentence}),
           lr=opt.mlp_lr, stage1=str(args.stage1), labels=str(args.labels))
    started = time.monotonic()
    exposures = 0
    for step in range(1, STEPS+1):
        view, ids = next(iterator)
        camera = cameras[view]
        optimizer.zero_grad(set_to_none=True)
        logits, target = render_masks(camera, ids, model, head, pipe, background)
        loss = mask_loss(logits, target)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}")
        loss.backward()
        optimizer.step()
        exposures += len(ids)
        seen_views.add(view)
        seen_pairs.update((view, i) for i in ids)
        seen_text.update(camera.sentence[i] for i in ids)
        if step in (1, 10) or step % 100 == 0:
            record(trace, event="train", iteration=step, loss=loss.item(),
                   elapsed_s=round(time.monotonic()-started, 2), views_seen=len(seen_views),
                   unique_view_queries=len(seen_pairs), exposures=exposures, texts_seen=len(seen_text))
        if step == STEPS:
            save_checkpoint(output/f"{args.dataset}_{name}_i{STEPS}.pth", model, head, step, args.dataset)
        if step % EVAL_PERIOD == 0:
            record(trace, event="eval", iteration=step, **measure())
    record(trace, event="complete", iteration=step, elapsed_s=round(time.monotonic()-started, 2))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("scanrefer", "scannet", "lerf"), required=True)
    parser.add_argument("--source", required=True, type=Path, help="Path to one scene")
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    parser.add_argument("--pseudo", type=Path, help="Per-Gaussian label PLY")
    parser.add_argument("--annotations", type=Path, help="ScanRefer description JSON")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--stage1", type=Path, help="Stage 1 checkpoint for training")
    group.add_argument("--checkpoint", type=Path, help="Stage 2 checkpoint for evaluation only")
    parser.add_argument("--labels", type=Path, help="GMDL cluster_labels.npy for training")
    args = parser.parse_args()
    if args.stage1 and not args.labels:
        parser.error("--stage1 requires --labels")
    if args.dataset != 'lerf' and not args.pseudo:
        parser.error("--pseudo is required for 3D evaluation")
    if args.dataset == "scanrefer" and not args.annotations:
        parser.error("--annotations is required for ScanRefer")
    return args


if __name__ == "__main__":
    experiment(parse_args())
