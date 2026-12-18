#!/usr/bin/env python3
"""Build fixed scene-adaptive cluster labels from a Stage 1 checkpoint."""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch


DEFAULT_SCENES = [
    "scene0000_00", "scene0062_00", "scene0070_00", "scene0097_00", "scene0140_00",
    "scene0200_00", "scene0347_00", "scene0400_00", "scene0590_00", "scene0645_00",
]


@dataclass
class ClusterStats:
    count: np.ndarray
    sum_f: np.ndarray
    sum_x: np.ndarray

    @property
    def k(self) -> int:
        return len(self.count)


@dataclass(frozen=True)
class FeatureCost:
    variance: float
    penalty: float


def _extract_model_params(checkpoint_obj):
    if isinstance(checkpoint_obj, tuple) and len(checkpoint_obj) == 2:
        return checkpoint_obj[0]
    if isinstance(checkpoint_obj, dict) and "gaussian_params" in checkpoint_obj:
        return checkpoint_obj["gaussian_params"]
    raise ValueError("Unsupported checkpoint format; expected tuple or dict with gaussian_params")


def _to_numpy_tensor(x) -> np.ndarray:
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)

def load_checkpoint_features(checkpoint_path: str) -> tuple[np.ndarray, np.ndarray]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    params = _extract_model_params(checkpoint)
    xyz = _to_numpy_tensor(params[1]).astype(np.float32, copy=False)
    if len(params) in (14, 15):
        features = params[7]
    elif len(params) >= 19:
        features = params[8]
    else:
        raise ValueError(f"Unsupported Stage 1 checkpoint format with {len(params)} entries")
    features = _to_numpy_tensor(features).astype(np.float32, copy=False)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or features.ndim != 2 or len(xyz) != len(features) or not len(xyz):
        raise ValueError(f"Expected aligned Gaussian positions and features, got {xyz.shape} and {features.shape}")
    minimum = xyz.min(axis=0, keepdims=True)
    span = np.maximum(xyz.max(axis=0, keepdims=True) - minimum, 1e-6)
    return (xyz - minimum) / span, features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)


def compact_relabel(labels: np.ndarray) -> np.ndarray:
    return np.unique(labels, return_inverse=True)[1].astype(np.int64, copy=False)


def build_voxel_seeds(xyz: np.ndarray, features: np.ndarray, voxel_size: float) -> tuple[np.ndarray, ClusterStats]:
    """Group voxels by the signed dominant channel of the instance feature."""
    keys = np.floor(xyz / voxel_size).astype(np.int64)
    max_key = max(int(math.ceil(1.0 / voxel_size)) - 1, 1)
    keys = np.clip(keys, 0, max_key)
    dims = keys.max(axis=0) + 1
    codes = keys[:, 0] + dims[0] * (keys[:, 1] + dims[1] * keys[:, 2])
    cells = compact_relabel(codes)
    dominant = np.argmax(np.abs(features), axis=1)
    sign = features[np.arange(len(features)), dominant] >= 0
    labels = compact_relabel(cells * (features.shape[1] * 2) + dominant * 2 + sign)
    counts = np.bincount(labels)
    feature_sums = np.zeros((len(counts), features.shape[1]), dtype=np.float64)
    xyz_sums = np.zeros((len(counts), 3), dtype=np.float64)
    np.add.at(feature_sums, labels, features.astype(np.float64))
    np.add.at(xyz_sums, labels, xyz.astype(np.float64))
    return labels, ClusterStats(counts, feature_sums, xyz_sums)


def make_feature_cost(seed_features: np.ndarray, var_floor: float) -> FeatureCost:
    count, dimension = seed_features.shape
    residual = max(count - float(np.linalg.norm(seed_features.sum(axis=0))), 0.0)
    variance = max(residual / (count * dimension), var_floor)
    penalty = 0.5 * (dimension + 1) * math.log(count)
    return FeatureCost(variance, penalty)


def _cost(component_size: int, feature_sum: np.ndarray, ctx: FeatureCost) -> float:
    dimension = feature_sum.shape[0]
    residual = max(component_size - float(np.linalg.norm(feature_sum)), 0.0)
    likelihood = 0.5 * (float(component_size) * dimension * math.log(2.0 * math.pi * ctx.variance)
                        + residual / ctx.variance)
    return likelihood + ctx.penalty


def _merge_cost(count: np.ndarray, feature_sum: np.ndarray, a: int, b: int, ctx: FeatureCost) -> float:
    return _cost(int(count[a] + count[b]), feature_sum[a] + feature_sum[b], ctx)


def build_mst_whitened_featxyz_edges(stats: ClusterStats) -> List[Tuple[int, int]]:
    """Parameter-free MST after per-dimension whitening of feature and xyz centroids."""
    k = stats.k
    if k <= 1:
        return []
    feat = stats.sum_f / np.maximum(np.linalg.norm(stats.sum_f, axis=1, keepdims=True), 1e-12)
    xyz = (stats.sum_x / stats.count[:, None]).astype(np.float32).astype(np.float64)
    z = np.concatenate([feat, xyz], axis=1).astype(np.float64, copy=False)
    z = (z - z.mean(axis=0, keepdims=True)) / np.maximum(z.std(axis=0, keepdims=True), 1e-6)
    z = z.astype(np.float32, copy=False)
    sq = np.sum(z * z, axis=1, keepdims=True)
    dist = np.maximum(sq + sq.T - 2.0 * (z @ z.T), 0.0)
    np.fill_diagonal(dist, np.inf)

    in_tree = np.zeros(k, dtype=bool)
    in_tree[0] = True
    min_dist = dist[0].copy()
    parent = np.zeros(k, dtype=np.int64)
    edges: List[Tuple[int, int]] = []
    for _ in range(k - 1):
        masked = np.where(in_tree, np.inf, min_dist)
        j = int(np.argmin(masked))
        if not np.isfinite(masked[j]):
            break
        i = int(parent[j])
        edges.append((i, j))
        in_tree[j] = True
        better = dist[j] < min_dist
        parent[better] = j
        min_dist[better] = dist[j][better]
    return edges


def greedy_mdl_merge(labels: np.ndarray, edges: Sequence[Tuple[int, int]], seed_features: np.ndarray, ctx: FeatureCost) -> Tuple[np.ndarray, Dict]:
    k = len(seed_features)
    if k <= 1 or not edges:
        return labels.copy(), {
            "active_k_before": int(k),
            "active_k_after": int(k),
            "candidate_edges": int(len(edges)),
            "checked_edges": 0,
            "accepted_edges": 0,
            "positive_initial_edges": 0,
            "best_initial_gain": 0.0,
        }

    count = np.ones(k, dtype=np.int64)
    feature_sum = seed_features.copy()
    parent = np.arange(k, dtype=np.int64)
    active = np.ones(k, dtype=bool)
    version = np.zeros(k, dtype=np.int64)
    base_cost = np.asarray([_cost(1, feature_sum[i], ctx) for i in range(k)], dtype=np.float64)
    neighbors: List[set] = [set() for _ in range(k)]

    def find(x: int) -> int:
        y = int(x)
        while parent[y] != y:
            parent[y] = parent[parent[y]]
            y = int(parent[y])
        return y

    heap: List[Tuple[float, int, int, int, int]] = []
    positive_initial = 0
    best_initial_gain = -float("inf")
    for a0, b0 in edges:
        a, b = int(a0), int(b0)
        if a == b or a < 0 or b < 0 or a >= k or b >= k:
            continue
        neighbors[a].add(b)
        neighbors[b].add(a)
        gain = base_cost[a] + base_cost[b] - _merge_cost(count, feature_sum, a, b, ctx)
        best_initial_gain = max(best_initial_gain, float(gain))
        if gain > 0.0:
            positive_initial += 1
        heapq.heappush(heap, (-float(gain), a, b, int(version[a]), int(version[b])))

    checked = 0
    accepted = 0
    stale = 0

    while heap:
        _neg_gain, a0, b0, va, vb = heapq.heappop(heap)
        a, b = find(a0), find(b0)
        if a == b or not active[a] or not active[b]:
            stale += 1
            continue
        if version[a] != va or version[b] != vb:
            stale += 1
            gain = base_cost[a] + base_cost[b] - _merge_cost(count, feature_sum, a, b, ctx)
            heapq.heappush(heap, (-float(gain), a, b, int(version[a]), int(version[b])))
            continue

        checked += 1
        gain = base_cost[a] + base_cost[b] - _merge_cost(count, feature_sum, a, b, ctx)
        if gain <= 0.0:
            # Heap is ordered by current/reinserted gain.  Because some stale
            # entries may remain, keep popping rather than early-breaking.
            continue

        # Keep the larger component as the root to reduce neighbor-set churn.
        root, other = (a, b) if count[a] >= count[b] else (b, a)
        parent[other] = root
        active[other] = False
        feature_sum[root] += feature_sum[other]
        count[root] += count[other]
        base_cost[root] = _cost(int(count[root]), feature_sum[root], ctx)
        version[root] += 1
        accepted += 1

        new_neighbors = (neighbors[root] | neighbors[other]) - {root, other}
        neighbors[root] = set()
        neighbors[other] = set()
        for n0 in new_neighbors:
            n = find(int(n0))
            if n == root or not active[n]:
                continue
            neighbors[root].add(n)
            neighbors[n].discard(other)
            neighbors[n].discard(a)
            neighbors[n].discard(b)
            neighbors[n].add(root)
            gain_n = base_cost[root] + base_cost[n] - _merge_cost(count, feature_sum, root, n, ctx)
            heapq.heappush(heap, (-float(gain_n), root, n, int(version[root]), int(version[n])))

    roots = np.asarray([find(int(label)) for label in labels], dtype=np.int64)
    merged = compact_relabel(roots)
    active_after = int(np.unique(merged).shape[0])
    return merged, {
        "active_k_before": int(k),
        "active_k_after": active_after,
        "candidate_edges": int(len(edges)),
        "checked_edges": int(checked),
        "accepted_edges": int(accepted),
        "stale_heap_entries": int(stale),
        "positive_initial_edges": int(positive_initial),
        "best_initial_gain": float(best_initial_gain if np.isfinite(best_initial_gain) else 0.0),
    }

def build_gmdl_labels(
    xyz: np.ndarray, features: np.ndarray, voxel_size: float = 0.05, var_floor: float = 1e-6
) -> tuple[np.ndarray, dict]:
    labels, stats = build_voxel_seeds(xyz, features, voxel_size)
    edges = build_mst_whitened_featxyz_edges(stats)
    atoms = stats.sum_f / np.maximum(np.linalg.norm(stats.sum_f, axis=1, keepdims=True), 1e-12)
    context = make_feature_cost(atoms, var_floor)
    return greedy_mdl_merge(labels, edges, atoms, context)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenes", nargs="+", default=DEFAULT_SCENES)
    parser.add_argument("--checkpoint_template", default="ref_output/scangs_instance_ablation/{scene}_original/checkpoint_final.pth")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--voxel_size", type=float, default=0.05)
    parser.add_argument("--var_floor", type=float, default=1e-6)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 0 < args.voxel_size <= 1 or not math.isfinite(args.var_floor) or args.var_floor <= 0:
        parser.error("voxel size must be in (0, 1] and the variance floor must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    scenes = []
    for scene in args.scenes:
        checkpoint_path = args.checkpoint_template.format(scene=scene)
        output = args.output_dir / "gmdl_feat" / scene
        output.mkdir(parents=True, exist_ok=True)
        label_path = output / "cluster_labels.npy"
        metadata_path = output / "metadata.json"
        if args.resume and label_path.is_file() and metadata_path.is_file():
            record = json.loads(metadata_path.read_text())["manifest"]
        else:
            xyz, features = load_checkpoint_features(checkpoint_path)
            labels, info = build_gmdl_labels(xyz, features, args.voxel_size, args.var_floor)
            record = {
                "scene": scene,
                "method": "gmdl_feat",
                "labels_path": str(label_path),
                "num_clusters_for_train": int(labels.max()) + 1,
            }
            temporary_path = label_path.with_suffix(".tmp")
            with temporary_path.open("wb") as stream:
                np.save(stream, labels.astype(np.int32, copy=False))
            temporary_path.replace(label_path)
            metadata = {
                "manifest": record,
                "info": info,
                "checkpoint": checkpoint_path,
                "voxel_size": args.voxel_size,
                "var_floor": args.var_floor,
            }
            temporary_metadata = metadata_path.with_suffix(".tmp")
            temporary_metadata.write_text(json.dumps(metadata, indent=2) + "\n")
            temporary_metadata.replace(metadata_path)
        scenes.append(record)
        print(f"{scene}: {record['num_clusters_for_train']} clusters at {label_path}", flush=True)

    with (args.output_dir / "manifest.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["scene", "method", "labels_path", "num_clusters_for_train"])
        writer.writeheader()
        writer.writerows(scenes)


if __name__ == "__main__":
    main()
