import argparse

import pytest
import torch
from torch import nn
from torch.nn.functional import one_hot

import setup_paths  # noqa: F401
from arguments import OptimizationParams
from cluster_splat_model import ClusterSplatConfig, ClusterSplatHead
from scene.cross_attention import BiDirectionalCrossAttention, MLP1, PositionEmbeddingSine, SelfAttention
from scene.gaussian_model import GaussianModel
from train_cluster_splat import STEPS, load_checkpoint, save_checkpoint


def make_scene():
    # This test starts at the CLIP token features, so it needs no external model files.
    scene = GaussianModel.__new__(GaussianModel)
    count = 7
    scene.active_sh_degree = 0
    scene._xyz = nn.Parameter(torch.randn(count, 3))
    scene._features_dc = nn.Parameter(torch.randn(count, 1, 3))
    scene._features_rest = nn.Parameter(torch.randn(count, 15, 3))
    scene._scaling = nn.Parameter(torch.randn(count, 3))
    scene._rotation = nn.Parameter(torch.randn(count, 4))
    scene._opacity = nn.Parameter(torch.randn(count, 1))
    scene._ins_feat = nn.Parameter(torch.randn(count, 8))
    scene._cluster_ids = torch.arange(count) % 3
    scene.cluster_features = nn.Parameter(torch.randn(3, 64))
    scene.max_radii2D = torch.zeros(count)
    scene.xyz_gradient_accum = torch.zeros(count, 1)
    scene.denom = torch.zeros(count, 1)
    scene.spatial_lr_scale = 1.0
    scene.mlp1 = MLP1(512, 64)
    scene.position_embedding = PositionEmbeddingSine(64)
    scene.cluster_self_attention = SelfAttention(64)
    scene.cross_attention = BiDirectionalCrossAttention(64)
    return scene


@pytest.fixture
def cpu_checkpoint(monkeypatch):
    load = torch.load

    def cpu_load(path, *, map_location=None, **kwargs):
        if map_location == "cuda":
            map_location = "cpu"
        return load(path, map_location=map_location, **kwargs)

    monkeypatch.setattr(nn.Module, "cuda", lambda self: self)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    monkeypatch.setattr(torch, "load", cpu_load)


@pytest.mark.parametrize("historical", (False, True), ids=("10k", "july-format"))
@torch.no_grad()
def test_checkpoint_restores_scores_and_assignments(tmp_path, cpu_checkpoint, historical):
    parser = argparse.ArgumentParser()
    params = OptimizationParams(parser)
    opt = params.extract(parser.parse_args([]))
    model = make_scene()
    model.training_setup(opt)
    model.eval()
    head = ClusterSplatHead(ClusterSplatConfig(num_clusters=3)).eval()
    labels = model._cluster_ids
    head.set_cluster_labels(labels, model.get_xyz)
    tokens = torch.randn(4, 6, 512)
    expected = head(model.get_xyz, tokens, model, model._ins_feat)

    path = tmp_path / "checkpoint.pth"
    assert STEPS == 10_000
    save_checkpoint(path, model, head, STEPS, "scanrefer")
    checkpoint = torch.load(path, weights_only=False)
    assert len(checkpoint["gaussian_params"]) == 15
    assert not path.with_suffix(".partial").exists()

    if historical:
        checkpoint["iteration"] = 9_000
        checkpoint["cached_assign_probs"] = one_hot(checkpoint.pop("cluster_labels")).float()
        checkpoint["head_state_dict"].update({
            "key_prototypes": torch.zeros(3, 8),
            "residual": torch.zeros(len(labels), 4),
            "proj_residual.0.weight": torch.zeros(64, 7),
            "proj_residual_gate.0.weight": torch.zeros(64, 7),
        })
        torch.save(checkpoint, path)

    restored_model = make_scene()
    restored_head, iteration = load_checkpoint(restored_model, opt, path)
    restored_model.eval()
    restored_head.eval()
    actual = restored_head(restored_model.get_xyz, tokens, restored_model, restored_model._ins_feat)

    assert iteration == (9_000 if historical else 10_000)
    torch.testing.assert_close(restored_head.cluster_labels, labels)
    torch.testing.assert_close(restored_model.get_xyz, model.get_xyz, rtol=0, atol=0)
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
