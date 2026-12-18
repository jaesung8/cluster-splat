import torch
from torch import nn
from torch.nn import functional as F

from cluster_splat_model import ClusterSplatConfig, ClusterSplatHead


class JulyGaussianInputs(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp1 = nn.Identity()
        self.cluster_features = nn.Parameter(torch.randn(3, 64))
        self.attention = nn.MultiheadAttention(64, 4, batch_first=True)
        self.norm = nn.LayerNorm(64)

    def position_embedding(self, coordinates):
        return coordinates[:, :1].expand(-1, 64).sin()

    def cluster_self_attention(self, tokens):
        return tokens + tokens.mean(dim=-2, keepdim=True)

    def cross_attention(self, tokens, text):
        return self.norm(tokens + self.attention(tokens, text, text)[0])


def test_july_formula_and_legacy_head_checkpoint():
    xyz = torch.randn(15, 3)
    labels = torch.arange(15) % 3
    stored = F.one_hot(labels).float()
    image = JulyGaussianInputs()
    text = torch.randn(2, 7, 64)
    features = torch.randn(15, 8)
    cfg = ClusterSplatConfig(num_clusters=3)
    head = ClusterSplatHead(cfg)
    saved_state = dict(head.state_dict())
    saved_state["key_prototypes"] = torch.zeros(3, 8)
    saved_state["residual"] = torch.zeros(15, 4)
    saved_state["proj_residual.0.weight"] = torch.zeros(64, 7)
    saved_state["proj_residual_gate.0.weight"] = torch.zeros(64, 7)
    restored = ClusterSplatHead(cfg)
    checkpoint = {
        "head_state_dict": saved_state,
        "cached_assign_probs": stored,
        "config": cfg,
    }
    assert restored.load_from_checkpoint(checkpoint, features, xyz, device="cpu") is features

    centroids = stored.T @ xyz / stored.sum(0)[:, None]
    lower, upper = xyz.amin(0), xyz.amax(0)
    geometry = (centroids - lower) / (upper - lower) * 2 - 1
    clusters = image.cluster_self_attention(image.cluster_features + image.position_embedding(geometry))
    tokens = image.cross_attention(clusters.unsqueeze(0).expand(2, -1, -1), text)
    similarity = F.normalize(tokens, dim=-1) @ F.normalize(text, dim=-1).transpose(-1, -2)
    context = similarity.softmax(dim=-1) @ text
    expected = head.scorer_mlp(torch.cat([tokens, context, tokens * context, (tokens - context).abs()], dim=-1)).squeeze(-1)
    result = restored(xyz, text, image, features)
    torch.testing.assert_close(result["cluster_sim"], expected)
    torch.testing.assert_close(result["cluster_centroid"], centroids)
    torch.testing.assert_close(result["assign_probs"], stored)
    torch.testing.assert_close(result["gauss_logits"], expected[:, labels, None])
    assert restored(xyz, text, image, features, return_gaussian_logits=False)["gauss_logits"] is None
    result["gauss_logits"].sum().backward()
    assert all(p.grad is not None for p in restored.scorer_mlp.parameters())


def test_compact_checkpoint_recreates_the_assignments():
    cfg = ClusterSplatConfig(3)
    head = ClusterSplatHead(cfg)
    labels = torch.tensor([2, 1, 0, 1, 2])
    positions = torch.arange(15, dtype=torch.float32).reshape(5, 3)
    features = torch.randn(5, 8)
    model = JulyGaussianInputs()
    text = torch.randn(2, 5, 64)
    head.set_cluster_labels(labels, positions)

    checkpoint = {
        "config": cfg,
        "cluster_labels": head.cluster_labels,
        "head_state_dict": head.state_dict(),
    }
    restored = ClusterSplatHead(cfg)
    restored.load_from_checkpoint(checkpoint, features, positions)
    torch.testing.assert_close(restored.cluster_labels, labels)
    actual = restored(positions, text, model, features)
    expected = head(positions, text, model, features)
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name])
