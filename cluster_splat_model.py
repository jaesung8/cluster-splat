"""ClusterSplat Stage 2 with fixed scene-adaptive cluster assignments."""

from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ClusterSplatConfig:
    num_clusters: int
    embed_dim: ClassVar[int] = 64
    key_dim: ClassVar[int] = 8
    scorer_mlp_hidden_dim: ClassVar[int] = 128
    scorer_mode: ClassVar[str] = "token_mlp"
    scorer_temperature: ClassVar[float] = 1.0
    token_attention_temperature: ClassVar[float] = 1.0
    position_embedding_type: ClassVar[str] = "sinusoidal"
    position_injection_mode: ClassVar[str] = "token_add"
    cross_attention_use_ffn: ClassVar[bool] = False
    cross_attention_layers: ClassVar[int] = 1
    disable_residual_refinement: ClassVar[bool] = True
    disable_cluster_pos_emb: ClassVar[bool] = False
    disable_cluster_self_attention: ClassVar[bool] = False
    post_cross_cluster_self_attention: ClassVar[bool] = False
    disable_cross_attention: ClassVar[bool] = False
    hard_assignment: ClassVar[bool] = True
    adaptive_k_mode: ClassVar[str] = "off"
    candidate_granularity: ClassVar[str] = "cluster"

    def validate(self):
        # Older torch archives restore an instance's saved attributes. Check
        # them against the fixed architecture before accepting the weights.
        for name in self.__class__.__annotations__:
            if name == "num_clusters":
                continue
            expected = getattr(ClusterSplatConfig, name)
            if getattr(self, name) != expected:
                raise ValueError(f"Unsupported {name}={getattr(self, name)!r}, expected {expected!r}")
        if self.num_clusters < 1:
            raise ValueError("ClusterSplat requires at least one cluster")


class ClusterSplatHead(nn.Module):
    def __init__(self, cfg: ClusterSplatConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.scorer_mlp = nn.Sequential(
            nn.Linear(cfg.embed_dim * 4, cfg.scorer_mlp_hidden_dim),
            nn.LayerNorm(cfg.scorer_mlp_hidden_dim),
            nn.ReLU(),
            nn.Linear(cfg.scorer_mlp_hidden_dim, 1),
        )
        self.register_buffer("cluster_labels", None, persistent=False)
        self.register_buffer("_assignment", None, persistent=False)
        self.register_buffer("_centroid", None, persistent=False)
        self.register_buffer("_normalized_centroid", None, persistent=False)

    @torch.no_grad()
    def set_cluster_labels(self, labels: torch.Tensor, gauss_xyz: torch.Tensor):
        if labels.ndim != 1 or labels.shape[0] != gauss_xyz.shape[0] or not labels.numel():
            raise ValueError("Fixed cluster labels must contain one index for each Gaussian")
        if labels.is_floating_point() or labels.is_complex():
            raise ValueError("Fixed cluster labels must be integer indices")
        labels = labels.to(device=gauss_xyz.device, dtype=torch.long)
        if labels.min().item() < 0 or labels.max().item() >= self.cfg.num_clusters:
            raise ValueError("Fixed cluster label is out of range")
        assignment = F.one_hot(labels, num_classes=self.cfg.num_clusters).to(gauss_xyz.dtype)
        counts = assignment.sum(0).clamp_min(1e-8)
        centroid = (assignment.T @ gauss_xyz.detach()) / counts[:, None]
        lower = gauss_xyz.amin(0)
        span = (gauss_xyz.amax(0) - lower).clamp_min(1e-6)
        self.cluster_labels = labels
        self._assignment = assignment
        self._centroid = centroid
        self._normalized_centroid = 2.0 * (centroid - lower) / span - 1.0

    def load_from_checkpoint(
        self,
        checkpoint_data: dict,
        ins_feat: torch.Tensor,
        gauss_xyz: torch.Tensor,
        device=None,
    ) -> torch.Tensor:
        cfg = checkpoint_data["config"]
        cfg.validate()
        if cfg.num_clusters != self.cfg.num_clusters:
            raise ValueError("Checkpoint and requested head have different cluster counts")

        state = {
            name: weight
            for name, weight in checkpoint_data["head_state_dict"].items()
            if name not in {"key_prototypes", "residual"}
            and not name.startswith(("proj_residual.", "proj_residual_gate."))
        }
        self.load_state_dict(state)
        labels = checkpoint_data.get("cluster_labels")
        if labels is None:
            assignment = checkpoint_data["cached_assign_probs"]
            if assignment.shape != (gauss_xyz.shape[0], self.cfg.num_clusters):
                raise ValueError("Checkpoint contains an incompatible fixed assignment matrix")
            if not torch.all(assignment.sum(dim=1).eq(1) & assignment.amax(dim=1).eq(1)):
                raise ValueError("Checkpoint must contain one hard assignment per Gaussian")
            labels = assignment.argmax(dim=1)
        destination = gauss_xyz.device if device is None else device
        self.set_cluster_labels(labels, gauss_xyz.to(destination))
        return checkpoint_data.get("ins_feat", ins_feat).to(destination)

    def forward(
        self,
        gauss_xyz: torch.Tensor,
        token_feat: torch.Tensor,
        gaussians,
        ins_feat: torch.Tensor,
        return_gaussian_logits: bool = True,
    ) -> dict[str, torch.Tensor | None]:
        if self.cluster_labels is None or len(self.cluster_labels) != len(gauss_xyz):
            raise ValueError("Initialize fixed assignments for this Gaussian scene before scoring")
        text = gaussians.mlp1(token_feat)
        position = gaussians.position_embedding(self._normalized_centroid)
        cluster = gaussians.cluster_self_attention(gaussians.cluster_features + position)
        cluster = cluster.unsqueeze(0).expand(text.shape[0], -1, -1)
        cluster = gaussians.cross_attention(cluster, text)

        similarity = torch.einsum(
            "skd,sld->skl", F.normalize(cluster, dim=-1), F.normalize(text, dim=-1)
        )
        query = torch.einsum("skl,sld->skd", similarity.softmax(dim=-1), text)
        pairs = torch.cat([cluster, query, cluster * query, (cluster - query).abs()], dim=-1)
        scores = self.scorer_mlp(pairs).squeeze(-1)
        return {
            "assign_probs": self._assignment,
            "cluster_sim": scores,
            "gauss_logits": scores[:, self.cluster_labels, None] if return_gaussian_logits else None,
            "cluster_centroid": self._centroid,
        }
