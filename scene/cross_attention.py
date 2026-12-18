import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionEmbeddingSine(nn.Module):
    """Sinusoidal embedding for normalized 3D coordinates."""

    def __init__(self, num_pos_feats=64):
        super().__init__()
        self.num_pos_feats = num_pos_feats

    def forward(self, xyz):
        axis_dim = self.num_pos_feats // 3

        def encode_axis(coordinates, dim):
            half_dim = dim // 2
            step = math.log(10000) / (half_dim - 1) if half_dim > 1 else 1.0
            frequencies = torch.exp(
                torch.arange(half_dim, dtype=torch.float, device=coordinates.device) * -step
            )
            angles = coordinates.unsqueeze(1) * frequencies.unsqueeze(0)
            embedding = torch.cat((angles.sin(), angles.cos()), dim=1)
            return F.pad(embedding, (0, 1)) if dim % 2 else embedding

        return torch.cat((
            encode_axis(xyz[:, 0], axis_dim),
            encode_axis(xyz[:, 1], axis_dim),
            encode_axis(xyz[:, 2], self.num_pos_feats - 2 * axis_dim),
        ), dim=1)


class SelfAttention(nn.Module):
    """Self-attention over position-aware cluster tokens."""
    def __init__(self, dim, num_heads=4, dropout=0.1):
        super(SelfAttention, self).__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads
        assert self.head_dim * num_heads == dim, "dim must be divisible by num_heads"

        self.scale = self.head_dim ** -0.5

        self.q_linear = nn.Linear(dim, dim)
        self.k_linear = nn.Linear(dim, dim)
        self.v_linear = nn.Linear(dim, dim)
        self.out_linear = nn.Linear(dim, dim)

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        squeeze_output = x.ndim == 2
        if squeeze_output:
            x = x.unsqueeze(0)

        batch_size, seq_len, _ = x.shape
        Q = self.q_linear(x)
        K = self.k_linear(x)
        V = self.v_linear(x)

        # Reshape for multi-head attention
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)  # [batch, heads, seq_len, head_dim]
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Attention scores
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # [batch, heads, seq_len, seq_len]
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        # Apply attention to values
        context = torch.matmul(attention_weights, V)  # [batch, heads, seq_len, head_dim]

        # Concatenate heads
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.dim)

        # Output projection
        output = self.out_linear(context)

        # Residual connection and layer norm
        output = self.norm(x + self.dropout(output))

        if squeeze_output:
            output = output.squeeze(0)

        return output


class BiDirectionalCrossAttention(nn.Module):
    """Attend from cluster tokens to text tokens."""

    def __init__(self, dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.cross_ct = nn.MultiheadAttention(dim, num_heads, dropout=dropout)
        self.dropout_ct = nn.Dropout(dropout)
        self.norm_ct = nn.LayerNorm(dim)

    def forward(self, cluster_feats, text_feats):
        squeeze_output = cluster_feats.ndim == 2
        if squeeze_output:
            cluster_feats = cluster_feats.unsqueeze(0)
            text_feats = text_feats.unsqueeze(0)
        cluster_query = cluster_feats.transpose(0, 1)
        text_context = text_feats.transpose(0, 1)
        update = self.cross_ct(cluster_query, text_context, text_context)[0].transpose(0, 1)
        output = self.norm_ct(cluster_feats + self.dropout_ct(update))
        return output.squeeze(0) if squeeze_output else output


class MLP1(nn.Module):
    """MLP for text embedding projection with normalization and dropout."""
    def __init__(self, in_dim=1024, out_dim=128, dropout=0.1):
        super(MLP1, self).__init__()
        self.fc1 = nn.Linear(in_dim, 512)
        self.norm1 = nn.LayerNorm(512)
        self.dropout1 = nn.Dropout(dropout)

        self.fc2 = nn.Linear(512, 256)
        self.norm2 = nn.LayerNorm(256)
        self.dropout2 = nn.Dropout(dropout)

        self.fc3 = nn.Linear(256, out_dim)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = self.norm1(x)
        x = F.relu(x)
        x = self.dropout1(x)

        x = self.fc2(x)
        x = self.norm2(x)
        x = F.relu(x)
        x = self.dropout2(x)

        x = self.fc3(x)
        x = self.dropout3(x)
        return x
