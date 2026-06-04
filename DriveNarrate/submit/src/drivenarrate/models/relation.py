from __future__ import annotations

import torch
from torch import nn


def masked_mean(x: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    weights = mask.float()
    denom = weights.sum(dim=dim, keepdim=True).clamp_min(1.0)
    return (x * weights.unsqueeze(-1)).sum(dim=dim) / denom


class SceneRelationBuilder:
    def __init__(self, radius: float):
        self.radius = radius

    def __call__(self, positions: torch.Tensor, node_types: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, num_nodes, _ = positions.shape
        pair_mask = valid_mask.unsqueeze(1) & valid_mask.unsqueeze(2)

        distances = torch.cdist(positions, positions)
        near_mask = distances <= self.radius

        src_types = node_types.unsqueeze(2).expand(batch_size, num_nodes, num_nodes)
        dst_types = node_types.unsqueeze(1).expand(batch_size, num_nodes, num_nodes)
        relation_ids = torch.full_like(src_types, 6)

        same = src_types == dst_types
        relation_ids = torch.where((src_types == 0) & (dst_types == 0), torch.zeros_like(relation_ids), relation_ids)
        relation_ids = torch.where(((src_types == 0) & (dst_types == 1)) | ((src_types == 1) & (dst_types == 0)), torch.ones_like(relation_ids), relation_ids)
        relation_ids = torch.where((src_types == 1) & (dst_types == 1), torch.full_like(relation_ids, 2), relation_ids)
        relation_ids = torch.where(((src_types == 0) & (dst_types == 2)) | ((src_types == 2) & (dst_types == 0)), torch.full_like(relation_ids, 3), relation_ids)
        relation_ids = torch.where(((src_types == 1) & (dst_types == 2)) | ((src_types == 2) & (dst_types == 1)), torch.full_like(relation_ids, 4), relation_ids)
        relation_ids = torch.where((src_types == 2) & (dst_types == 2), torch.full_like(relation_ids, 5), relation_ids)

        diagonal = torch.eye(num_nodes, device=positions.device, dtype=torch.bool).unsqueeze(0)
        allowed_mask = pair_mask & (near_mask | diagonal)
        relation_ids = torch.where(allowed_mask, relation_ids, torch.full_like(relation_ids, 6))
        return relation_ids, pair_mask


class RelationAwareSelfAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float, num_relation_types: int = 7):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim)
        self.relation_bias = nn.Embedding(num_relation_types, num_heads)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, relation_ids: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        batch_size, num_nodes, _ = x.shape
        q = self.q_proj(x).view(batch_size, num_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, num_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, num_nodes, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = torch.einsum("bhid,bhjd->bhij", q, k) * self.scale
        relation_bias = self.relation_bias(relation_ids).permute(0, 3, 1, 2)
        attn_scores = attn_scores + relation_bias

        key_mask = valid_mask.unsqueeze(1).unsqueeze(2)
        attn_scores = attn_scores.masked_fill(~key_mask, -1e4)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        out = torch.einsum("bhij,bhjd->bhid", attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(batch_size, num_nodes, self.hidden_dim)
        return self.o_proj(out) * valid_mask.unsqueeze(-1)


class RelationalEncoderLayer(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float):
        super().__init__()
        self.attn = RelationAwareSelfAttention(hidden_dim, num_heads, dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, relation_ids: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self.attn(x, relation_ids, valid_mask))
        x = self.norm2(x + self.ffn(x))
        return x


class RelationalSceneEncoder(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, num_layers: int, dropout: float):
        super().__init__()
        self.layers = nn.ModuleList(
            [RelationalEncoderLayer(hidden_dim, num_heads, dropout) for _ in range(num_layers)]
        )

    def forward(self, x: torch.Tensor, relation_ids: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, relation_ids, valid_mask)
            x = x * valid_mask.unsqueeze(-1)
        return x
