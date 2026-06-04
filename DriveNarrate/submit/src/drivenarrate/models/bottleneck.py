from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class BottleneckSelection:
    scores: torch.Tensor
    soft_mask: torch.Tensor
    hard_mask: torch.Tensor
    straight_through_mask: torch.Tensor
    selected_tokens: torch.Tensor
    selected_valid_mask: torch.Tensor
    selected_indices: torch.Tensor


class TopKBottleneckSelector(nn.Module):
    def __init__(self, hidden_dim: int, top_k: int, temperature: float):
        super().__init__()
        self.top_k = top_k
        self.temperature = temperature
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, encoded: torch.Tensor, valid_mask: torch.Tensor) -> BottleneckSelection:
        batch_size, num_nodes, hidden_dim = encoded.shape
        raw_scores = self.scorer(encoded).squeeze(-1)
        masked_scores = raw_scores.masked_fill(~valid_mask, -1e4)

        if self.training:
            uniform = torch.rand_like(masked_scores).clamp_(1e-6, 1 - 1e-6)
            logistic_noise = torch.log(uniform) - torch.log1p(-uniform)
            soft_mask = torch.sigmoid((masked_scores + logistic_noise) / self.temperature)
        else:
            soft_mask = torch.sigmoid(masked_scores)
        soft_mask = soft_mask * valid_mask.float()
        soft_mask[:, 0] = 1.0

        non_ego_scores = masked_scores[:, 1:]
        k = min(self.top_k, max(num_nodes - 1, 0))
        if k > 0:
            _, topk_indices = torch.topk(non_ego_scores, k=k, dim=-1)
            topk_indices = topk_indices + 1
        else:
            topk_indices = torch.empty(batch_size, 0, dtype=torch.long, device=encoded.device)

        hard_mask = torch.zeros_like(soft_mask)
        hard_mask[:, 0] = 1.0
        hard_mask.scatter_(1, topk_indices, 1.0)
        hard_mask = hard_mask * valid_mask.float()

        straight_mask = hard_mask + soft_mask - soft_mask.detach()
        selected_indices = torch.cat(
            [torch.zeros(batch_size, 1, dtype=torch.long, device=encoded.device), topk_indices], dim=1
        )
        selected_tokens = torch.gather(
            encoded,
            1,
            selected_indices.unsqueeze(-1).expand(-1, -1, hidden_dim),
        )
        selected_valid_mask = torch.gather(valid_mask, 1, selected_indices)
        selected_tokens = selected_tokens * selected_valid_mask.unsqueeze(-1)

        return BottleneckSelection(
            scores=masked_scores,
            soft_mask=soft_mask,
            hard_mask=hard_mask,
            straight_through_mask=straight_mask,
            selected_tokens=selected_tokens,
            selected_valid_mask=selected_valid_mask,
            selected_indices=selected_indices,
        )
