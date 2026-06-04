from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from drivenarrate.config import ExperimentConfig
from drivenarrate.data.schema import SceneBatch
from drivenarrate.models.lite_model import ModelOutputs


@dataclass
class LossBreakdown:
    total: torch.Tensor
    trajectory: torch.Tensor
    explanation: torch.Tensor
    sparsity: torch.Tensor
    counterfactual: torch.Tensor


def _pearson_correlation(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Compute batch-level Pearson correlation coefficient.
    
    Following paper Eq. (9): L_cf = 1 - ρ_B(Δ_traj, Δ_exp)
    This is scale-invariant and directly maximizes linear co-variation.
    
    Args:
        x: [B] trajectory change magnitudes
        y: [B] explanation change magnitudes
        
    Returns:
        correlation: scalar in [-1, 1]
    """
    if x.numel() <= 1:
        return torch.zeros((), device=x.device)
    
    # Center
    x_mean = x.mean()
    y_mean = y.mean()
    x_centered = x - x_mean
    y_centered = y - y_mean
    
    # Compute correlation
    numerator = (x_centered * y_centered).sum()
    denominator = torch.sqrt((x_centered ** 2).sum() * (y_centered ** 2).sum() + 1e-8)
    
    return numerator / denominator


def compute_drivenarrate_losses(
    outputs: ModelOutputs,
    batch: SceneBatch,
    config: ExperimentConfig,
) -> LossBreakdown:
    if batch.trajectory_targets is None or batch.explanation_tokens is None:
        raise ValueError("Training losses require trajectory_targets and explanation_tokens.")

    # Trajectory loss: L1 + heading (paper mentions both)
    traj_loss = F.l1_loss(outputs.trajectory, batch.trajectory_targets)

    # Explanation loss: token-level cross-entropy
    labels = batch.explanation_tokens[:, 1:]
    exp_loss = F.cross_entropy(
        outputs.explanation_logits.reshape(-1, outputs.explanation_logits.shape[-1]),
        labels.reshape(-1),
        ignore_index=config.dataset.pad_token_id,
    )

    # Sparsity loss: Eq. (5) L_sparse = λ_n Σ m_i (non-ego soft mask sum)
    non_ego_soft = outputs.bottleneck.soft_mask[:, 1:]
    sparse_loss = non_ego_soft.sum(dim=-1).mean()

    # Counterfactual consistency loss: Pearson correlation (Eq. 9)
    if outputs.counterfactual_trajectory is None or outputs.counterfactual_explanation_state is None:
        cf_loss = torch.zeros((), device=outputs.trajectory.device)
    else:
        # Δ_traj = ||Y^traj - Ỹ^traj||_2
        delta_traj = torch.norm(
            (outputs.trajectory - outputs.counterfactual_trajectory).reshape(outputs.trajectory.shape[0], -1),
            dim=-1,
        )
        # Clamp to avoid extreme values
        delta_traj = torch.clamp(delta_traj, min=0.0, max=10.0)
        
        # Δ_exp = 1 - cos(h̄^exp, h̃̄^exp)
        delta_exp = 1.0 - F.cosine_similarity(
            outputs.explanation_state,
            outputs.counterfactual_explanation_state,
            dim=-1,
        )
        # Clamp to [0, 2] (cosine similarity range is [-1, 1])
        delta_exp = torch.clamp(delta_exp, min=0.0, max=2.0)
        
        # L_cf = 1 - ρ_B(Δ_traj, Δ_exp)
        correlation = _pearson_correlation(delta_traj, delta_exp)
        cf_loss = 1.0 - correlation
        
        # Final clamp to avoid NaN propagation
        cf_loss = torch.clamp(cf_loss, min=0.0, max=10.0)

    # Total loss: Eq. (8)
    total = (
        traj_loss
        + config.training.lambda_exp * exp_loss
        + config.training.lambda_sparse * sparse_loss
        + config.training.lambda_cf * cf_loss
    )
    return LossBreakdown(
        total=total,
        trajectory=traj_loss,
        explanation=exp_loss,
        sparsity=sparse_loss,
        counterfactual=cf_loss,
    )
