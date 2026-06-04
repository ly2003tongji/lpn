from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from drivenarrate.config import DatasetConfig, ModelConfig
from drivenarrate.data.schema import SceneBatch
from drivenarrate.models.bottleneck import BottleneckSelection, TopKBottleneckSelector
from drivenarrate.models.heads import ExplanationHead, VLMExplanationHead, TrajectoryHead
from drivenarrate.models.relation import RelationalSceneEncoder, SceneRelationBuilder


@dataclass
class ModelOutputs:
    trajectory: torch.Tensor
    explanation_logits: torch.Tensor
    explanation_state: torch.Tensor
    bottleneck: BottleneckSelection
    counterfactual_trajectory: torch.Tensor | None = None
    counterfactual_explanation_state: torch.Tensor | None = None


class DriveNarrateLite(nn.Module):
    def __init__(
        self, 
        dataset_cfg: DatasetConfig, 
        model_cfg: ModelConfig,
        use_vlm_head: bool = False,
        llm_model_name: str = "llava-hf/llava-1.5-7b-hf",
    ):
        super().__init__()
        hidden_dim = model_cfg.hidden_dim

        self.ego_proj = nn.Linear(dataset_cfg.ego_feature_dim, hidden_dim)
        self.agent_proj = nn.Linear(dataset_cfg.agent_feature_dim, hidden_dim)
        self.map_proj = nn.Linear(dataset_cfg.map_feature_dim, hidden_dim)
        self.type_embed = nn.Embedding(3, hidden_dim)

        self.relation_builder = SceneRelationBuilder(radius=model_cfg.relation_radius)
        self.encoder = RelationalSceneEncoder(
            hidden_dim=hidden_dim,
            num_heads=model_cfg.num_heads,
            num_layers=model_cfg.num_layers,
            dropout=model_cfg.dropout,
        )
        self.selector = TopKBottleneckSelector(
            hidden_dim=hidden_dim,
            top_k=model_cfg.top_k,
            temperature=model_cfg.gumbel_temperature,
        )
        self.trajectory_head = TrajectoryHead(
            hidden_dim=hidden_dim,
            horizon=dataset_cfg.trajectory_horizon,
            dropout=model_cfg.dropout,
        )
        
        # 支持 VLM 或简化版解释头
        if use_vlm_head:
            print(f"[DriveNarrateLite] Using VLM explanation head with frozen LLM: {llm_model_name}")
            self.explanation_head = VLMExplanationHead(
                hidden_dim=hidden_dim,
                llm_model_name=llm_model_name,
                max_generation_length=model_cfg.max_generation_length,
                freeze_llm=True,  # 论文要求：冻结 LLM backbone
            )
        else:
            print("[DriveNarrateLite] Using lightweight GRU explanation head (for testing)")
            self.explanation_head = ExplanationHead(
                hidden_dim=hidden_dim,
                vocab_size=dataset_cfg.vocab_size,
                pad_token_id=dataset_cfg.pad_token_id,
                max_generation_length=model_cfg.max_generation_length,
            )

    def _build_tokens(self, batch: SceneBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ego = self.ego_proj(batch.ego_features).unsqueeze(1)
        agents = self.agent_proj(batch.agent_features)
        maps = self.map_proj(batch.map_features)

        tokens = torch.cat([ego, agents, maps], dim=1)

        batch_size = batch.batch_size
        ego_type = torch.zeros(batch_size, 1, dtype=torch.long, device=tokens.device)
        agent_type = torch.ones(batch_size, batch.agent_features.shape[1], dtype=torch.long, device=tokens.device)
        map_type = torch.full(
            (batch_size, batch.map_features.shape[1]), 2, dtype=torch.long, device=tokens.device
        )
        node_types = torch.cat([ego_type, agent_type, map_type], dim=1)

        valid_mask = torch.cat(
            [
                torch.ones(batch_size, 1, dtype=torch.bool, device=tokens.device),
                batch.agent_mask,
                batch.map_mask,
            ],
            dim=1,
        )
        tokens = (tokens + self.type_embed(node_types)) * valid_mask.unsqueeze(-1)

        positions = torch.cat(
            [
                batch.ego_positions.unsqueeze(1),
                batch.agent_positions,
                batch.map_positions,
            ],
            dim=1,
        )
        return tokens, node_types, positions, valid_mask

    def encode_scene(self, batch: SceneBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tokens, node_types, positions, valid_mask = self._build_tokens(batch)
        relation_ids, _ = self.relation_builder(positions, node_types, valid_mask)
        encoded = self.encoder(tokens, relation_ids, valid_mask)
        return encoded, node_types, valid_mask

    def decode(
        self,
        bottleneck: BottleneckSelection,
        explanation_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        trajectory, _ = self.trajectory_head(bottleneck.selected_tokens, bottleneck.selected_valid_mask)
        explanation = self.explanation_head(
            bottleneck.selected_tokens,
            bottleneck.selected_valid_mask,
            explanation_tokens,
        )
        return trajectory, explanation

    def _counterfactual_bottleneck(self, bottleneck: BottleneckSelection) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate counterfactual bottleneck via importance-weighted masking.
        
        Following paper Section 3.5: "tokens are selected for masking via 
        importance-weighted sampling proportional to their bottleneck relevance 
        scores s_i: high-relevance tokens are more likely to be masked, producing 
        larger and more meaningful counterfactual deltas."
        """
        tokens = bottleneck.selected_tokens.clone()
        mask = bottleneck.selected_valid_mask.clone()
        if tokens.shape[1] <= 1:
            return tokens, mask

        batch_size = tokens.shape[0]
        device = tokens.device
        
        for batch_index in range(batch_size):
            # Get valid non-ego indices
            valid_indices = torch.nonzero(mask[batch_index, 1:], as_tuple=False).squeeze(-1)
            if valid_indices.numel() == 0:
                continue
            
            # Get importance scores for these tokens
            # Add 1 to indices because we're looking at non-ego tokens
            actual_indices = valid_indices + 1
            importance_scores = bottleneck.scores[batch_index, actual_indices]
            
            # Clamp scores to avoid NaN/inf issues
            importance_scores = torch.clamp(importance_scores, min=-10.0, max=10.0)
            
            # Convert to probabilities using softmax (higher scores = higher probability)
            # Use temperature to control sharpness of distribution
            temperature = 1.0
            probs = torch.softmax(importance_scores / temperature, dim=0)
            
            # Ensure probabilities are valid (no NaN, sum to 1)
            probs = torch.nan_to_num(probs, nan=1.0/probs.shape[0], posinf=1.0, neginf=0.0)
            probs = probs / probs.sum()  # Renormalize
            
            # Sample based on importance weights using multinomial
            sampled_idx = torch.multinomial(probs, 1).item()
            drop_index = actual_indices[sampled_idx].item()
            
            # Mask the selected token
            tokens[batch_index, drop_index] = 0.0
            mask[batch_index, drop_index] = False
            
        return tokens, mask

    def forward(self, batch: SceneBatch, run_counterfactual: bool = True) -> ModelOutputs:
        encoded, _, valid_mask = self.encode_scene(batch)
        bottleneck = self.selector(encoded, valid_mask)
        trajectory, explanation = self.decode(bottleneck, batch.explanation_tokens)

        cf_traj = None
        cf_state = None
        if run_counterfactual:
            cf_tokens, cf_mask = self._counterfactual_bottleneck(bottleneck)
            cf_bottleneck = BottleneckSelection(
                scores=bottleneck.scores,
                soft_mask=bottleneck.soft_mask,
                hard_mask=bottleneck.hard_mask,
                straight_through_mask=bottleneck.straight_through_mask,
                selected_tokens=cf_tokens,
                selected_valid_mask=cf_mask,
                selected_indices=bottleneck.selected_indices,
            )
            cf_traj, cf_explanation = self.decode(cf_bottleneck, batch.explanation_tokens)
            cf_state = cf_explanation["state"]

        return ModelOutputs(
            trajectory=trajectory,
            explanation_logits=explanation["logits"],
            explanation_state=explanation["state"],
            bottleneck=bottleneck,
            counterfactual_trajectory=cf_traj,
            counterfactual_explanation_state=cf_state,
        )

    @torch.no_grad()
    def predict(
        self,
        batch: SceneBatch,
        bos_token_id: int,
        eos_token_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor, BottleneckSelection]:
        """评估推理接口：返回轨迹、生成 token 和 bottleneck 信息。

        Args:
            batch: 输入场景数据
            bos_token_id: 开始 token id
            eos_token_id: 结束 token id

        Returns:
            (trajectory, generated_tokens, bottleneck)
        """
        encoded, _, valid_mask = self.encode_scene(batch)
        bottleneck = self.selector(encoded, valid_mask)

        trajectory, _ = self.trajectory_head(
            bottleneck.selected_tokens,
            bottleneck.selected_valid_mask,
        )
        generated_tokens = self.explanation_head.generate(
            bottleneck.selected_tokens,
            bottleneck.selected_valid_mask,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
        )
        return trajectory, generated_tokens, bottleneck
