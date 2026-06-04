"""DriveNarrate++ 基线模型变体。

实现论文 ablation study 中的 4 个对比模型:
1. ParallelDecoderModel  — 双独立解码器，无共享 bottleneck
2. SharedLatentModel     — 共享全局潜在向量
3. StaticSlotModel       — 固定可学习 slot 替代动态选择
4. FullContextModel      — 完整编码 token，无选择

另外 "Ours w/o CCL" 通过设置 lambda_cf=0 即可，不需要新模型。
"""

from __future__ import annotations

import torch
from torch import nn

from drivenarrate.config import DatasetConfig, ModelConfig
from drivenarrate.data.schema import SceneBatch
from drivenarrate.models.bottleneck import BottleneckSelection
from drivenarrate.models.lite_model import DriveNarrateLite, ModelOutputs
from drivenarrate.models.relation import masked_mean


def _dummy_bottleneck(
    tokens: torch.Tensor,
    valid_mask: torch.Tensor,
) -> BottleneckSelection:
    """构造不含真实选择信息的虚拟 BottleneckSelection。"""
    bs, n, _ = tokens.shape
    device = tokens.device
    return BottleneckSelection(
        scores=torch.zeros(bs, n, device=device),
        soft_mask=valid_mask.float(),
        hard_mask=valid_mask.float(),
        straight_through_mask=valid_mask.float(),
        selected_tokens=tokens,
        selected_valid_mask=valid_mask,
        selected_indices=torch.arange(n, device=device).unsqueeze(0).expand(bs, -1),
    )


class FullContextModel(DriveNarrateLite):
    """Full-Context w/o Selection: 用全部编码 token 解码，跳过 bottleneck。

    两个解码器共享相同的全量编码 token，但不做 top-K 选择。
    不使用 counterfactual。
    """

    def forward(
        self, batch: SceneBatch, run_counterfactual: bool = True
    ) -> ModelOutputs:
        encoded, _, valid_mask = self.encode_scene(batch)

        bottleneck = _dummy_bottleneck(encoded, valid_mask)
        trajectory, explanation = self.decode(bottleneck, batch.explanation_tokens)

        return ModelOutputs(
            trajectory=trajectory,
            explanation_logits=explanation["logits"],
            explanation_state=explanation["state"],
            bottleneck=bottleneck,
            counterfactual_trajectory=None,
            counterfactual_explanation_state=None,
        )

    @torch.no_grad()
    def predict(
        self, batch: SceneBatch, bos_token_id: int, eos_token_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor, BottleneckSelection]:
        encoded, _, valid_mask = self.encode_scene(batch)
        bottleneck = _dummy_bottleneck(encoded, valid_mask)
        trajectory, _ = self.trajectory_head(
            bottleneck.selected_tokens, bottleneck.selected_valid_mask,
        )
        generated = self.explanation_head.generate(
            bottleneck.selected_tokens, bottleneck.selected_valid_mask,
            bos_token_id=bos_token_id, eos_token_id=eos_token_id,
        )
        return trajectory, generated, bottleneck


class ParallelDecoderModel(DriveNarrateLite):
    """Parallel-Dec.: 双独立解码器，不共享 bottleneck 表示。

    与 FullContext 的区别: 各解码器有独立的投影层，
    不共享 bottleneck 中间表示。
    """

    def __init__(
        self, dataset_cfg: DatasetConfig, model_cfg: ModelConfig
    ) -> None:
        super().__init__(dataset_cfg, model_cfg)
        hidden_dim = model_cfg.hidden_dim
        # 独立的 trajectory 前投影
        self.traj_proj = nn.Linear(hidden_dim, hidden_dim)
        # 独立的 explanation 前投影
        self.exp_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(
        self, batch: SceneBatch, run_counterfactual: bool = True
    ) -> ModelOutputs:
        encoded, _, valid_mask = self.encode_scene(batch)

        # 两条独立路径: 各自投影后再解码
        traj_tokens = self.traj_proj(encoded)
        exp_tokens = self.exp_proj(encoded)

        trajectory, _ = self.trajectory_head(traj_tokens, valid_mask)
        explanation = self.explanation_head(
            exp_tokens, valid_mask, batch.explanation_tokens
        )

        bottleneck = _dummy_bottleneck(encoded, valid_mask)

        return ModelOutputs(
            trajectory=trajectory,
            explanation_logits=explanation["logits"],
            explanation_state=explanation["state"],
            bottleneck=bottleneck,
            counterfactual_trajectory=None,
            counterfactual_explanation_state=None,
        )

    @torch.no_grad()
    def predict(
        self, batch: SceneBatch, bos_token_id: int, eos_token_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor, BottleneckSelection]:
        encoded, _, valid_mask = self.encode_scene(batch)
        traj_tokens = self.traj_proj(encoded)
        exp_tokens = self.exp_proj(encoded)
        trajectory, _ = self.trajectory_head(traj_tokens, valid_mask)
        generated = self.explanation_head.generate(
            exp_tokens, valid_mask,
            bos_token_id=bos_token_id, eos_token_id=eos_token_id,
        )
        bottleneck = _dummy_bottleneck(encoded, valid_mask)
        return trajectory, generated, bottleneck


class SharedLatentModel(DriveNarrateLite):
    """Shared-Latent: 编码后 mean-pool 为单一共享向量，再解码。

    所有编码 token 均被 pool 到一个全局表示，
    该表示同时用于 trajectory 和 explanation 解码。
    """

    def forward(
        self, batch: SceneBatch, run_counterfactual: bool = True
    ) -> ModelOutputs:
        encoded, _, valid_mask = self.encode_scene(batch)

        # Mean-pool → (B, D)
        pooled = masked_mean(encoded, valid_mask, dim=1)
        # 扩展为 (B, 1, D) 单 token 序列
        shared_token = pooled.unsqueeze(1)
        shared_mask = torch.ones(
            shared_token.shape[0], 1,
            dtype=torch.bool, device=shared_token.device,
        )

        bottleneck = BottleneckSelection(
            scores=torch.zeros(shared_token.shape[0], 1, device=shared_token.device),
            soft_mask=shared_mask.float(),
            hard_mask=shared_mask.float(),
            straight_through_mask=shared_mask.float(),
            selected_tokens=shared_token,
            selected_valid_mask=shared_mask,
            selected_indices=torch.zeros(
                shared_token.shape[0], 1,
                dtype=torch.long, device=shared_token.device,
            ),
        )

        trajectory, explanation = self.decode(bottleneck, batch.explanation_tokens)

        return ModelOutputs(
            trajectory=trajectory,
            explanation_logits=explanation["logits"],
            explanation_state=explanation["state"],
            bottleneck=bottleneck,
            counterfactual_trajectory=None,
            counterfactual_explanation_state=None,
        )

    @torch.no_grad()
    def predict(
        self, batch: SceneBatch, bos_token_id: int, eos_token_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor, BottleneckSelection]:
        encoded, _, valid_mask = self.encode_scene(batch)
        pooled = masked_mean(encoded, valid_mask, dim=1)
        shared_token = pooled.unsqueeze(1)
        shared_mask = torch.ones(
            shared_token.shape[0], 1,
            dtype=torch.bool, device=shared_token.device,
        )
        trajectory, _ = self.trajectory_head(shared_token, shared_mask)
        generated = self.explanation_head.generate(
            shared_token, shared_mask,
            bos_token_id=bos_token_id, eos_token_id=eos_token_id,
        )
        bottleneck = BottleneckSelection(
            scores=torch.zeros(shared_token.shape[0], 1, device=shared_token.device),
            soft_mask=shared_mask.float(),
            hard_mask=shared_mask.float(),
            straight_through_mask=shared_mask.float(),
            selected_tokens=shared_token,
            selected_valid_mask=shared_mask,
            selected_indices=torch.zeros(
                shared_token.shape[0], 1,
                dtype=torch.long, device=shared_token.device,
            ),
        )
        return trajectory, generated, bottleneck


class StaticSlotModel(DriveNarrateLite):
    """Static-Slot: 固定可学习 slot 向量替代动态 Gumbel 选择。

    使用 top_k+1 个可学习 slot，通过 cross-attention
    从编码 token 中聚合信息，生成固定大小的瓶颈表示。
    """

    def __init__(
        self, dataset_cfg: DatasetConfig, model_cfg: ModelConfig
    ) -> None:
        super().__init__(dataset_cfg, model_cfg)
        hidden_dim = model_cfg.hidden_dim
        num_slots = model_cfg.top_k + 1  # +1 对应 ego slot

        # 可学习 slot 向量
        self.slots = nn.Parameter(torch.randn(num_slots, hidden_dim) * 0.02)
        # Cross-attention 投影
        self.slot_q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.slot_k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.slot_v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.slot_norm = nn.LayerNorm(hidden_dim)

    def _cross_attend_slots(
        self,
        encoded: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Slot 对编码 token 做 cross-attention。"""
        bs = encoded.shape[0]
        slots = self.slots.unsqueeze(0).expand(bs, -1, -1)  # (B, K, D)

        q = self.slot_q_proj(slots)
        k = self.slot_k_proj(encoded)
        v = self.slot_v_proj(encoded)

        d = q.shape[-1]
        scores = torch.einsum("bid,bjd->bij", q, k) / (d ** 0.5)
        scores = scores.masked_fill(~valid_mask.unsqueeze(1), float("-inf"))
        weights = torch.softmax(scores, dim=-1)

        attended = torch.einsum("bij,bjd->bid", weights, v)
        slot_tokens = self.slot_norm(slots + attended)

        slot_mask = torch.ones(
            bs, slot_tokens.shape[1],
            dtype=torch.bool, device=encoded.device,
        )
        return slot_tokens, slot_mask

    def forward(
        self, batch: SceneBatch, run_counterfactual: bool = True
    ) -> ModelOutputs:
        encoded, _, valid_mask = self.encode_scene(batch)

        slot_tokens, slot_mask = self._cross_attend_slots(encoded, valid_mask)

        bs = slot_tokens.shape[0]
        num_slots = slot_tokens.shape[1]
        bottleneck = BottleneckSelection(
            scores=torch.zeros(bs, num_slots, device=slot_tokens.device),
            soft_mask=slot_mask.float(),
            hard_mask=slot_mask.float(),
            straight_through_mask=slot_mask.float(),
            selected_tokens=slot_tokens,
            selected_valid_mask=slot_mask,
            selected_indices=torch.arange(
                num_slots, device=slot_tokens.device
            ).unsqueeze(0).expand(bs, -1),
        )

        trajectory, explanation = self.decode(bottleneck, batch.explanation_tokens)

        return ModelOutputs(
            trajectory=trajectory,
            explanation_logits=explanation["logits"],
            explanation_state=explanation["state"],
            bottleneck=bottleneck,
            counterfactual_trajectory=None,
            counterfactual_explanation_state=None,
        )

    @torch.no_grad()
    def predict(
        self, batch: SceneBatch, bos_token_id: int, eos_token_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor, BottleneckSelection]:
        encoded, _, valid_mask = self.encode_scene(batch)
        slot_tokens, slot_mask = self._cross_attend_slots(encoded, valid_mask)
        trajectory, _ = self.trajectory_head(slot_tokens, slot_mask)
        generated = self.explanation_head.generate(
            slot_tokens, slot_mask,
            bos_token_id=bos_token_id, eos_token_id=eos_token_id,
        )
        bs = slot_tokens.shape[0]
        num_slots = slot_tokens.shape[1]
        bottleneck = BottleneckSelection(
            scores=torch.zeros(bs, num_slots, device=slot_tokens.device),
            soft_mask=slot_mask.float(),
            hard_mask=slot_mask.float(),
            straight_through_mask=slot_mask.float(),
            selected_tokens=slot_tokens,
            selected_valid_mask=slot_mask,
            selected_indices=torch.arange(
                num_slots, device=slot_tokens.device
            ).unsqueeze(0).expand(bs, -1),
        )
        return trajectory, generated, bottleneck


# ---------- 模型工厂 ----------

_VARIANT_MAP = {
    "ours": DriveNarrateLite,
    "parallel": ParallelDecoderModel,
    "shared_latent": SharedLatentModel,
    "static_slot": StaticSlotModel,
    "full_context": FullContextModel,
}


def build_model(
    dataset_cfg: DatasetConfig,
    model_cfg: ModelConfig,
    variant: str = "ours",
    use_vlm_head: bool = False,
    llm_model_name: str = "llava-hf/llava-1.5-7b-hf",
) -> nn.Module:
    """根据变体名称构建对应的模型。

    Args:
        dataset_cfg: 数据集配置
        model_cfg: 模型配置
        variant: 模型变体名称
        use_vlm_head: 是否使用 VLM 解释头（论文要求）
        llm_model_name: 预训练 LLM 模型名称

    Returns:
        构建好的 nn.Module

    Raises:
        ValueError: 未知的模型变体
    """
    if variant not in _VARIANT_MAP:
        raise ValueError(
            f"未知的模型变体: {variant}. "
            f"可选: {list(_VARIANT_MAP.keys())}"
        )
    
    model_class = _VARIANT_MAP[variant]
    
    # 只有 "ours" 变体支持 VLM head
    if variant == "ours" and use_vlm_head:
        return model_class(
            dataset_cfg, 
            model_cfg,
            use_vlm_head=True,
            llm_model_name=llm_model_name,
        )
    
    return model_class(dataset_cfg, model_cfg)
