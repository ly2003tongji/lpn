"""DriveNarrate++ 干预分析。

实现论文中的 Intervention Analysis 实验:
在推理时系统性地掩蔽 bottleneck 中的 agent 节点，
测量轨迹偏移 (ΔTrajectory) 和解释变化 (ΔExplanation)，
验证 Decision-Critical Subgraph 的因果有效性。

核心指标:
- ΔTrajectory: 干预前后轨迹 L2 距离
- ΔExplanation: 干预前后解释 cosine 相似度
- Coherence: ΔTraj 和 ΔExp 之间的相关性（Pearson r）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

from drivenarrate.data.schema import SceneBatch
from drivenarrate.models.bottleneck import BottleneckSelection


@dataclass
class InterventionResult:
    """单次干预的结果。"""

    sample_id: int
    removed_node_idx: int          # bottleneck 内的局部索引
    removed_global_idx: int        # 全局 token 索引
    delta_trajectory: float        # L2 距离
    delta_explanation: float       # 1 - cosine similarity
    node_importance_score: float   # bottleneck 选择分数


@dataclass
class InterventionSummary:
    """干预分析汇总。"""

    mean_delta_traj: float = 0.0
    mean_delta_exp: float = 0.0
    pearson_r: float = 0.0         # ΔTraj 与 ΔExp 相关系数
    top_k_sensitivity: float = 0.0  # 高分节点被移除时的平均影响
    low_k_sensitivity: float = 0.0  # 低分节点被移除时的平均影响
    num_interventions: int = 0


class InterventionAnalyzer:
    """逐节点干预分析器。

    对 bottleneck 选中的每个非 ego 节点进行掩蔽，
    比较掩蔽前后的轨迹和解释变化。
    """

    def __init__(self) -> None:
        self.results: List[InterventionResult] = []

    def reset(self) -> None:
        self.results = []

    @torch.no_grad()
    def analyze_sample(
        self,
        model: nn.Module,
        batch: SceneBatch,
        sample_idx: int,
        bos_token_id: int,
        eos_token_id: int,
    ) -> List[InterventionResult]:
        """对单个样本做逐节点干预分析。

        Args:
            model: 已加载的模型
            batch: 包含单个样本的 SceneBatch（batch_size=1）
            sample_idx: 样本全局 ID
            bos_token_id: 开始 token
            eos_token_id: 结束 token

        Returns:
            该样本所有干预结果
        """
        model.eval()

        # 1. 获取原始（无干预）输出
        encoded, _, valid_mask = model.encode_scene(batch)

        if hasattr(model, "selector"):
            bottleneck = model.selector(encoded, valid_mask)
        else:
            # 对无 selector 的模型，直接用全部 token
            return []

        orig_traj, _ = model.trajectory_head(
            bottleneck.selected_tokens,
            bottleneck.selected_valid_mask,
        )
        # 获取解释隐状态（用 teacher forcing）
        if batch.explanation_tokens is not None:
            orig_exp = model.explanation_head(
                bottleneck.selected_tokens,
                bottleneck.selected_valid_mask,
                batch.explanation_tokens,
            )
            orig_exp_state = orig_exp["state"]  # (1, D)
        else:
            return []

        # 2. 逐个掩蔽非 ego 节点
        num_selected = bottleneck.selected_tokens.shape[1]
        sample_results: List[InterventionResult] = []

        for node_idx in range(1, num_selected):
            # 跳过无效节点
            if not bottleneck.selected_valid_mask[0, node_idx]:
                continue

            # 掩蔽该节点
            masked_tokens = bottleneck.selected_tokens.clone()
            masked_mask = bottleneck.selected_valid_mask.clone()
            masked_tokens[0, node_idx] = 0.0
            masked_mask[0, node_idx] = False

            # 干预后的轨迹
            int_traj, _ = model.trajectory_head(masked_tokens, masked_mask)

            # 干预后的解释隐状态
            int_exp = model.explanation_head(
                masked_tokens, masked_mask, batch.explanation_tokens,
            )
            int_exp_state = int_exp["state"]

            # 计算差异
            delta_traj = float(
                torch.norm(orig_traj - int_traj).item()
            )
            cos_sim = float(
                torch.nn.functional.cosine_similarity(
                    orig_exp_state, int_exp_state, dim=-1
                ).item()
            )
            delta_exp = 1.0 - cos_sim

            # 获取该节点的重要性分数
            global_idx = int(bottleneck.selected_indices[0, node_idx].item())
            importance = float(bottleneck.scores[0, global_idx].item()) \
                if global_idx < bottleneck.scores.shape[1] else 0.0

            result = InterventionResult(
                sample_id=sample_idx,
                removed_node_idx=node_idx,
                removed_global_idx=global_idx,
                delta_trajectory=delta_traj,
                delta_explanation=delta_exp,
                node_importance_score=importance,
            )
            sample_results.append(result)

        self.results.extend(sample_results)
        return sample_results

    def compute_summary(self) -> InterventionSummary:
        """汇总所有干预结果。"""
        if not self.results:
            return InterventionSummary()

        delta_trajs = np.array([r.delta_trajectory for r in self.results])
        delta_exps = np.array([r.delta_explanation for r in self.results])
        scores = np.array([r.node_importance_score for r in self.results])

        # Pearson 相关系数
        if len(delta_trajs) > 2 and np.std(delta_trajs) > 1e-8 and np.std(delta_exps) > 1e-8:
            pearson_r = float(np.corrcoef(delta_trajs, delta_exps)[0, 1])
        else:
            pearson_r = 0.0

        # 按分数排序，计算 top-k 和 bottom-k 敏感度
        sorted_idx = np.argsort(scores)
        k = max(len(sorted_idx) // 4, 1)

        top_k_idx = sorted_idx[-k:]     # 高分节点
        low_k_idx = sorted_idx[:k]      # 低分节点

        top_sensitivity = float(np.mean(delta_trajs[top_k_idx] + delta_exps[top_k_idx]))
        low_sensitivity = float(np.mean(delta_trajs[low_k_idx] + delta_exps[low_k_idx]))

        return InterventionSummary(
            mean_delta_traj=float(np.mean(delta_trajs)),
            mean_delta_exp=float(np.mean(delta_exps)),
            pearson_r=pearson_r,
            top_k_sensitivity=top_sensitivity,
            low_k_sensitivity=low_sensitivity,
            num_interventions=len(self.results),
        )

    def summary_string(self) -> str:
        """生成格式化摘要。"""
        s = self.compute_summary()
        if s.num_interventions == 0:
            return "No interventions performed."
        lines = [
            f"Interventions:     {s.num_interventions}",
            f"Mean ΔTrajectory:  {s.mean_delta_traj:.4f}",
            f"Mean ΔExplanation: {s.mean_delta_exp:.4f}",
            f"Pearson r(ΔT,ΔE): {s.pearson_r:.4f}",
            f"Top-K sensitivity: {s.top_k_sensitivity:.4f}",
            f"Low-K sensitivity: {s.low_k_sensitivity:.4f}",
            f"Ratio (top/low):   {s.top_k_sensitivity / max(s.low_k_sensitivity, 1e-8):.2f}x",
        ]
        return "\n".join(lines)
