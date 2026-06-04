"""DriveNarrate++ 评估指标。

包含论文中所有评估指标的实现:
- ADE (Average Displacement Error)
- FDE (Final Displacement Error)
- CR (Contradiction Rate): CR-Longitudinal, CR-Lateral, CR-Composite
- SSA (Structured Semantic Accuracy)
- ROR (Risk Object Recall)
- PA (Pointing Accuracy)
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from drivenarrate.data.explanation_generator import (
    ACCEL_THRESHOLD,
    CATEGORY_TO_WORD,
    LATERAL_THRESHOLD,
    SimpleTokenizer,
)


# ---------- 基础规划指标 ----------


def compute_ade(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """计算 Average Displacement Error。

    Args:
        pred: (B, T, 2) 预测轨迹
        gt: (B, T, 2) GT 轨迹

    Returns:
        所有样本和时间步的平均 L2 距离
    """
    return torch.norm(pred - gt, dim=-1).mean().item()


def compute_fde(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """计算 Final Displacement Error。

    Args:
        pred: (B, T, 2) 预测轨迹
        gt: (B, T, 2) GT 轨迹

    Returns:
        最后一个时间步的平均 L2 距离
    """
    return torch.norm(pred[:, -1] - gt[:, -1], dim=-1).mean().item()


# ---------- CR (Contradiction Rate) ----------


def _extract_longitudinal_from_trajectory(
    trajectory: np.ndarray, dt: float = 0.5
) -> str:
    """从轨迹提取纵向行为标签。"""
    if trajectory.shape[0] < 2:
        return "maintaining"

    displacements = np.diff(trajectory, axis=0)
    speeds = np.linalg.norm(displacements, axis=1) / dt

    if speeds[-1] < 0.5:
        return "stopping"

    if len(speeds) >= 2:
        speed_changes = np.diff(speeds)
        mean_accel = np.mean(speed_changes) / dt
        if mean_accel > ACCEL_THRESHOLD:
            return "accelerating"
        if mean_accel < -ACCEL_THRESHOLD:
            return "decelerating"

    return "maintaining"


def _extract_lateral_from_trajectory(trajectory: np.ndarray) -> str:
    """从轨迹提取横向行为标签。"""
    if trajectory.shape[0] < 2:
        return "straight"

    final_lateral = trajectory[-1, 1]
    if final_lateral > LATERAL_THRESHOLD:
        return "left"
    if final_lateral < -LATERAL_THRESHOLD:
        return "right"
    return "straight"


def _extract_longitudinal_from_text(text: str) -> str:
    """从解释文本提取纵向意图。"""
    text_lower = text.lower()
    if "stopping" in text_lower:
        return "stopping"
    if "decelerating" in text_lower:
        return "decelerating"
    if "accelerating" in text_lower:
        return "accelerating"
    return "maintaining"


def _extract_lateral_from_text(text: str) -> str:
    """从解释文本提取横向意图。"""
    text_lower = text.lower()
    if "turning left" in text_lower or "left" in text_lower.split("turning"):
        return "left"
    if "turning right" in text_lower or "right" in text_lower.split("turning"):
        return "right"
    return "straight"


def _check_longitudinal_contradiction(
    traj_behavior: str, text_intent: str
) -> bool:
    """判定纵向矛盾。

    规则:
    - 轨迹加速但声称减速/停车 → 矛盾
    - 轨迹减速但声称加速 → 矛盾
    - 轨迹停车但声称加速 → 矛盾
    """
    contradictions = {
        ("accelerating", "decelerating"),
        ("accelerating", "stopping"),
        ("decelerating", "accelerating"),
        ("stopping", "accelerating"),
    }
    return (traj_behavior, text_intent) in contradictions


def _check_lateral_contradiction(
    traj_behavior: str, text_intent: str
) -> bool:
    """判定横向矛盾。

    规则:
    - 轨迹向左但声称向右 → 矛盾
    - 轨迹向右但声称向左 → 矛盾
    """
    contradictions = {
        ("left", "right"),
        ("right", "left"),
    }
    return (traj_behavior, text_intent) in contradictions


# ---------- SSA / ROR / PA ----------


def _extract_mentioned_category(text: str) -> str:
    """从解释文本提取提及的物体类别。"""
    text_lower = text.lower()
    # 按词长降序匹配，避免 "traffic cone" 被 "traffic" 先匹配
    for cat_name, cat_word in sorted(
        CATEGORY_TO_WORD.items(), key=lambda x: -len(x[1])
    ):
        if cat_word in text_lower:
            return cat_name
    return ""


# ---------- 聚合评估器 ----------


@dataclass
class SampleResult:
    """单个样本的评估中间结果。"""

    ade: float = 0.0
    fde: float = 0.0
    cr_longitudinal: bool = False
    cr_lateral: bool = False
    cr_composite: bool = False
    ssa_longitudinal: bool = False
    ssa_lateral: bool = False
    ssa_reason: bool = False
    ror_hit: bool = False
    ror_applicable: bool = False
    pa_hit: bool = False
    pa_applicable: bool = False


class DriveNarrateEvaluator:
    """DriveNarrate++ 全指标评估器。

    用法:
        evaluator = DriveNarrateEvaluator(tokenizer)
        for batch in val_loader:
            outputs = model(batch)
            evaluator.add_batch(outputs, batch, ...)
        metrics = evaluator.compute()
    """

    def __init__(self, tokenizer: SimpleTokenizer) -> None:
        self.tokenizer = tokenizer
        self.results: List[SampleResult] = []

    def reset(self) -> None:
        """清空所有累计结果。"""
        self.results = []

    def add_sample(
        self,
        pred_trajectory: np.ndarray,
        gt_trajectory: np.ndarray,
        pred_explanation_tokens: List[int],
        gt_explanation_text: str,
        gt_key_agent_category: str = "",
        bottleneck_agent_indices: Optional[List[int]] = None,
        agent_categories: Optional[List[str]] = None,
    ) -> None:
        """添加单个样本的评估数据。

        Args:
            pred_trajectory: (T, 2) 预测轨迹
            gt_trajectory: (T, 2) GT 轨迹
            pred_explanation_tokens: 预测的 token id 序列
            gt_explanation_text: GT 解释文本
            gt_key_agent_category: GT 中最关键交互对象的类别
            bottleneck_agent_indices: bottleneck 选中的 agent 索引列表
            agent_categories: 所有 agent 的类别列表
        """
        result = SampleResult()

        # 1) ADE / FDE
        diff = pred_trajectory - gt_trajectory
        result.ade = float(np.mean(np.linalg.norm(diff, axis=-1)))
        result.fde = float(np.linalg.norm(diff[-1]))

        # 2) CR - 矛盾率
        # 从预测轨迹提取实际行为
        traj_lon = _extract_longitudinal_from_trajectory(pred_trajectory)
        traj_lat = _extract_lateral_from_trajectory(pred_trajectory)

        # 从预测解释提取声明意图
        pred_text = self.tokenizer.decode(pred_explanation_tokens)
        text_lon = _extract_longitudinal_from_text(pred_text)
        text_lat = _extract_lateral_from_text(pred_text)

        result.cr_longitudinal = _check_longitudinal_contradiction(traj_lon, text_lon)
        result.cr_lateral = _check_lateral_contradiction(traj_lat, text_lat)
        result.cr_composite = result.cr_longitudinal and result.cr_lateral

        # 3) SSA - 结构化语义准确率
        gt_lon = _extract_longitudinal_from_text(gt_explanation_text)
        gt_lat = _extract_lateral_from_text(gt_explanation_text)
        result.ssa_longitudinal = (text_lon == gt_lon)
        result.ssa_lateral = (text_lat == gt_lat)
        # 原因匹配：检查提及的物体类型是否一致
        pred_cat = _extract_mentioned_category(pred_text)
        gt_cat = _extract_mentioned_category(gt_explanation_text)
        result.ssa_reason = (pred_cat == gt_cat)

        # 4) ROR - 风险物体召回
        if gt_key_agent_category:
            result.ror_applicable = True
            result.ror_hit = (pred_cat == gt_key_agent_category)
        else:
            result.ror_applicable = False

        # 5) PA - 指向精度
        if (
            bottleneck_agent_indices is not None
            and agent_categories is not None
            and gt_key_agent_category
        ):
            result.pa_applicable = True
            # 检查 bottleneck 选中的 agent 是否包含关键物体类别
            selected_cats = [
                agent_categories[i]
                for i in bottleneck_agent_indices
                if i < len(agent_categories)
            ]
            result.pa_hit = gt_key_agent_category in selected_cats
        else:
            result.pa_applicable = False

        self.results.append(result)

    def compute(self) -> Dict[str, float]:
        """计算所有指标的聚合值。

        Returns:
            字典，包含: ADE, FDE, CR, CR_lon, CR_lat, CR_comp,
                        SSA, SSA_lon, SSA_lat, SSA_reason,
                        ROR, PA
        """
        n = len(self.results)
        if n == 0:
            return {}

        metrics: Dict[str, float] = {}

        # ADE / FDE
        metrics["ADE"] = np.mean([r.ade for r in self.results])
        metrics["FDE"] = np.mean([r.fde for r in self.results])

        # CR (百分比)
        metrics["CR"] = 100.0 * np.mean(
            [r.cr_longitudinal or r.cr_lateral for r in self.results]
        )
        metrics["CR_lon"] = 100.0 * np.mean(
            [r.cr_longitudinal for r in self.results]
        )
        metrics["CR_lat"] = 100.0 * np.mean(
            [r.cr_lateral for r in self.results]
        )
        metrics["CR_comp"] = 100.0 * np.mean(
            [r.cr_composite for r in self.results]
        )

        # SSA (百分比)
        metrics["SSA"] = 100.0 * np.mean(
            [(r.ssa_longitudinal + r.ssa_lateral + r.ssa_reason) / 3.0
             for r in self.results]
        )
        metrics["SSA_lon"] = 100.0 * np.mean(
            [r.ssa_longitudinal for r in self.results]
        )
        metrics["SSA_lat"] = 100.0 * np.mean(
            [r.ssa_lateral for r in self.results]
        )
        metrics["SSA_reason"] = 100.0 * np.mean(
            [r.ssa_reason for r in self.results]
        )

        # ROR (百分比, 仅计算有关键物体的样本)
        ror_samples = [r for r in self.results if r.ror_applicable]
        if ror_samples:
            metrics["ROR"] = 100.0 * np.mean([r.ror_hit for r in ror_samples])
        else:
            metrics["ROR"] = 0.0

        # PA (百分比, 仅计算有关键物体的样本)
        pa_samples = [r for r in self.results if r.pa_applicable]
        if pa_samples:
            metrics["PA"] = 100.0 * np.mean([r.pa_hit for r in pa_samples])
        else:
            metrics["PA"] = 0.0

        return metrics

    def summary_string(self) -> str:
        """生成格式化的指标摘要字符串。"""
        m = self.compute()
        if not m:
            return "No samples evaluated."
        lines = [
            f"ADE: {m['ADE']:.4f} m",
            f"FDE: {m['FDE']:.4f} m",
            f"CR:  {m['CR']:.1f}% (lon={m['CR_lon']:.1f}%, lat={m['CR_lat']:.1f}%, comp={m['CR_comp']:.1f}%)",
            f"SSA: {m['SSA']:.1f}% (lon={m['SSA_lon']:.1f}%, lat={m['SSA_lat']:.1f}%, reason={m['SSA_reason']:.1f}%)",
            f"ROR: {m['ROR']:.1f}%",
            f"PA:  {m['PA']:.1f}%",
        ]
        return "\n".join(lines)
