"""Subgraph Dropout 敏感性分析。

论文 Figure 5: 在推理时逐步增大场景 agent 节点的 dropout 比例，
观察 ADE 和 CR 的变化趋势，验证 Decision-Critical Subgraph 的有效性。

策略: 在编码器输入级别掩蔽 agent 节点（而非 bottleneck 输出级别），
这样被掩蔽节点的信息无法通过 graph transformer 传播到 ego token。
先用原始输入获取 bottleneck 重要性排序，再按排序逐步掩蔽 agent 输入，
每次重新编码 → 选择 → 预测，计算 ADE 和 CR。
"""

from __future__ import annotations

import copy
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

# 确保可以导入项目模块
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from drivenarrate.data.explanation_generator import SimpleTokenizer
from drivenarrate.data.schema import SceneBatch
from drivenarrate.evaluation.metrics import (
    _extract_lateral_from_text,
    _extract_lateral_from_trajectory,
    _extract_longitudinal_from_text,
    _extract_longitudinal_from_trajectory,
    _check_lateral_contradiction,
    _check_longitudinal_contradiction,
)


@dataclass
class DropoutStepResult:
    """单个 dropout 比例下的聚合结果。"""

    dropout_ratio: float      # 掩蔽比例 [0, 1]
    num_dropped: int           # 掩蔽的节点数
    ade: float = 0.0
    fde: float = 0.0
    cr: float = 0.0            # 矛盾率 (%)
    cr_lon: float = 0.0
    cr_lat: float = 0.0
    num_samples: int = 0


def _get_importance_order(
    model: nn.Module, batch: SceneBatch, device: torch.device,
) -> torch.Tensor:
    """获取 agent 节点按 bottleneck 重要性从高到低的排序索引。

    Returns:
        sorted_agent_indices: (B, N_agents) 按重要性降序排列的 agent 索引
    """
    encoded, _, valid_mask = model.encode_scene(batch)
    bottleneck = model.selector(encoded, valid_mask)
    # bottleneck.scores: (B, N_total) 其中 index 0 = ego, 1..N_agents = agents
    n_agents = batch.agent_features.shape[1]
    agent_scores = bottleneck.scores[:, 1:1 + n_agents]  # (B, N_agents)
    # 对无效 agent 打最低分
    agent_scores = agent_scores.masked_fill(~batch.agent_mask, -1e9)
    sorted_indices = torch.argsort(agent_scores, dim=1, descending=True)
    return sorted_indices


def _mask_agents_in_batch(
    batch: SceneBatch,
    agent_indices_to_mask: torch.Tensor,
    num_drop: int,
) -> SceneBatch:
    """在输入级别掩蔽指定的 agent 节点。

    将被掩蔽 agent 的特征置零，agent_mask 设为 False。

    Args:
        batch: 原始 batch
        agent_indices_to_mask: (B, N_agents) 按重要性排序的 agent 索引
        num_drop: 要掩蔽的 agent 数量

    Returns:
        修改后的 SceneBatch（新对象，不修改原 batch）
    """
    new_agent_features = batch.agent_features.clone()
    new_agent_mask = batch.agent_mask.clone()
    bs = new_agent_features.shape[0]

    for b in range(bs):
        n_valid = int(new_agent_mask[b].sum().item())
        actual_drop = min(num_drop, n_valid)
        for d in range(actual_drop):
            idx = agent_indices_to_mask[b, d].item()
            new_agent_features[b, idx] = 0.0
            new_agent_mask[b, idx] = False

    return SceneBatch(
        ego_features=batch.ego_features,
        ego_positions=batch.ego_positions,
        agent_features=new_agent_features,
        agent_positions=batch.agent_positions,
        agent_mask=new_agent_mask,
        map_features=batch.map_features,
        map_positions=batch.map_positions,
        map_mask=batch.map_mask,
        trajectory_targets=batch.trajectory_targets,
        explanation_tokens=batch.explanation_tokens,
    )


def run_subgraph_dropout(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    tokenizer: SimpleTokenizer,
    bos_token_id: int,
    eos_token_id: int,
    num_steps: int = 8,
    max_samples: int = 500,
) -> List[DropoutStepResult]:
    """执行 subgraph dropout 分析（编码器输入级别掩蔽）。

    Args:
        model: 已加载的模型
        loader: 验证集 DataLoader
        device: 计算设备
        tokenizer: 解释 tokenizer
        bos_token_id: BOS token id
        eos_token_id: EOS token id
        num_steps: dropout 比例步数
        max_samples: 最多评估的样本数

    Returns:
        各 dropout 比例下的结果列表
    """
    model.eval()

    # 确定最大可 drop 的 agent 数量
    sample_batch = next(iter(loader))
    if isinstance(sample_batch, tuple):
        sample_batch = sample_batch[0]
    sample_batch = sample_batch.to(device)
    max_agents = sample_batch.agent_features.shape[1]

    # 定义 dropout 步骤（按 agent 数量比例）
    drop_counts = sorted(set(
        [int(round(max_agents * i / num_steps)) for i in range(num_steps + 1)]
    ))

    # 初始化结果容器
    step_results: Dict[int, Dict] = {}
    for dc in drop_counts:
        step_results[dc] = {
            "ade_sum": 0.0, "fde_sum": 0.0,
            "cr_lon_count": 0, "cr_lat_count": 0,
            "count": 0,
        }

    # 逐 batch 处理
    total_processed = 0
    with torch.no_grad():
        for batch in loader:
            if isinstance(batch, tuple):
                batch = batch[0]
            batch = batch.to(device)

            if batch.trajectory_targets is None:
                continue

            bs = batch.ego_features.shape[0]

            # 用原始输入获取 agent 重要性排序
            importance_order = _get_importance_order(model, batch, device)

            for num_drop in drop_counts:
                if num_drop == 0:
                    # 无 dropout，直接用原始 batch
                    masked_batch = batch
                else:
                    # 在输入级别掩蔽 agent
                    masked_batch = _mask_agents_in_batch(
                        batch, importance_order, num_drop
                    )

                # 完整前向：编码 → bottleneck → predict
                trajectory, gen_tokens, _ = model.predict(
                    masked_batch,
                    bos_token_id=bos_token_id,
                    eos_token_id=eos_token_id,
                )

                # 逐样本计算指标
                for i in range(bs):
                    pred_traj = trajectory[i].cpu().numpy()
                    gt_traj = batch.trajectory_targets[i].cpu().numpy()
                    pred_tok = gen_tokens[i].cpu().tolist()
                    pred_text = tokenizer.decode(pred_tok)

                    # ADE / FDE
                    diff = pred_traj - gt_traj
                    ade = float(np.mean(np.linalg.norm(diff, axis=-1)))
                    fde = float(np.linalg.norm(diff[-1]))

                    # CR
                    traj_lon = _extract_longitudinal_from_trajectory(pred_traj)
                    traj_lat = _extract_lateral_from_trajectory(pred_traj)
                    text_lon = _extract_longitudinal_from_text(pred_text)
                    text_lat = _extract_lateral_from_text(pred_text)
                    cr_lon = _check_longitudinal_contradiction(traj_lon, text_lon)
                    cr_lat = _check_lateral_contradiction(traj_lat, text_lat)

                    acc = step_results[num_drop]
                    acc["ade_sum"] += ade
                    acc["fde_sum"] += fde
                    acc["cr_lon_count"] += int(cr_lon)
                    acc["cr_lat_count"] += int(cr_lat)
                    acc["count"] += 1

            total_processed += bs
            if total_processed >= max_samples:
                break

    # 汇总
    results: List[DropoutStepResult] = []
    for dc in drop_counts:
        acc = step_results[dc]
        n = max(acc["count"], 1)
        ratio = dc / max(max_agents, 1)
        results.append(DropoutStepResult(
            dropout_ratio=ratio,
            num_dropped=dc,
            ade=acc["ade_sum"] / n,
            fde=acc["fde_sum"] / n,
            cr=100.0 * (acc["cr_lon_count"] + acc["cr_lat_count"]) / (2 * n),
            cr_lon=100.0 * acc["cr_lon_count"] / n,
            cr_lat=100.0 * acc["cr_lat_count"] / n,
            num_samples=acc["count"],
        ))

    return results


def format_dropout_results(results: List[DropoutStepResult]) -> str:
    """格式化 dropout 分析结果为表格字符串。"""
    lines = [
        f"{'Ratio':>8s}  {'Dropped':>7s}  {'ADE':>8s}  {'FDE':>8s}  "
        f"{'CR%':>6s}  {'CR_lon%':>7s}  {'CR_lat%':>7s}  {'N':>5s}",
        "-" * 68,
    ]
    for r in results:
        lines.append(
            f"{r.dropout_ratio:8.1%}  {r.num_dropped:7d}  {r.ade:8.4f}  "
            f"{r.fde:8.4f}  {r.cr:6.1f}  {r.cr_lon:7.1f}  {r.cr_lat:7.1f}  "
            f"{r.num_samples:5d}"
        )
    return "\n".join(lines)
