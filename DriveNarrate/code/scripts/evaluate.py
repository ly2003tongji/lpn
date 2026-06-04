"""DriveNarrate++ 评估入口脚本。

加载训练好的 checkpoint，在验证集上运行推理，计算所有评估指标:
ADE, FDE, CR, SSA, ROR, PA.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from drivenarrate.config import ExperimentConfig, load_experiment_config
from drivenarrate.data.datasets import collate_scene_batches
from drivenarrate.data.explanation_generator import SimpleTokenizer
from drivenarrate.evaluation.metrics import DriveNarrateEvaluator
from drivenarrate.models.baselines import build_model
from drivenarrate.training import resolve_device

# agent one-hot 编码对应的类别列表（与 nuscenes_extractor.py 一致）
_AGENT_CATEGORIES = [
    "car", "truck", "bus", "trailer", "construction_vehicle",
    "pedestrian", "motorcycle", "bicycle", "barrier", "traffic_cone",
]


class EvalDataset(Dataset):
    """评估用数据集，保留全部缓存字段（含元数据）。"""

    def __init__(self, cache_path: str | Path) -> None:
        cache_path = Path(cache_path)
        if not cache_path.exists():
            raise FileNotFoundError(f"缓存文件不存在: {cache_path}")
        self.samples = torch.load(cache_path, weights_only=False)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        return self.samples[index]


def _collate_eval(
    samples: list[dict], pad_token_id: int = 0
) -> tuple:
    """评估用 collate：构建 SceneBatch + 收集字符串元数据。"""
    from drivenarrate.data.schema import SceneBatch

    batch = collate_scene_batches(samples, pad_token_id=pad_token_id)
    metadata = [
        {
            "explanation_text": s.get("explanation_text", ""),
            "key_agent_category": s.get("key_agent_category", ""),
        }
        for s in samples
    ]
    return batch, metadata


def _decode_agent_categories(
    agent_features: torch.Tensor, agent_mask: torch.Tensor
) -> list[str]:
    """从 agent_features 的 one-hot 编码还原类别名称。

    agent_features[:, 8:18] 为 10-dim category one-hot.
    """
    categories: list[str] = []
    num_agents = int(agent_mask.sum().item())
    for i in range(num_agents):
        one_hot = agent_features[i, 8:18]
        cat_idx = int(one_hot.argmax().item())
        if one_hot[cat_idx] > 0.5:
            categories.append(_AGENT_CATEGORIES[cat_idx])
        else:
            categories.append("")
    return categories


def evaluate_checkpoint(
    checkpoint_path: str,
    config: ExperimentConfig,
    device: torch.device,
) -> tuple[dict[str, float], str]:
    """加载 checkpoint 并在验证集上评估全部指标。

    Returns:
        (metrics_dict, summary_string)
    """
    # 1. 加载模型
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    variant = config.training.model_variant
    model = build_model(config.dataset, config.model, variant).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    # 2. 准备数据
    val_path = config.dataset.val_path
    if val_path is None:
        raise ValueError("config.dataset.val_path 未设置，无法评估。")

    dataset = EvalDataset(val_path)
    pad_token_id = config.dataset.pad_token_id
    loader = DataLoader(
        dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda samples: _collate_eval(samples, pad_token_id),
    )

    # 3. 初始化评估器
    tokenizer = SimpleTokenizer()
    evaluator = DriveNarrateEvaluator(tokenizer)

    # 4. 推理 + 逐样本评估
    total_samples = 0
    bos_id = config.dataset.bos_token_id
    eos_id = config.dataset.eos_token_id

    with torch.no_grad():
        for batch_idx, (batch, metadata) in enumerate(loader):
            batch = batch.to(device)

            # 统一推理接口: trajectory + greedy tokens + bottleneck
            trajectory, generated_tokens, bottleneck = model.predict(
                batch, bos_token_id=bos_id, eos_token_id=eos_id,
            )

            # 逐样本添加到评估器
            bs = batch.batch_size
            max_agent_idx = batch.agent_features.shape[1]  # agent 维度上限

            for i in range(bs):
                pred_traj = trajectory[i].cpu().numpy()
                gt_traj = batch.trajectory_targets[i].cpu().numpy()
                pred_tokens = generated_tokens[i].cpu().tolist()
                gt_text = metadata[i]["explanation_text"]
                gt_key_cat = metadata[i]["key_agent_category"]

                # 还原 agent 类别
                agent_cats = _decode_agent_categories(
                    batch.agent_features[i], batch.agent_mask[i]
                )

                # bottleneck 选中的节点索引 → 转换为 agent-only 索引
                # selected_indices: [ego(0), topk_1, topk_2, ...]
                # agent 在全局 token 中索引为 1..max_agent_idx
                sel_indices = bottleneck.selected_indices[i].cpu().tolist()
                agent_sel = [
                    idx - 1
                    for idx in sel_indices
                    if 0 < idx <= max_agent_idx
                ]

                evaluator.add_sample(
                    pred_trajectory=pred_traj,
                    gt_trajectory=gt_traj,
                    pred_explanation_tokens=pred_tokens,
                    gt_explanation_text=gt_text,
                    gt_key_agent_category=gt_key_cat,
                    bottleneck_agent_indices=agent_sel,
                    agent_categories=agent_cats,
                )

            total_samples += bs
            if (batch_idx + 1) % 10 == 0:
                print(f"  已处理 {total_samples} 个样本...")

    print(f"  评估完成，共 {total_samples} 个样本")
    return evaluator.compute(), evaluator.summary_string()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate DriveNarrate++ model on validation set."
    )
    parser.add_argument(
        "--config", type=str, required=True,
        help="实验配置 JSON 文件路径",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Checkpoint 路径。默认使用 <output_dir>/best.pt",
    )
    args = parser.parse_args()

    config = load_experiment_config(args.config)
    device = resolve_device(config.training.device)

    ckpt_path = args.checkpoint or str(
        Path(config.training.output_dir) / "best.pt"
    )

    print(f"Checkpoint: {ckpt_path}")
    print(f"Val data:   {config.dataset.val_path}")
    print(f"Device:     {device}")
    print()

    metrics, summary = evaluate_checkpoint(ckpt_path, config, device)

    print()
    print("=" * 50)
    print("  DriveNarrate++ Evaluation Results")
    print("=" * 50)
    print(summary)
    print("=" * 50)


if __name__ == "__main__":
    main()
