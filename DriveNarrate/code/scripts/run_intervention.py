"""DriveNarrate++ 干预分析入口脚本。

加载训练好的模型，对验证集样本逐一执行节点干预分析，
测量 ΔTrajectory 和 ΔExplanation 的相关性，
验证 Decision-Critical Subgraph 的因果有效性。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from drivenarrate.config import load_experiment_config
from drivenarrate.data.datasets import collate_scene_batches
from drivenarrate.evaluation.intervention import InterventionAnalyzer
from drivenarrate.models.baselines import build_model
from drivenarrate.training import resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run intervention analysis on DriveNarrate++ model."
    )
    parser.add_argument(
        "--config", type=str, required=True,
        help="实验配置 JSON 文件路径",
    )
    parser.add_argument(
        "--checkpoint", type=str, default=None,
        help="Checkpoint 路径。默认使用 <output_dir>/best.pt",
    )
    parser.add_argument(
        "--max-samples", type=int, default=100,
        help="最多分析的样本数（默认 100）",
    )
    args = parser.parse_args()

    config = load_experiment_config(args.config)
    device = resolve_device(config.training.device)

    ckpt_path = args.checkpoint or str(
        Path(config.training.output_dir) / "best.pt"
    )

    # 加载模型
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    variant = config.training.model_variant
    model = build_model(config.dataset, config.model, variant).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    print(f"Checkpoint:   {ckpt_path}")
    print(f"Variant:      {variant}")
    print(f"Max samples:  {args.max_samples}")
    print()

    # 加载验证数据
    val_path = config.dataset.val_path
    if val_path is None:
        print("Error: val_path 未设置")
        return

    samples = torch.load(val_path, weights_only=False)
    pad_token_id = config.dataset.pad_token_id
    collate = lambda s: collate_scene_batches(s, pad_token_id=pad_token_id)

    analyzer = InterventionAnalyzer()
    num_to_analyze = min(len(samples), args.max_samples)

    for idx in range(num_to_analyze):
        # 构建单样本 batch
        batch = collate([samples[idx]])
        batch = batch.to(device)

        results = analyzer.analyze_sample(
            model, batch, sample_idx=idx,
            bos_token_id=config.dataset.bos_token_id,
            eos_token_id=config.dataset.eos_token_id,
        )

        if (idx + 1) % 20 == 0:
            print(f"  已分析 {idx + 1}/{num_to_analyze} 个样本 "
                  f"({len(analyzer.results)} 次干预)")

    print(f"\n分析完成: {num_to_analyze} 个样本, "
          f"{len(analyzer.results)} 次干预")
    print()
    print("=" * 50)
    print("  Intervention Analysis Results")
    print("=" * 50)
    print(analyzer.summary_string())
    print("=" * 50)

    # 保存结果到 JSON
    import json
    output_dir = Path(config.training.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "intervention_results.json"
    results_data = [
        {
            "sample_idx": r.sample_id,
            "node_idx": r.removed_node_idx,
            "delta_trajectory": r.delta_trajectory,
            "delta_explanation": r.delta_explanation,
            "node_importance_score": r.node_importance_score,
        }
        for r in analyzer.results
    ]
    with open(json_path, "w") as f:
        json.dump(results_data, f, indent=2)
    print(f"\n结果已保存到: {json_path}")


if __name__ == "__main__":
    main()
