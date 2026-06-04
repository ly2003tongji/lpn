"""Subgraph Dropout 敏感性分析入口脚本。

论文 Figure 5: 逐步增大 bottleneck 节点 dropout 比例，
观察 ADE 和 CR 的变化趋势。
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
from drivenarrate.data.explanation_generator import SimpleTokenizer
from drivenarrate.evaluation.subgraph_dropout import (
    format_dropout_results,
    run_subgraph_dropout,
)
from drivenarrate.models.baselines import build_model
from drivenarrate.training import resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run subgraph dropout sensitivity analysis."
    )
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--num-steps", type=int, default=8)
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

    # 加载数据
    samples = torch.load(config.dataset.val_path, weights_only=False)
    pad_id = config.dataset.pad_token_id
    loader = DataLoader(
        samples,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=lambda s: collate_scene_batches(s, pad_token_id=pad_id),
    )

    tokenizer = SimpleTokenizer()

    print(f"Checkpoint: {ckpt_path}")
    print(f"Variant:    {variant}")
    print(f"Samples:    {min(len(samples), args.max_samples)}")
    print(f"Steps:      {args.num_steps}")
    print()

    results = run_subgraph_dropout(
        model, loader, device, tokenizer,
        bos_token_id=config.dataset.bos_token_id,
        eos_token_id=config.dataset.eos_token_id,
        num_steps=args.num_steps,
        max_samples=args.max_samples,
    )

    print("=" * 68)
    print("  Subgraph Dropout Sensitivity Analysis")
    print("=" * 68)
    print(format_dropout_results(results))
    print("=" * 68)

    # 保存结果为 JSON
    output_dir = Path(config.training.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    import json
    out_path = output_dir / "dropout_analysis.json"
    with open(out_path, "w") as f:
        json.dump(
            [{"ratio": r.dropout_ratio, "dropped": r.num_dropped,
              "ade": r.ade, "fde": r.fde, "cr": r.cr,
              "cr_lon": r.cr_lon, "cr_lat": r.cr_lat}
             for r in results],
            f, indent=2,
        )
    print(f"\n结果已保存到: {out_path}")


if __name__ == "__main__":
    main()
