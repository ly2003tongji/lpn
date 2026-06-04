#!/usr/bin/env python3
"""依次训练 loc_only / mtl_naive / ours 三个 variant，并在训练结束后评估.

使用方法:
    # MVTec AD (默认)
    python tools/train_all_variants.py
    
    # VisA
    python tools/train_all_variants.py --dataset visa
    
    # 自定义配置文件
    python tools/train_all_variants.py --dataset-config configs/dataset_custom.yaml
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.evaluator import evaluate_model
from engine.trainer import run_training


def load_yaml(p: Path) -> dict:
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_and_eval_variant(
    variant: str,
    ds_cfg: dict,
    model_cfg: dict,
    train_cfg: dict,
    dataset_name: str = "mvtec",
) -> dict:
    """训练一个 variant 并评估."""
    print(f"\n{'='*70}")
    print(f"  开始训练: {variant} ({dataset_name})")
    print(f"{'='*70}\n")

    # 修改配置
    mcfg = copy.deepcopy(model_cfg)
    tcfg = copy.deepcopy(train_cfg)
    mcfg["variant"] = variant
    tcfg["checkpoint_dir"] = f"outputs/checkpoints/{dataset_name}/{variant}"

    seed = tcfg.get("seed", 42)
    set_seed(seed)

    # 训练
    run_training(
        dataset_root=ds_cfg["root"],
        model_cfg=mcfg,
        train_cfg=tcfg,
        image_size=int(ds_cfg.get("image_size", 224)),
        categories=ds_cfg.get("categories"),
        dataset_cfg=ds_cfg,
    )

    # 评估
    print(f"\n--- 评估 {variant} ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(tcfg["checkpoint_dir"]) / "latest.pt"
    if not ckpt_path.exists():
        print(f"  WARNING: {ckpt_path} 不存在，跳过评估")
        return {}

    from engine.evaluator import load_model_from_checkpoint
    model = load_model_from_checkpoint(ckpt_path, int(ds_cfg.get("image_size", 224)), device)
    clip_model = model.backbone.clip

    metrics = evaluate_model(
        model=model,
        dataset_root=ds_cfg["root"],
        image_size=int(ds_cfg.get("image_size", 224)),
        categories=ds_cfg.get("categories"),
        batch_size=tcfg.get("batch_size", 64),
        num_workers=tcfg.get("num_workers", 8),
        device=device,
        clip_model=clip_model,
        max_fpr=0.3,
        dataset_cfg=ds_cfg,
    )
    print(f"\n  {variant} 结果:")
    for k, v in metrics.items():
        print(f"    {k}: {v:.4f}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="训练三个 variant 并评估")
    parser.add_argument("--dataset", type=str, default="mvtec",
                        choices=["mvtec", "visa"],
                        help="数据集名称 (mvtec 或 visa)")
    parser.add_argument("--dataset-config", type=str, default=None,
                        help="自定义数据集配置文件路径")
    args = parser.parse_args()
    
    # 加载数据集配置
    if args.dataset_config:
        ds_cfg_path = Path(args.dataset_config)
    elif args.dataset == "visa":
        ds_cfg_path = ROOT / "configs" / "dataset_visa.yaml"
    else:
        ds_cfg_path = ROOT / "configs" / "dataset_mvtec.yaml"
    
    ds_cfg = load_yaml(ds_cfg_path)
    model_cfg = load_yaml(ROOT / "configs" / "model.yaml")
    train_cfg = load_yaml(ROOT / "configs" / "train.yaml")
    
    dataset_name = args.dataset if not args.dataset_config else ds_cfg_path.stem

    variants = ["loc_only", "mtl_naive", "ours"]
    all_results = {}

    for v in variants:
        metrics = train_and_eval_variant(v, ds_cfg, model_cfg, train_cfg, dataset_name)
        all_results[v] = metrics

    # 汇总表格
    print(f"\n{'='*70}")
    print(f"  最终结果汇总 ({dataset_name})")
    print(f"{'='*70}")
    header = f"{'variant':<12} {'img_auroc':>10} {'pix_auroc':>10} {'aupro':>10} {'gs':>10} {'pcs':>10}"
    print(header)
    print("-" * len(header))
    for v in variants:
        m = all_results.get(v, {})
        row = f"{v:<12}"
        for k in ["image_auroc", "pixel_auroc", "aupro", "gs", "pcs"]:
            val = m.get(k, float("nan"))
            row += f" {val:>10.4f}"
        print(row)

    # 保存结果
    out_path = ROOT / "outputs" / f"results_{dataset_name}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n结果已保存到: {out_path}")


if __name__ == "__main__":
    main()
