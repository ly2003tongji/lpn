from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
from torch.cuda.amp import GradScaler
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from drivenarrate.config import load_experiment_config
from drivenarrate.data.datasets import build_dataloaders
from drivenarrate.models.baselines import build_model
from drivenarrate.training import (
    ensure_output_dir,
    evaluate,
    make_optimizer,
    make_scheduler,
    resolve_device,
    set_seed,
    train_one_epoch,
    update_gumbel_temperature,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the DriveNarrate++ Lite scaffold.")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment config JSON.")
    parser.add_argument(
        "--variant", type=str, default=None,
        help="模型变体: ours, parallel, shared_latent, static_slot, full_context. "
             "默认使用 config 中的 model_variant 字段.",
    )
    parser.add_argument(
        "--use-vlm", action="store_true",
        help="使用预训练 VLM 作为解释头（需要 transformers 库）.",
    )
    parser.add_argument(
        "--llm-model", type=str, default="llava-hf/llava-1.5-7b-hf",
        help="预训练 LLM 模型名称或路径.",
    )
    args = parser.parse_args()

    config = load_experiment_config(args.config)

    # 命令行 --variant 优先于 config 中的设置
    if args.variant is not None:
        config.training.model_variant = args.variant

    variant = config.training.model_variant
    set_seed(config.training.seed)
    device = resolve_device(config.training.device)

    train_loader, val_loader = build_dataloaders(config)
    model = build_model(
        config.dataset, 
        config.model, 
        variant,
        use_vlm_head=args.use_vlm,
        llm_model_name=args.llm_model,
    ).to(device)
    optimizer = make_optimizer(model, config)
    output_dir = ensure_output_dir(config.training.output_dir)

    # LR scheduler
    scheduler = make_scheduler(optimizer, config, steps_per_epoch=len(train_loader))

    # AMP
    scaler = GradScaler() if config.training.use_amp else None

    print(f"Model variant: {variant}")
    print(f"Training on device: {device}")
    print(f"Output directory: {output_dir}")
    print(f"LR scheduler: {config.training.lr_scheduler}")
    print(f"AMP: {'enabled' if scaler else 'disabled'}")
    print(f"Gumbel anneal: {config.training.gumbel_anneal}")

    best_val = float("inf")
    for epoch in range(1, config.training.num_epochs + 1):
        # Gumbel 温度退火
        if config.training.gumbel_anneal:
            temp = update_gumbel_temperature(
                model, epoch, config.training.num_epochs,
                initial_temp=config.model.gumbel_temperature,
                min_temp=config.training.gumbel_min_temp,
            )
        else:
            temp = config.model.gumbel_temperature

        train_metrics = train_one_epoch(
            model, train_loader, optimizer, device, config,
            scheduler=scheduler, scaler=scaler,
        )
        val_metrics = evaluate(model, val_loader, device, config)

        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"[Epoch {epoch:02d}] "
            f"lr={lr_now:.2e} temp={temp:.3f} "
            f"train={train_metrics['total']:.4f} "
            f"val={val_metrics['total']:.4f} "
            f"(traj={val_metrics['traj']:.4f} "
            f"exp={val_metrics['exp']:.4f} "
            f"sp={val_metrics['sparse']:.4f} "
            f"cf={val_metrics['cf']:.4f})"
        )

        if val_metrics["total"] < best_val:
            best_val = val_metrics["total"]
            checkpoint_path = output_dir / "best.pt"
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": config,
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                },
                checkpoint_path,
            )
            print(f"  -> Saved best checkpoint ({checkpoint_path})")


if __name__ == "__main__":
    main()
