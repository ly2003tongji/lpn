"""DriveNarrate++ DDP 多卡训练入口。

用法:
    # 单机 4 卡
    torchrun --nproc_per_node=4 scripts/train_ddp.py --config configs/full_ours.json

    # 单机 2 卡
    torchrun --nproc_per_node=2 scripts/train_ddp.py --config configs/full_ours.json
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from torch.cuda.amp import GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from drivenarrate.config import load_experiment_config
from drivenarrate.data.datasets import NuScenesSceneDataset, collate_scene_batches
from drivenarrate.models.baselines import build_model
from drivenarrate.training import (
    ensure_output_dir,
    evaluate,
    make_optimizer,
    make_scheduler,
    set_seed,
    train_one_epoch,
    update_gumbel_temperature,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="DriveNarrate++ DDP Training")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--variant", type=str, default=None)
    args = parser.parse_args()

    # DDP 初始化
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    is_main = local_rank == 0

    config = load_experiment_config(args.config)
    if args.variant is not None:
        config.training.model_variant = args.variant
    variant = config.training.model_variant

    set_seed(config.training.seed + local_rank)

    # 数据加载（分布式采样器）
    train_dataset = NuScenesSceneDataset(config.dataset.train_path)
    val_dataset = NuScenesSceneDataset(config.dataset.val_path)

    train_sampler = DistributedSampler(
        train_dataset, num_replicas=world_size, rank=local_rank, shuffle=True
    )
    val_sampler = DistributedSampler(
        val_dataset, num_replicas=world_size, rank=local_rank, shuffle=False
    )

    pad_id = config.dataset.pad_token_id
    collate = lambda s: collate_scene_batches(s, pad_token_id=pad_id)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        sampler=train_sampler,
        num_workers=config.training.num_workers,
        collate_fn=collate,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        sampler=val_sampler,
        num_workers=config.training.num_workers,
        collate_fn=collate,
        pin_memory=True,
    )

    # 模型 + DDP
    model = build_model(config.dataset, config.model, variant).to(device)
    model = DDP(model, device_ids=[local_rank])

    optimizer = make_optimizer(model, config)
    scheduler = make_scheduler(optimizer, config, steps_per_epoch=len(train_loader))
    scaler = GradScaler() if config.training.use_amp else None
    output_dir = ensure_output_dir(config.training.output_dir)

    if is_main:
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"Variant:     {variant}")
        print(f"World size:  {world_size}")
        print(f"Batch/GPU:   {config.training.batch_size}")
        print(f"Total batch: {config.training.batch_size * world_size}")
        print(f"Parameters:  {n_params:.2f}M")
        print(f"Train:       {len(train_dataset)} samples")
        print(f"Val:         {len(val_dataset)} samples")
        print(f"Output:      {output_dir}")
        print()

    best_val = float("inf")
    for epoch in range(1, config.training.num_epochs + 1):
        train_sampler.set_epoch(epoch)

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

        if is_main:
            lr_now = optimizer.param_groups[0]["lr"]
            print(
                f"[Epoch {epoch:02d}] "
                f"lr={lr_now:.2e} temp={temp:.3f} "
                f"train={train_metrics['total']:.4f} "
                f"val={val_metrics['total']:.4f} "
                f"(traj={val_metrics['traj']:.4f} "
                f"exp={val_metrics['exp']:.4f})"
            )

            if val_metrics["total"] < best_val:
                best_val = val_metrics["total"]
                checkpoint_path = output_dir / "best.pt"
                torch.save(
                    {
                        "model": model.module.state_dict(),
                        "config": config,
                        "epoch": epoch,
                        "val_metrics": val_metrics,
                    },
                    checkpoint_path,
                )
                print(f"  -> Saved best checkpoint")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
