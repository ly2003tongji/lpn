"""DriveNarrate++ 训练工具。

包含:
- 基础训练/评估循环
- Cosine LR scheduler + warmup
- AMP 混合精度训练
- Gumbel 温度退火
- DDP 分布式训练辅助
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Optional

import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from drivenarrate.config import ExperimentConfig
from drivenarrate.data.schema import SceneBatch
from drivenarrate.losses import compute_drivenarrate_losses


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


def make_optimizer(
    model: torch.nn.Module, config: ExperimentConfig
) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )


# ---------- LR Scheduler ----------


def make_scheduler(
    optimizer: torch.optim.Optimizer,
    config: ExperimentConfig,
    steps_per_epoch: int,
) -> Optional[torch.optim.lr_scheduler.LRScheduler]:
    """构建学习率调度器。

    Args:
        optimizer: 优化器
        config: 实验配置
        steps_per_epoch: 每 epoch 的训练步数

    Returns:
        调度器对象，或 None（如果不使用调度器）
    """
    if config.training.lr_scheduler == "none":
        return None

    total_steps = steps_per_epoch * config.training.num_epochs
    warmup_steps = config.training.warmup_steps

    if config.training.lr_scheduler == "cosine":
        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return step / max(warmup_steps, 1)
            progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    raise ValueError(f"未知的调度器类型: {config.training.lr_scheduler}")


# ---------- Gumbel 温度退火 ----------


def update_gumbel_temperature(
    model: torch.nn.Module,
    epoch: int,
    num_epochs: int,
    initial_temp: float = 1.0,
    min_temp: float = 0.1,
) -> float:
    """线性退火 Gumbel 温度。

    从 initial_temp 线性递减到 min_temp。

    Args:
        model: 模型（需要有 selector.temperature 属性）
        epoch: 当前 epoch（从 1 开始）
        num_epochs: 总 epoch 数
        initial_temp: 初始温度
        min_temp: 最小温度

    Returns:
        当前温度值
    """
    progress = (epoch - 1) / max(num_epochs - 1, 1)
    temp = initial_temp - progress * (initial_temp - min_temp)
    temp = max(temp, min_temp)

    # 设置模型的 Gumbel 温度
    if hasattr(model, "module"):
        # DDP 包裹的模型
        inner = model.module
    else:
        inner = model

    if hasattr(inner, "selector") and hasattr(inner.selector, "temperature"):
        inner.selector.temperature = temp

    return temp


# ---------- 指标累计 ----------


def _accumulate(metrics: dict[str, float], losses, batch_size: int):
    metrics["total"] += float(losses.total.detach()) * batch_size
    metrics["traj"] += float(losses.trajectory.detach()) * batch_size
    metrics["exp"] += float(losses.explanation.detach()) * batch_size
    metrics["sparse"] += float(losses.sparsity.detach()) * batch_size
    metrics["cf"] += float(losses.counterfactual.detach()) * batch_size
    metrics["count"] += batch_size


def _finalize(metrics: dict[str, float]) -> dict[str, float]:
    denom = max(metrics["count"], 1.0)
    return {
        "total": metrics["total"] / denom,
        "traj": metrics["traj"] / denom,
        "exp": metrics["exp"] / denom,
        "sparse": metrics["sparse"] / denom,
        "cf": metrics["cf"] / denom,
    }


# ---------- 训练 / 评估循环 ----------


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    config: ExperimentConfig,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    scaler: Optional[GradScaler] = None,
) -> dict[str, float]:
    """单 epoch 训练循环。

    Args:
        model: 模型
        loader: 训练数据加载器
        optimizer: 优化器
        device: 计算设备
        config: 实验配置
        scheduler: 学习率调度器（可选）
        scaler: AMP GradScaler（可选）
    """
    model.train()
    metrics = defaultdict(float)
    use_amp = scaler is not None

    for step, batch in enumerate(loader, start=1):
        batch = batch.to(device)
        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=use_amp):
            outputs = model(batch, run_counterfactual=True)
            losses = compute_drivenarrate_losses(outputs, batch, config)

        if use_amp:
            scaler.scale(losses.total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.training.grad_clip_norm
            )
            scaler.step(optimizer)
            scaler.update()
        else:
            losses.total.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.training.grad_clip_norm
            )
            optimizer.step()

        if scheduler is not None:
            scheduler.step()

        _accumulate(metrics, losses, batch.batch_size)

    return _finalize(metrics)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    config: ExperimentConfig,
) -> dict[str, float]:
    model.eval()
    metrics = defaultdict(float)
    for batch in loader:
        batch = batch.to(device)
        outputs = model(batch, run_counterfactual=True)
        losses = compute_drivenarrate_losses(outputs, batch, config)
        _accumulate(metrics, losses, batch.batch_size)
    return _finalize(metrics)


def ensure_output_dir(path: str | Path) -> Path:
    output_dir = Path(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


# ---------- DDP 辅助 ----------


def setup_ddp(rank: int, world_size: int) -> None:
    """初始化分布式训练进程组。"""
    import os
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "29500")
    torch.distributed.init_process_group(
        backend="nccl", rank=rank, world_size=world_size
    )
    torch.cuda.set_device(rank)


def cleanup_ddp() -> None:
    """销毁分布式训练进程组。"""
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def is_main_process() -> bool:
    """判断当前进程是否为主进程。"""
    if not torch.distributed.is_initialized():
        return True
    return torch.distributed.get_rank() == 0
