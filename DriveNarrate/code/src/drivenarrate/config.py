from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DatasetConfig:
    kind: str = "dummy"
    train_path: str | None = None
    val_path: str | None = None
    num_train_samples: int = 256
    num_val_samples: int = 64
    ego_feature_dim: int = 16
    agent_feature_dim: int = 16
    map_feature_dim: int = 16
    max_agents: int = 12
    max_maps: int = 20
    trajectory_horizon: int = 6
    explanation_length: int = 20
    vocab_size: int = 512
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2


@dataclass
class ModelConfig:
    hidden_dim: int = 256
    num_heads: int = 8
    num_layers: int = 4
    dropout: float = 0.1
    top_k: int = 8
    relation_radius: float = 35.0
    gumbel_temperature: float = 1.0
    max_generation_length: int = 32


@dataclass
class TrainingConfig:
    seed: int = 42
    device: str = "cuda"
    batch_size: int = 8
    num_epochs: int = 5
    learning_rate: float = 2e-4
    weight_decay: float = 0.05
    grad_clip_norm: float = 1.0
    lambda_exp: float = 1.0
    lambda_sparse: float = 0.1
    lambda_cf: float = 0.3
    num_workers: int = 0
    log_every: int = 10
    output_dir: str = "outputs/lite"
    # 分布式训练
    distributed: bool = False
    # 学习率调度
    lr_scheduler: str = "cosine"  # "cosine" | "none"
    warmup_steps: int = 500
    # Gumbel 温度退火
    gumbel_anneal: bool = True
    gumbel_min_temp: float = 0.1
    # 混合精度
    use_amp: bool = False
    # 模型变体
    model_variant: str = "ours"  # "ours" | "parallel" | "shared_latent" | "static_slot" | "full_context"


@dataclass
class ExperimentConfig:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)


def _merge_dataclass(instance, values: dict):
    for key, value in values.items():
        if hasattr(instance, key):
            setattr(instance, key, value)
    return instance


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path)
    payload = json.loads(config_path.read_text())
    config = ExperimentConfig()
    if "dataset" in payload:
        _merge_dataclass(config.dataset, payload["dataset"])
    if "model" in payload:
        _merge_dataclass(config.model, payload["model"])
    if "training" in payload:
        _merge_dataclass(config.training, payload["training"])
    return config
