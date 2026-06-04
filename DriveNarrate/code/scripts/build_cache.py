"""构建 DriveNarrate 训练数据缓存。

从 nuScenes pkl 文件提取 ego/agent/map 特征和解释标注，
保存为 .pt 缓存文件供训练使用。

用法:
    python3 scripts/build_cache.py \
        --pkl /path/to/nuscenes_infos_train_sweep_ego.pkl \
        --map-dir /path/to/maps/expansion/ \
        --meta-dir /path/to/v1.0-trainval/ \
        --output data_cache/nuscenes/train.pt

    # 快速测试（仅 100 样本）
    python3 scripts/build_cache.py \
        --pkl /path/to/nuscenes_infos_val_mini_sweep.pkl \
        --map-dir /path/to/maps/expansion/ \
        --meta-dir /path/to/v1.0-trainval/ \
        --output data_cache/nuscenes_mini/val.pt \
        --limit 100
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from drivenarrate.data.nuscenes_extractor import extract_nuscenes_cache


def main() -> None:
    parser = argparse.ArgumentParser(
        description="从 nuScenes pkl 构建 DriveNarrate 训练数据缓存"
    )
    parser.add_argument(
        "--pkl", required=True,
        help="nuscenes_infos_*_sweep_ego.pkl 文件路径",
    )
    parser.add_argument(
        "--map-dir", required=True,
        help="maps/expansion/ 目录路径",
    )
    parser.add_argument(
        "--meta-dir", required=True,
        help="v1.0-trainval/ 目录路径（含 log.json, scene.json）",
    )
    parser.add_argument(
        "--output", required=True,
        help="输出 .pt 文件路径",
    )
    parser.add_argument(
        "--max-agents", type=int, default=20,
        help="每帧最大 agent 数 (默认 20)",
    )
    parser.add_argument(
        "--max-maps", type=int, default=30,
        help="每帧最大 map token 数 (默认 30)",
    )
    parser.add_argument(
        "--horizon", type=int, default=6,
        help="未来轨迹步数 (默认 6，即 3 秒)",
    )
    parser.add_argument(
        "--exp-length", type=int, default=16,
        help="解释 token 序列最大长度 (默认 16)",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="限制处理样本数（用于快速调试）",
    )
    args = parser.parse_args()

    # 验证输入
    if not Path(args.pkl).exists():
        print(f"错误: pkl 文件不存在: {args.pkl}")
        sys.exit(1)
    if not Path(args.map_dir).exists():
        print(f"错误: map 目录不存在: {args.map_dir}")
        sys.exit(1)
    if not Path(args.meta_dir).exists():
        print(f"错误: meta 目录不存在: {args.meta_dir}")
        sys.exit(1)

    num_samples = extract_nuscenes_cache(
        pkl_path=args.pkl,
        map_expansion_dir=args.map_dir,
        meta_dir=args.meta_dir,
        output_path=args.output,
        max_agents=args.max_agents,
        max_maps=args.max_maps,
        trajectory_horizon=args.horizon,
        explanation_max_length=args.exp_length,
        limit=args.limit,
    )
    print(f"\n构建完成: {num_samples} 样本 → {args.output}")


if __name__ == "__main__":
    main()
