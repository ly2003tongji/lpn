#!/usr/bin/env python3
"""从 BrachioLab/mvtec-ad (HuggingFace) 下载缺失的 MVTec AD 类别并转换为标准目录格式."""

from __future__ import annotations

import io
import sys
from pathlib import Path

# 避免本地 datasets 包冲突
sys.path = [p for p in sys.path if "ACM/code" not in p] + sys.path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image

MVTEC_CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
]

TARGET_ROOT = Path("/mnt/cpfs/prediction/lipeinan/ACM/data/mvtec_ad")
REPO_ID = "BrachioLab/mvtec-ad"


def category_exists(cat: str) -> bool:
    cat_dir = TARGET_ROOT / cat
    return (
        cat_dir.is_dir()
        and (cat_dir / "train").is_dir()
        and (cat_dir / "test").is_dir()
    )


def process_parquet(cat: str, split: str) -> None:
    """下载并处理一个 parquet 文件."""
    cat_dir = TARGET_ROOT / cat

    # 查找 parquet 文件 (可能分片)
    from huggingface_hub import HfApi
    api = HfApi()
    all_files = api.list_repo_files(REPO_ID, repo_type="dataset")
    parquet_files = [f for f in all_files if f.startswith(f"data/{cat}.{split}")]

    for pf in parquet_files:
        local_path = hf_hub_download(
            REPO_ID, pf, repo_type="dataset",
            cache_dir="/tmp/hf_cache_mvtec",
        )
        df = pd.read_parquet(local_path)
        print(f"    {pf}: {len(df)} 样本, 列={list(df.columns)}")

        for idx, row in df.iterrows():
            # 提取图像
            image_data = row.get("image")
            if image_data is None:
                continue

            # 处理不同的图像格式
            if isinstance(image_data, dict):
                if "bytes" in image_data:
                    img = Image.open(io.BytesIO(image_data["bytes"]))
                elif "path" in image_data:
                    continue
                else:
                    continue
            elif isinstance(image_data, bytes):
                img = Image.open(io.BytesIO(image_data))
            else:
                continue

            # 提取标签信息
            label = row.get("label", row.get("anomaly", 0))
            defect_type = row.get("defect_type", row.get("label_name", "good"))

            if split == "train":
                # 训练集全部是 good
                out_dir = cat_dir / "train" / "good"
                out_dir.mkdir(parents=True, exist_ok=True)
                img_idx = len(list(out_dir.glob("*.png")))
                img.save(out_dir / f"{img_idx:03d}.png")
            else:
                # 测试集
                if defect_type is None or str(defect_type) == "good" or label == 0:
                    defect_name = "good"
                else:
                    defect_name = str(defect_type)

                out_dir = cat_dir / "test" / defect_name
                out_dir.mkdir(parents=True, exist_ok=True)
                img_idx = len(list(out_dir.glob("*.png")))
                img.save(out_dir / f"{img_idx:03d}.png")

                # 提取 mask
                mask_data = row.get("mask", row.get("anomaly_mask"))
                if mask_data is not None and defect_name != "good":
                    if isinstance(mask_data, dict) and "bytes" in mask_data:
                        mask = Image.open(io.BytesIO(mask_data["bytes"]))
                    elif isinstance(mask_data, bytes):
                        mask = Image.open(io.BytesIO(mask_data))
                    else:
                        mask = None

                    if mask is not None:
                        gt_dir = cat_dir / "ground_truth" / defect_name
                        gt_dir.mkdir(parents=True, exist_ok=True)
                        mask.save(gt_dir / f"{img_idx:03d}_mask.png")


def main() -> None:
    existing = [c for c in MVTEC_CATEGORIES if category_exists(c)]
    missing = [c for c in MVTEC_CATEGORIES if not category_exists(c)]

    print(f"已有 ({len(existing)}): {existing}")
    print(f"缺失 ({len(missing)}): {missing}")

    if not missing:
        print("所有 15 类已存在!")
        return

    for cat in missing:
        print(f"\n--- 处理 {cat} ---")
        try:
            for split in ["train", "test"]:
                print(f"  {split}:")
                process_parquet(cat, split)
        except Exception as e:
            print(f"  错误: {e}")
            import traceback
            traceback.print_exc()
            continue

        # 验证
        cat_dir = TARGET_ROOT / cat
        n_train = len(list((cat_dir / "train").rglob("*.png"))) if (cat_dir / "train").exists() else 0
        n_test = len(list((cat_dir / "test").rglob("*.png"))) if (cat_dir / "test").exists() else 0
        n_gt = len(list((cat_dir / "ground_truth").rglob("*.png"))) if (cat_dir / "ground_truth").exists() else 0
        print(f"  结果: train={n_train}, test={n_test}, gt={n_gt}")

    print("\n下载完成!")
    # 最终验证
    for cat in MVTEC_CATEGORIES:
        cat_dir = TARGET_ROOT / cat
        status = "✓" if category_exists(cat) else "✗"
        n = len(list(cat_dir.rglob("*.png"))) if cat_dir.exists() else 0
        print(f"  {status} {cat}: {n} images")


if __name__ == "__main__":
    main()
