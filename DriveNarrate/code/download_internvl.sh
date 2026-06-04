#!/bin/bash
# 下载 InternVL-7B 模型用于 DriveNarrate 训练

echo "========================================="
echo "下载 InternVL-7B VLM 模型"
echo "========================================="
echo ""

# 论文要求的模型: InternVL 7B
# HuggingFace 上的可用版本
MODEL_NAME="OpenGVLab/InternVL-Chat-V1-5"  # 最接近 7B 的版本

echo "📦 模型信息:"
echo "   名称: $MODEL_NAME"
echo "   类型: Vision-Language Model"
echo "   大小: ~14-16GB"
echo "   用途: DriveNarrate 解释头 (论文要求)"
echo ""

# 检查磁盘空间
echo "💾 检查磁盘空间..."
FREE_SPACE=$(df -BG /mnt/cpfs/prediction/lipeinan | tail -1 | awk '{print $4}' | sed 's/G//')
echo "   可用空间: ${FREE_SPACE}GB"

if [ "$FREE_SPACE" -lt 20 ]; then
    echo "❌ 磁盘空间不足！需要至少 20GB"
    exit 1
fi

echo ""
echo "✅ 磁盘空间充足"
echo ""

# 设置下载目录
CACHE_DIR="/mnt/cpfs/prediction/lipeinan/models/internvl"
mkdir -p "$CACHE_DIR"

echo "📥 开始下载模型..."
echo "   保存路径: $CACHE_DIR"
echo ""

# 使用 huggingface-cli 下载
python3 << EOF
from huggingface_hub import snapshot_download
import os

model_name = "$MODEL_NAME"
cache_dir = "$CACHE_DIR"

print(f"正在下载: {model_name}")
print(f"保存至: {cache_dir}")
print()

try:
    # 下载模型
    model_path = snapshot_download(
        repo_id=model_name,
        cache_dir=cache_dir,
        local_dir=cache_dir,
        local_dir_use_symlinks=False
    )
    print()
    print("✅ 模型下载完成!")
    print(f"   路径: {model_path}")
except Exception as e:
    print(f"❌ 下载失败: {e}")
    print()
    print("备选方案:")
    print("1. 使用 LLaVA-1.5-7B:")
    print("   python3 scripts/train_lite.py --config configs/paper_main.json --use-vlm --llm-model llava-hf/llava-1.5-7b-hf")
    print()
    print("2. 手动设置 HF 镜像:")
    print("   export HF_ENDPOINT=https://hf-mirror.com")
    exit 1
EOF

echo ""
echo "========================================="
echo "下载完成！"
echo "========================================="
echo ""
echo "使用下载的模型进行训练:"
echo "  python3 scripts/train_lite.py \\"
echo "    --config configs/paper_main.json \\"
echo "    --use-vlm \\"
echo "    --llm-model $CACHE_DIR"
echo ""
