#!/bin/bash
# DriveNarrate++ VLM 完整训练启动脚本
# 使用预训练 7B VLM，完全符合论文实现

set -e

echo "================================================================"
echo " DriveNarrate++ VLM 训练启动"
echo "================================================================"
echo ""

# 检查依赖
echo "检查依赖..."
python3 -c "import transformers; import accelerate; import torch" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "❌ 依赖缺失，正在安装..."
    python3 -m pip install transformers accelerate
fi
echo "✅ 依赖就绪"
echo ""

# 检查 GPU
echo "检查 GPU..."
python3 -c "
import torch
if not torch.cuda.is_available():
    print('❌ 错误: 未检测到 CUDA GPU')
    exit(1)
gpu_name = torch.cuda.get_device_name(0)
gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f'✅ GPU: {gpu_name} ({gpu_mem:.1f} GB)')
if gpu_mem < 14:
    print('⚠️  警告: 显存较小，建议使用量化版本')
"
echo ""

# 设置 HuggingFace 镜像（加速下载）
export HF_ENDPOINT=https://hf-mirror.com
echo "使用 HuggingFace 镜像: $HF_ENDPOINT"
echo ""

# 配置参数
CONFIG="configs/nuscenes_main.json"
LLM_MODEL="llava-hf/llava-1.5-7b-hf"
VARIANT="ours"
OUTPUT_DIR="outputs/vlm_main"

echo "训练配置:"
echo "  配置文件: $CONFIG"
echo "  LLM 模型: $LLM_MODEL"
echo "  模型变体: $VARIANT"
echo "  输出目录: $OUTPUT_DIR"
echo ""

# 询问是否继续
echo "⚠️  注意:"
echo "  - 首次运行会下载 LLaVA-7B 模型 (~14GB)"
echo "  - 训练需要 ~14-20GB 显存"
echo "  - 论文规格: 24 epochs, batch_size=16"
echo ""
read -p "是否继续? (y/n): " -n 1 -r
echo ""
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "已取消"
    exit 0
fi

echo ""
echo "开始训练..."
echo "================================================================"

# 运行训练
python3 scripts/train_lite.py \
  --config $CONFIG \
  --variant $VARIANT \
  --use-vlm \
  --llm-model $LLM_MODEL

echo ""
echo "================================================================"
echo "✅ 训练完成!"
echo "================================================================"
echo ""
echo "结果保存在: $OUTPUT_DIR/"
echo ""
echo "下一步:"
echo "  1. 查看训练日志: ls -lh $OUTPUT_DIR/"
echo "  2. 运行评估: python3 scripts/evaluate.py --config $CONFIG --checkpoint $OUTPUT_DIR/best.pt"
echo "  3. 干预分析: python3 scripts/run_intervention.py --config $CONFIG --max-samples 200"
