#!/bin/bash
# 快速启动脚本：训练ours变体
# 使用方法: bash quick_start.sh

set -e

echo "=========================================="
echo " 快速启动 - 训练 Ours 变体"
echo "=========================================="
echo ""

CODE_DIR="/mnt/cpfs/prediction/lipeinan/ACM/code"
cd "${CODE_DIR}"

# 确保配置正确
echo "[1/3] 检查配置..."
python -c "
import yaml
with open('configs/model.yaml', 'r') as f:
    cfg = yaml.safe_load(f)
print(f'Variant: {cfg[\"variant\"]}')
print(f'K: {cfg[\"K\"]}')
print(f'CLIP: {cfg[\"clip_model\"]}')
assert cfg['variant'] == 'ours', 'variant应该是ours'
assert cfg['K'] == 8, 'K应该是8'
print('✅ 配置正确')
"
echo ""

# 创建输出目录
echo "[2/3] 创建输出目录..."
mkdir -p outputs/checkpoints/ours
mkdir -p outputs/logs
mkdir -p outputs/figures
echo "✅ 输出目录就绪"
echo ""

# 开始训练
echo "[3/3] 开始训练..."
echo "----------------------------------------"
echo "这将需要约30-60分钟（120 epochs）"
echo "训练日志: outputs/logs/train_ours.log"
echo "Checkpoints: outputs/checkpoints/ours/"
echo "----------------------------------------"
echo ""

python tools/train.py \
    --dataset configs/dataset_mvtec.yaml \
    --model configs/model.yaml \
    --train configs/train.yaml \
    2>&1 | tee outputs/logs/train_ours.log

echo ""
echo "=========================================="
echo " ✅ 训练完成！"
echo "=========================================="
echo ""
echo "下一步：运行评估"
echo "  python tools/eval.py \\"
echo "    --dataset configs/dataset_mvtec.yaml \\"
echo "    --eval configs/eval.yaml \\"
echo "    --checkpoint outputs/checkpoints/ours/latest.pt"
echo ""
