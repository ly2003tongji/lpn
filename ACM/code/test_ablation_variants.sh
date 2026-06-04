#!/bin/bash
# 快速测试消融实验变体（仅MVTec AD）
# 用于验证所有变体是否可以正常训练和评估

set -e

CODE_DIR="/mnt/cpfs/prediction/lipeinan/ACM/code"
cd "${CODE_DIR}"

echo "=========================================="
echo " 消融实验变体快速验证"
echo "=========================================="
echo ""

# 测试的变体列表
VARIANTS=("ours" "mtl_naive" "w/o_shared_bottleneck" "w/o_consistency" "random_masking" "separate_features")

# 减少训练epoch数以快速验证
EPOCHS=10  # 仅用于测试，正式实验使用120

for variant in "${VARIANTS[@]}"; do
    echo ""
    echo "=========================================="
    echo "测试变体: ${variant}"
    echo "=========================================="
    
    # 1. 修改配置
    echo "1. 修改配置..."
    python -c "
import yaml
with open('configs/model.yaml', 'r') as f:
    cfg = yaml.safe_load(f)
cfg['variant'] = '${variant}'
with open('configs/model.yaml', 'w') as f:
    yaml.dump(cfg, f, default_flow_style=False)

with open('configs/train.yaml', 'r') as f:
    cfg = yaml.safe_load(f)
cfg['checkpoint_dir'] = 'outputs/checkpoints/test_${variant}'
cfg['epochs'] = ${EPOCHS}
cfg['stage1_epochs'] = 3
cfg['stage2_epochs'] = 6
with open('configs/train.yaml', 'w') as f:
    yaml.dump(cfg, f, default_flow_style=False)
"
    
    # 2. 训练（仅10个epoch）
    echo "2. 开始训练 (${EPOCHS} epochs)..."
    python tools/train.py \
        --dataset configs/dataset_mvtec.yaml \
        --model configs/model.yaml \
        --train configs/train.yaml \
        --dataset_type mvtec \
        2>&1 | tail -20
    
    # 3. 评估
    if [ -f "outputs/checkpoints/test_${variant}/latest.pt" ]; then
        echo "3. 开始评估..."
        python tools/eval.py \
            --dataset configs/dataset_mvtec.yaml \
            --eval configs/eval.yaml \
            --checkpoint "outputs/checkpoints/test_${variant}/latest.pt" \
            --dataset_type mvtec \
            2>&1 | tail -10
    else
        echo "❌ Checkpoint不存在，跳过评估"
    fi
    
    echo "✅ ${variant} 测试完成"
done

echo ""
echo "=========================================="
echo "✅ 所有变体测试完成！"
echo "=========================================="
echo ""
echo "注意: 这只是快速验证，结果不具参考性"
echo "正式实验请使用: bash run_full_experiments.sh"
echo ""
