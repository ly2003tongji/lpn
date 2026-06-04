#!/bin/bash
# 监控消融实验进度

echo "=========================================="
echo " 消融实验进度监控"
echo "=========================================="
echo ""

LOG_DIR="/mnt/cpfs/prediction/lipeinan/ACM/code/outputs/logs"
CHECKPOINT_DIR="/mnt/cpfs/prediction/lipeinan/ACM/code/outputs/checkpoints"

VARIANTS=("ours" "mtl_naive" "w/o_shared_bottleneck" "w/o_consistency" "random_masking" "separate_features")

echo "变体完成状态:"
echo "----------------------------------------"
for variant in "${VARIANTS[@]}"; do
    if [ -f "${CHECKPOINT_DIR}/test_${variant}/latest.pt" ]; then
        echo "✅ ${variant}: 已完成"
    else
        echo "⏳ ${variant}: 训练中/等待中"
    fi
done

echo ""
echo "已完成的评估结果:"
echo "----------------------------------------"

for variant in "${VARIANTS[@]}"; do
    log_file="${LOG_DIR}/eval_test_${variant}.log"
    if [ -f "$log_file" ]; then
        echo ""
        echo "【${variant}】"
        cat "$log_file" | grep -A 10 "^{"
    fi
done

echo ""
echo "=========================================="
echo "当前训练进程:"
echo "----------------------------------------"
ps aux | grep "train.py" | grep -v grep || echo "无训练进程运行"

echo ""
echo "=========================================="
echo "提示:"
echo "- 完整日志: tail -f ${LOG_DIR}/train_test_<variant>.log"
echo "- 检查点: ls -lh ${CHECKPOINT_DIR}/test_<variant>/"
echo "=========================================="
