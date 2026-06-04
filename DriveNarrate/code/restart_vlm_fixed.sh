#!/bin/bash
# 修复维度问题并重启 VLM 训练

echo "========================================="
echo "重启 VLM 训练 (已修复维度不匹配)"
echo "========================================="
echo ""

# 停止当前进程
pkill -f train_lite.py 2>/dev/null
sleep 2
echo "✅ 已停止旧进程"
echo ""

# 清理旧日志
> outputs/paper_vlm_experiment/training.log

echo "🚀 启动 VLM 训练..."
echo "   修复: LLaVA logits 维度对齐"
echo "   配置: configs/paper_vlm.json"
echo "   输出: outputs/paper_vlm_experiment/"
echo ""

cd /mnt/cpfs/prediction/lipeinan/DriveNarrate/code

nohup python3 scripts/train_lite.py \
  --config configs/paper_vlm.json \
  --use-vlm \
  --llm-model llava-hf/llava-1.5-7b-hf \
  > outputs/paper_vlm_experiment/training.log 2>&1 &

PID=$!

echo "✅ VLM 训练已启动!"
echo "   PID: $PID"
echo ""
echo "等待 15 秒后查看状态..."
sleep 15

echo ""
echo "📊 最新日志:"
tail -20 outputs/paper_vlm_experiment/training.log
echo ""
echo "========================================="
echo "持续监控:"
echo "  tail -f outputs/paper_vlm_experiment/training.log"
echo "========================================="
