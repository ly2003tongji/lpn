#!/bin/bash
# 检查并继续 VLM 训练

echo "========================================="
echo "VLM 训练状态检查"
echo "========================================="
echo ""

cd /mnt/cpfs/prediction/lipeinan/DriveNarrate/code

# 检查进程
if pgrep -f "train_lite.py" > /dev/null; then
    PID=$(pgrep -f "train_lite.py" | head -1)
    ELAPSED=$(ps -p $PID -o etime= | xargs)
    echo "✅ 训练正在运行 (PID: $PID, 运行时间: $ELAPSED)"
    echo ""
    echo "📊 最新训练日志 (最后 30 行):"
    echo "-----------------------------------------"
    tail -30 outputs/paper_vlm_experiment/training.log
    echo "-----------------------------------------"
else
    echo "❌ 训练未运行"
    echo ""
    echo "查看最后的错误信息:"
    echo "-----------------------------------------"
    tail -50 outputs/paper_vlm_experiment/training.log 2>/dev/null || echo "无日志文件"
    echo "-----------------------------------------"
    echo ""
    
    read -p "是否重新启动训练？(y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo ""
        echo "🚀 重新启动 VLM 训练..."
        
        # 清理旧日志
        > outputs/paper_vlm_experiment/training.log
        
        nohup python3 scripts/train_lite.py \
          --config configs/paper_vlm.json \
          --use-vlm \
          --llm-model llava-hf/llava-1.5-7b-hf \
          > outputs/paper_vlm_experiment/training.log 2>&1 &
        
        PID=$!
        echo "✅ 训练已启动 (PID: $PID)"
        echo ""
        echo "等待 15 秒后查看状态..."
        sleep 15
        echo ""
        echo "📊 启动状态:"
        tail -20 outputs/paper_vlm_experiment/training.log
    fi
fi

echo ""
echo "========================================="
echo "持续监控命令:"
echo "  tail -f outputs/paper_vlm_experiment/training.log"
echo "========================================="
