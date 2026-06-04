#!/bin/bash
# 实时监控训练进度
echo "========================================="
echo "DriveNarrate 训练监控 (Ctrl+C 退出)"
echo "========================================="
echo ""

while true; do
    clear
    echo "========================================="
    echo "DriveNarrate 训练状态"
    echo "更新: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "========================================="
    echo ""
    
    # 检查进程
    if pgrep -f "train_lite.py" > /dev/null; then
        PID=$(pgrep -f "train_lite.py" | head -1)
        echo "✅ 训练进程运行中 (PID: $PID)"
        echo ""
        
        # 显示运行时间
        ELAPSED=$(ps -p $PID -o etime= | xargs)
        echo "⏱️  运行时间: $ELAPSED"
        echo ""
        
        # 显示最新日志
        echo "📊 最新训练日志 (最后 20 行):"
        echo "-----------------------------------------"
        tail -20 outputs/paper_main_experiment/training.log 2>/dev/null || echo "日志文件不存在"
        echo "-----------------------------------------"
        echo ""
        
        # 显示检查点
        if [ -f "outputs/paper_main_experiment/best.pt" ]; then
            SIZE=$(ls -lh outputs/paper_main_experiment/best.pt | awk '{print $5}')
            TIME=$(ls -lh outputs/paper_main_experiment/best.pt | awk '{print $6, $7, $8}')
            echo "💾 最佳检查点: $SIZE (更新: $TIME)"
        fi
    else
        echo "❌ 训练进程未运行"
        echo ""
        echo "启动训练:"
        echo "  nohup python3 scripts/train_lite.py --config configs/paper_main.json > outputs/paper_main_experiment/training.log 2>&1 &"
    fi
    
    echo ""
    echo "========================================="
    echo "按 Ctrl+C 退出监控"
    echo "========================================="
    
    sleep 10
done
