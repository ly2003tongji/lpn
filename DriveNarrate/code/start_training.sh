#!/bin/bash
# 启动 DriveNarrate 训练
cd /mnt/cpfs/prediction/lipeinan/DriveNarrate/code

echo "========================================="
echo "启动 DriveNarrate 训练"
echo "========================================="
echo ""

# 检查是否已有训练在运行
if pgrep -f "train_lite.py" > /dev/null; then
    echo "⚠️  检测到已有训练进程在运行"
    ps aux | grep train_lite | grep -v grep
    echo ""
    read -p "是否停止现有进程并重新启动？(y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        pkill -f train_lite.py
        echo "✅ 已停止现有进程"
        sleep 2
    else
        echo "❌ 取消启动"
        exit 0
    fi
fi

# 启动训练
echo "🚀 启动训练..."
echo "配置文件: configs/paper_main.json"
echo "日志文件: outputs/paper_main_experiment/training.log"
echo ""

nohup python3 scripts/train_lite.py --config configs/paper_main.json > outputs/paper_main_experiment/training.log 2>&1 &
PID=$!

echo "✅ 训练已启动!"
echo "PID: $PID"
echo ""
echo "监控训练进度:"
echo "  ./watch_training.sh"
echo "  tail -f outputs/paper_main_experiment/training.log"
echo ""
echo "停止训练:"
echo "  kill $PID"
echo "  或 pkill -f train_lite.py"
