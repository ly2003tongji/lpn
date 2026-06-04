#!/bin/bash
# DriveNarrate InternVL 训练监控脚本

echo "========================================="
echo "DriveNarrate 训练监控"
echo "========================================="
echo ""

# 检查训练进程
echo "📊 训练进程状态:"
ps aux | grep train_lite | grep -v grep | wc -l | xargs -I {} echo "  运行中的进程数: {}"
echo ""

# 检查GPU使用
echo "🎮 GPU使用情况:"
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader | awk -F', ' '{printf "  GPU使用率: %s\n  显存使用: %s / %s\n", $1, $2, $3}'
echo ""

# 显示最新训练日志
echo "📝 最新训练日志 (最后20行):"
echo "-----------------------------------------"
tail -20 /mnt/cpfs/prediction/lipeinan/DriveNarrate/code/outputs/internvl_training.log 2>/dev/null || echo "  日志文件尚未生成"
echo "-----------------------------------------"
echo ""

# 检查输出目录
echo "📁 输出目录内容:"
ls -lh /mnt/cpfs/prediction/lipeinan/DriveNarrate/code/outputs/paper_vlm_experiment/ 2>/dev/null | tail -5 || echo "  输出目录尚未创建"
echo ""

echo "💡 提示:"
echo "  - 持续监控: watch -n 5 bash monitor_training.sh"
echo "  - 查看完整日志: tail -f outputs/internvl_training.log"
echo "  - 停止训练: pkill -f train_lite.py"
echo ""
