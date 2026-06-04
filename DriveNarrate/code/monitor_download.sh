#!/bin/bash
# 监控 VLM 模型下载进度

echo "========================================="
echo "VLM 模型下载进度监控"
echo "========================================="
echo ""

while true; do
    clear
    echo "========================================="
    echo "LLaVA-1.5-7B 下载状态"
    echo "更新时间: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "========================================="
    echo ""
    
    # 检查进程
    if pgrep -f "train_lite.py" > /dev/null; then
        PID=$(pgrep -f "train_lite.py" | head -1)
        ELAPSED=$(ps -p $PID -o etime= | xargs)
        echo "✅ 下载进程运行中 (PID: $PID, 运行时间: $ELAPSED)"
    else
        echo "❌ 下载进程未运行"
        exit 1
    fi
    echo ""
    
    # 检查缓存目录
    CACHE_DIR="$HOME/.cache/huggingface/hub"
    if [ -d "$CACHE_DIR" ]; then
        echo "📦 HuggingFace 缓存目录:"
        
        # 查找 LLaVA 相关文件
        LLAVA_FILES=$(find "$CACHE_DIR" -name "*llava*" -type f 2>/dev/null | wc -l)
        LLAVA_SIZE=$(du -sh "$CACHE_DIR" 2>/dev/null | awk '{print $1}')
        
        echo "   缓存总大小: $LLAVA_SIZE"
        echo "   LLaVA 相关文件数: $LLAVA_FILES"
        echo ""
        
        # 显示正在下载的文件
        if ls "$CACHE_DIR"/models--llava* 2>/dev/null; then
            echo "📥 下载中的模型:"
            ls -lh "$CACHE_DIR"/models--llava*/snapshots/ 2>/dev/null | head -5
        fi
    else
        echo "⏳ 缓存目录尚未创建..."
    fi
    
    echo ""
    echo "📊 最新日志 (最后 10 行):"
    echo "-----------------------------------------"
    tail -10 outputs/paper_vlm_experiment/training.log 2>/dev/null || echo "日志文件不存在"
    echo "-----------------------------------------"
    echo ""
    
    # 预估下载时间
    echo "💡 下载信息:"
    echo "   模型大小: ~14GB"
    echo "   预计时间: 10-30 分钟 (取决于网速)"
    echo "   文件数: 3 个主要文件"
    echo ""
    echo "========================================="
    echo "按 Ctrl+C 退出监控"
    echo "========================================="
    
    sleep 10
done
